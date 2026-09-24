"""Guarded, resumable Monte Carlo runner for the AIPW design extension."""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from math import floor
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..estimators.aipw import _prepare_aipw_data
from ..estimators.aipw_comparators import (
    ModelIIComparisonMethod,
    comparison_initial_from_aipw,
    fit_model_ii_comparator_prepared,
)
from .aipw_calibration import summarize_calibration
from .aipw_dgm import generate_aipw_dataset
from .aipw_extension_protocol import (
    AIPWExtensionProtocol,
    load_aipw_extension_protocol,
)
from .aipw_production_smoke import _has_boundary_hit


SCHEMA_VERSION = "aipw-extension-run-1"
LEDGER_SCHEMA_VERSION = "aipw-extension-run-ledger-1"
_WORKER_PROTOCOL: AIPWExtensionProtocol | None = None


def extension_plan(
    protocol: AIPWExtensionProtocol, replications: int
) -> tuple[tuple[str, int], ...]:
    if replications <= 0:
        raise ValueError("replications must be positive")
    return tuple(
        (scenario.scenario_id, replication)
        for scenario in protocol.scenarios
        for replication in range(replications)
    )


def run_extension(
    protocol: AIPWExtensionProtocol,
    authorization_path: Path,
    output_directory: Path,
    *,
    requested_workers: int | None = None,
) -> dict[str, Any]:
    authorization = _load_authorization(protocol, authorization_path)
    stage = str(authorization["stage"])
    replications = int(authorization["replications_per_scenario"])
    master_seed = int(authorization["master_seed"])
    plan = extension_plan(protocol, replications)
    expected_fits = replications * sum(
        len(scenario.methods) for scenario in protocol.scenarios
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    authorization_snapshot_path = output_directory / "authorization_snapshot.json"
    _freeze_authorization_snapshot(authorization_snapshot_path, authorization_path)
    task_directory = output_directory / "tasks"
    task_directory.mkdir(exist_ok=True)
    state_path = output_directory / "run_state.json"
    implementation_hash = _implementation_hash()
    state = _initialize_or_resume_state(
        state_path,
        output_directory,
        protocol,
        authorization_path,
        authorization,
        implementation_hash,
        len(plan),
    )
    existing = _validated_existing_tasks(
        task_directory, protocol, plan, master_seed
    )
    pending = [task for task in plan if _task_key(*task) not in existing]
    logical_cpus = os.cpu_count() or 1
    requested = (
        int(authorization["workers"])
        if requested_workers is None
        else int(requested_workers)
    )
    worker_cap = max(1, floor(logical_cpus * float(authorization["maximum_cpu_fraction"])))
    workers = min(logical_cpus, worker_cap, requested, max(1, len(pending)))

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    started = perf_counter()
    state.update(
        {
            "status": "running",
            "completed_dataset_tasks": len(existing),
            "parallelism": {
                "logical_cpu_count": logical_cpus,
                "workers_used": workers,
                "numeric_threads_per_worker": 1,
            },
        }
    )
    _atomic_json(state_path, state)
    try:
        if pending:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=context,
                initializer=_initialize_worker,
                initargs=(str(protocol.source_path),),
            ) as executor:
                futures = {
                    executor.submit(_run_task, scenario, replication, master_seed): (
                        scenario,
                        replication,
                    )
                    for scenario, replication in pending
                }
                for future in as_completed(futures):
                    result = future.result()
                    key = result["task_key"]
                    _atomic_json(task_directory / f"{key}.json", result)
                    existing[key] = result
                    state["completed_dataset_tasks"] = len(existing)
                    _atomic_json(state_path, state)
                    _print_progress(
                        len(existing), len(plan), started, result,
                        int(authorization["progress_every"]),
                    )
    except BaseException:
        state["status"] = "interrupted"
        state["completed_dataset_tasks"] = len(existing)
        _atomic_json(state_path, state)
        raise

    ordered = [existing[_task_key(*task)] for task in plan]
    records = [record for task in ordered for record in task["records"]]
    if len(records) != expected_fits:
        raise RuntimeError("extension run has an unexpected method-fit count")
    if stage in {"smoke", "production_smoke"}:
        summary_rows: list[dict[str, Any]] = []
        gates = [
            {
                "gate": "all_smoke_fits_successful",
                "passed": all(record["success"] for record in records),
            }
        ]
    else:
        summary_rows, gates = summarize_calibration(records, authorization["acceptance"])
    passed = all(bool(gate["passed"]) for gate in gates)

    records_path = output_directory / "replications.jsonl"
    report_path = output_directory / "run_report.json"
    summary_path = output_directory / "summary.csv"
    for path in (records_path, report_path, summary_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite final artifact: {path}")
    _atomic_text(
        records_path,
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
    )
    if summary_rows:
        _atomic_csv(summary_path, summary_rows)
    else:
        _atomic_text(summary_path, "stage,status\nsmoke,structural_only\n")
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if passed else "failed",
        "stage": stage,
        "protocol_sha256": protocol.source_sha256,
        "authorization_sha256": sha256(authorization_path.read_bytes()).hexdigest(),
        "implementation_hash": implementation_hash,
        "statistical_core_implementation_hash": _statistical_core_implementation_hash(),
        "master_seed": master_seed,
        "replications_per_scenario": replications,
        "dataset_tasks": len(plan),
        "method_fits": len(records),
        "successful_method_fits": sum(bool(record["success"]) for record in records),
        "gates": gates,
        "parallelism": state["parallelism"],
        "wall_seconds": perf_counter() - started,
        "artifacts": {
            "replications": records_path.name,
            "summary": summary_path.name,
            "tasks": task_directory.name,
            "authorization_snapshot": authorization_snapshot_path.name,
        },
        "automatic_follow_on_run": False,
    }
    _atomic_json(report_path, report)
    state.update({"status": "completed", "report": report_path.name})
    _atomic_json(state_path, state)
    return report


def _initialize_worker(protocol_path: str) -> None:
    global _WORKER_PROTOCOL
    _WORKER_PROTOCOL = load_aipw_extension_protocol(protocol_path)


def _run_task(scenario_id: str, replication: int, master_seed: int) -> dict[str, Any]:
    protocol = _WORKER_PROTOCOL
    if protocol is None:
        raise RuntimeError("extension worker is not initialized")
    scenario_index = next(
        index for index, item in enumerate(protocol.scenarios)
        if item.scenario_id == scenario_id
    )
    scenario = protocol.scenarios[scenario_index]
    seed_material = [master_seed, scenario_index, replication]
    started = perf_counter()
    generated = generate_aipw_dataset(
        scenario.design,
        np.random.default_rng(np.random.SeedSequence(seed_material)),
    )
    observed = _prepare_aipw_data(
        generated.observed, protocol.base_protocol.estimator_options
    )
    full = _prepare_aipw_data(
        generated.full_data, protocol.base_protocol.estimator_options
    )
    aipw_stack: np.ndarray | None = None
    records: list[dict[str, Any]] = []
    for method in scenario.methods:
        data = full if method is ModelIIComparisonMethod.FULL_DATA_ORACLE else observed
        try:
            initial = comparison_initial_from_aipw(aipw_stack, data, method)
            fit = fit_model_ii_comparator_prepared(
                data,
                method,
                options=protocol.base_protocol.estimator_options,
                initial_override=initial,
            )
            if method is ModelIIComparisonMethod.AIPW and fit.success:
                aipw_stack = fit.stacked_estimate.copy()
            finite = bool(
                np.all(np.isfinite(fit.estimate))
                and np.all(np.isfinite(fit.standard_error))
                and np.all(np.isfinite(fit.covariance))
                and np.isfinite(fit.score_infinity_norm)
                and np.isfinite(fit.jacobian_condition_number)
            )
            boundary = _has_boundary_hit(
                data, method, fit.stacked_estimate, protocol.base_protocol
            )
            success = bool(fit.success and finite and not boundary)
            estimate = fit.estimate.tolist()
            standard_error = fit.standard_error.tolist()
            diagnostics = {
                "estimator_success": fit.success,
                "finite_output": finite,
                "boundary_hit": boundary,
                "score_infinity_norm": fit.score_infinity_norm,
                "jacobian_condition_number": fit.jacobian_condition_number,
                "exception": None,
            }
        except Exception as error:
            success = False
            estimate = standard_error = None
            diagnostics = {
                "estimator_success": False,
                "finite_output": False,
                "boundary_hit": False,
                "score_infinity_norm": None,
                "jacobian_condition_number": None,
                "exception": f"{type(error).__name__}: {error}",
            }
        records.append(
            {
                "schema_version": SCHEMA_VERSION,
                "protocol_config_hash": protocol.source_sha256,
                "cell": scenario.scenario_id,
                "family": scenario.family,
                "paper_location": scenario.paper_location,
                "correctness": scenario.correctness.value,
                "method": method.value,
                "calibration_role": _scientific_role(scenario.correctness.value, method),
                "replication": replication,
                "seed_material": seed_material,
                "input_data": "full_data" if method is ModelIIComparisonMethod.FULL_DATA_ORACLE else "observed_data",
                "estimate": estimate,
                "standard_error": standard_error,
                "truth": [scenario.design.beta, scenario.design.gamma],
                "success": success,
                "diagnostics": diagnostics,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": _task_key(scenario_id, replication),
        "protocol_config_hash": protocol.source_sha256,
        "scenario_id": scenario_id,
        "replication": replication,
        "seed_material": seed_material,
        "wall_seconds": perf_counter() - started,
        "records": records,
    }


def _scientific_role(
    correctness: str, method: ModelIIComparisonMethod
) -> str:
    if method is ModelIIComparisonMethod.AIPW:
        return "blocking_negative_control" if correctness == "BW" else "blocking_formal"
    if method is ModelIIComparisonMethod.IPW:
        return "blocking_formal" if correctness in {"BC", "P"} else "descriptive"
    if method is ModelIIComparisonMethod.FULL_DATA_ORACLE:
        return "nonblocking_formal_benchmark"
    return "descriptive"


def _load_authorization(
    protocol: AIPWExtensionProtocol, path: Path
) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != LEDGER_SCHEMA_VERSION:
        raise ValueError("unsupported AIPW extension authorization ledger")
    if document.get("status") != "authorized_not_run" or document.get("simulation_authorized") is not True:
        raise PermissionError("AIPW extension Monte Carlo run is not authorized")
    if document.get("protocol_sha256") != protocol.source_sha256:
        raise ValueError("extension authorization protocol hash mismatch")
    stage = str(document["stage"])
    expected = {
        "smoke": protocol.smoke_spec,
        "calibration": protocol.calibration_spec,
        "production": protocol.production_spec,
        "production_smoke": protocol.production_spec,
    }.get(stage)
    if expected is None:
        raise ValueError(f"unsupported AIPW extension stage: {stage}")
    expected_replications = (
        2 if stage == "production_smoke"
        else int(expected.get("replications_per_scenario", -1))
    )
    if int(document["replications_per_scenario"]) != expected_replications:
        raise ValueError("extension authorization replication count mismatch")
    if stage == "production":
        expected_seed = int(expected["candidate_master_seed"])
        if int(document["master_seed"]) != expected_seed or expected_seed != 20270214:
            raise ValueError("extension production seed mismatch")
    elif stage in {"smoke", "calibration"}:
        if int(document["master_seed"]) != int(expected["master_seed"]):
            raise ValueError("extension stage seed mismatch")
    else:
        reserved = {
            int(protocol.smoke_spec["master_seed"]),
            int(protocol.calibration_spec["master_seed"]),
            int(protocol.production_spec["candidate_master_seed"]),
        }
        if int(document["master_seed"]) in reserved:
            raise ValueError("production-path smoke requires an independent seed")
    if stage in {"production", "production_smoke"}:
        _verify_production_prerequisites(protocol, document)
    return document


def _verify_production_prerequisites(
    protocol: AIPWExtensionProtocol, authorization: dict[str, Any]
) -> None:
    if authorization.get("authorization_snapshot_required") is not True:
        raise ValueError("production authorization snapshot is not required")
    expected_core = str(authorization.get("expected_statistical_core_implementation_hash", ""))
    if expected_core != _statistical_core_implementation_hash():
        raise ValueError("extension statistical-core implementation hash mismatch")
    evidence = authorization.get("required_evidence")
    if not isinstance(evidence, list) or len(evidence) < 3:
        raise ValueError("production authorization requires preflight, smoke, and calibration evidence")
    required_names = {"preflight", "smoke_R2", "calibration_R200"}
    observed_names: set[str] = set()
    experiment_root = protocol.source_path.parents[3]
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("invalid production evidence entry")
        name = str(item.get("name", ""))
        path = experiment_root / str(item.get("path", ""))
        expected_sha256 = str(item.get("sha256", ""))
        if name in observed_names:
            raise ValueError(f"duplicate production evidence name: {name}")
        observed_names.add(name)
        if not path.is_file():
            raise FileNotFoundError(f"missing production evidence: {path}")
        if sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError(f"production evidence hash mismatch: {name}")
    if not required_names.issubset(observed_names):
        raise ValueError("production authorization evidence set is incomplete")


def _initialize_or_resume_state(
    path: Path,
    output: Path,
    protocol: AIPWExtensionProtocol,
    authorization_path: Path,
    authorization: dict[str, Any],
    implementation_hash: str,
    task_count: int,
) -> dict[str, Any]:
    allowed = {"tasks", "run_state.json", "authorization_snapshot.json"}
    unexpected = {item.name for item in output.iterdir() if item.name not in allowed}
    if unexpected:
        raise FileExistsError(f"extension output has final or unexpected artifacts: {sorted(unexpected)}")
    expected = {
        "schema_version": SCHEMA_VERSION,
        "protocol_config_hash": protocol.source_sha256,
        "authorization_hash": sha256(authorization_path.read_bytes()).hexdigest(),
        "implementation_hash": implementation_hash,
        "statistical_core_implementation_hash": _statistical_core_implementation_hash(),
        "master_seed": int(authorization["master_seed"]),
        "dataset_tasks": task_count,
    }
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"extension resume mismatch for {key}")
        if state.get("status") not in {"running", "interrupted"}:
            raise FileExistsError("completed extension output cannot be resumed")
        return state
    return {**expected, "status": "initialized", "completed_dataset_tasks": 0}


def _validated_existing_tasks(
    directory: Path,
    protocol: AIPWExtensionProtocol,
    plan: tuple[tuple[str, int], ...],
    master_seed: int,
) -> dict[str, dict[str, Any]]:
    allowed = {_task_key(*task) for task in plan}
    expected_methods = {
        item.scenario_id: len(item.methods) for item in protocol.scenarios
    }
    existing: dict[str, dict[str, Any]] = {}
    for path in directory.glob("*.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        key = result.get("task_key")
        if key not in allowed or path.stem != key:
            raise ValueError(f"unexpected extension task artifact: {path}")
        if result.get("protocol_config_hash") != protocol.source_sha256:
            raise ValueError(f"extension task protocol hash mismatch: {path}")
        if int(result["seed_material"][0]) != master_seed:
            raise ValueError(f"extension task seed mismatch: {path}")
        if len(result.get("records", [])) != expected_methods[result["scenario_id"]]:
            raise ValueError(f"extension task method count mismatch: {path}")
        existing[key] = result
    return existing


def _print_progress(
    completed: int, total: int, started: float, result: dict[str, Any], every: int
) -> None:
    if completed not in {1, total} and completed % every != 0:
        return
    elapsed = perf_counter() - started
    rate = completed / elapsed if elapsed > 0 else 0.0
    eta = (total - completed) / rate if rate > 0 else float("inf")
    print(
        f"[{completed:05d}/{total:05d}] {result['scenario_id']}/r={result['replication']} "
        f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
        flush=True,
    )


def _task_key(scenario_id: str, replication: int) -> str:
    return f"{scenario_id}_r{replication:06d}"


def _implementation_hash() -> str:
    digest = sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("aipw_dgm.py"),
        Path(__file__).with_name("aipw_extension_protocol.py"),
        Path(__file__).parents[1] / "estimators" / "aipw.py",
        Path(__file__).parents[1] / "estimators" / "aipw_comparators.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _statistical_core_implementation_hash() -> str:
    digest = sha256()
    for path in (
        Path(__file__).with_name("aipw_dgm.py"),
        Path(__file__).with_name("aipw_extension_protocol.py"),
        Path(__file__).parents[1] / "estimators" / "aipw.py",
        Path(__file__).parents[1] / "estimators" / "aipw_comparators.py",
    ):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _freeze_authorization_snapshot(snapshot: Path, source: Path) -> None:
    payload = source.read_bytes()
    if snapshot.exists():
        if snapshot.read_bytes() != payload:
            raise ValueError("immutable authorization snapshot mismatch")
        return
    with snapshot.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    report = run_extension(
        load_aipw_extension_protocol(arguments.protocol),
        arguments.authorization,
        arguments.output,
        requested_workers=arguments.workers,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
