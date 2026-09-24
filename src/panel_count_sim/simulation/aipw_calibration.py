"""Guarded, resumable parallel Monte Carlo runner for the frozen AIPW design."""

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

from ..config import AIPWCorrectness
from ..estimators.aipw import _prepare_aipw_data
from ..estimators.aipw_comparators import (
    ModelIIComparisonMethod,
    comparison_initial_from_aipw,
    fit_model_ii_comparator_prepared,
)
from ..validation.provenance import aipw_calibration_implementation_hash
from .aipw_dgm import generate_aipw_dataset
from .aipw_production_smoke import _has_boundary_hit
from .aipw_protocol import AIPWProductionProtocol, load_aipw_production_protocol


SCHEMA_VERSION = "aipw-calibration-1"
PRODUCTION_SCHEMA_VERSION = "aipw-production-1"
_WORKER_PROTOCOL: AIPWProductionProtocol | None = None


def calibration_plan(
    protocol: AIPWProductionProtocol, repetitions: int | None = None
) -> tuple[tuple[str, int], ...]:
    """Return a deterministic dataset-level plan for a frozen Monte Carlo run."""

    if repetitions is None:
        repetitions = int(protocol.calibration_spec["replications"])
    if repetitions <= 0:
        raise ValueError("replications must be positive")
    return tuple(
        (design.correctness.value, replication)
        for design in protocol.core_designs()
        for replication in range(repetitions)
    )


def select_worker_count(
    *, logical_cpus: int, maximum_cpu_fraction: float, requested: int, tasks: int
) -> int:
    """Apply the frozen CPU-fraction limit without inventing idle work."""

    if logical_cpus <= 0 or requested <= 0 or tasks <= 0:
        raise ValueError("CPU, worker, and task counts must be positive")
    if not 0.0 < maximum_cpu_fraction <= 1.0:
        raise ValueError("maximum_cpu_fraction must lie in (0,1]")
    fraction_cap = max(1, floor(logical_cpus * maximum_cpu_fraction))
    return min(logical_cpus, fraction_cap, requested, tasks)


def run_calibration(
    protocol: AIPWProductionProtocol,
    authorization_path: Path,
    output_directory: Path,
    *,
    requested_workers: int | None = None,
) -> dict[str, Any]:
    """Run or safely resume an explicitly authorized Monte Carlo study."""

    authorization = _load_authorization(authorization_path, protocol)
    controls = authorization["current_required"]
    master_seed = int(controls["master_seed"])
    artifact_schema = (
        PRODUCTION_SCHEMA_VERSION
        if authorization["schema_version"] == "aipw-production-ledger-1"
        else SCHEMA_VERSION
    )
    role_matrix = controls.get(
        "role_matrix", protocol.document["analysis"]["inferential_scope"]
    )
    plan = calibration_plan(protocol, int(controls["replications_per_cell"]))
    expected_tasks = int(controls["dataset_tasks"])
    if len(plan) != expected_tasks:
        raise ValueError("calibration ledger task count does not match the protocol")

    output_directory.mkdir(parents=True, exist_ok=True)
    task_directory = output_directory / "tasks"
    task_directory.mkdir(exist_ok=True)
    state_path = output_directory / "run_state.json"
    implementation_hash = aipw_calibration_implementation_hash()
    state = _initialize_or_resume_state(
        state_path,
        output_directory,
        protocol,
        authorization_path,
        authorization,
        implementation_hash,
        len(plan),
        master_seed,
        artifact_schema,
    )

    existing = _validated_existing_tasks(
        task_directory, protocol, plan, master_seed, artifact_schema
    )
    for result in existing.values():
        _apply_calibration_roles(result, role_matrix)
    starting_completed = len(existing)
    pending = [task for task in plan if _task_key(*task) not in existing]
    logical_cpus = os.cpu_count() or 1
    parallel = controls["parallelism"]
    requested = (
        int(parallel["requested_workers"])
        if requested_workers is None
        else int(requested_workers)
    )
    workers = select_worker_count(
        logical_cpus=logical_cpus,
        maximum_cpu_fraction=float(parallel["maximum_logical_cpu_fraction"]),
        requested=requested,
        tasks=max(1, len(pending)),
    )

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
                "maximum_logical_cpu_fraction": float(
                    parallel["maximum_logical_cpu_fraction"]
                ),
                "requested_workers": requested,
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
                    executor.submit(
                        _run_dataset_task,
                        correctness,
                        replication,
                        master_seed,
                        artifact_schema,
                    ): (correctness, replication)
                    for correctness, replication in pending
                }
                for future in as_completed(futures):
                    result = future.result()
                    _apply_calibration_roles(result, role_matrix)
                    key = result["task_key"]
                    _atomic_json(task_directory / f"{key}.json", result)
                    existing[key] = result
                    state["completed_dataset_tasks"] = len(existing)
                    _atomic_json(state_path, state)
                    _print_progress(
                        len(existing),
                        len(plan),
                        len(existing) - starting_completed,
                        started,
                        result,
                        int(parallel["progress_every"]),
                    )
    except BaseException:
        state["status"] = "interrupted"
        state["completed_dataset_tasks"] = len(existing)
        state["elapsed_seconds_this_invocation"] = perf_counter() - started
        _atomic_json(state_path, state)
        raise

    ordered_tasks = [existing[_task_key(*task)] for task in plan]
    records = [record for task in ordered_tasks for record in task["records"]]
    expected_records = int(controls["method_fits"])
    if len(records) != expected_records:
        raise RuntimeError("completed calibration has an unexpected record count")

    summary_rows, gates = summarize_calibration(records, authorization["acceptance"])
    accepted = all(gate["passed"] for gate in gates)
    records_path = output_directory / "replications.jsonl"
    summary_json_path = output_directory / "summary.json"
    summary_csv_path = output_directory / "summary.csv"
    report_path = output_directory / (
        "production_report.json"
        if artifact_schema == PRODUCTION_SCHEMA_VERSION
        else "calibration_report.json"
    )
    for final_path in (records_path, summary_json_path, summary_csv_path, report_path):
        if final_path.exists():
            raise FileExistsError(f"refusing to overwrite final artifact: {final_path}")
    _atomic_text(
        records_path,
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
    )
    _atomic_json(summary_json_path, {"rows": summary_rows, "gates": gates})
    _atomic_csv(summary_csv_path, summary_rows)
    wall_seconds = perf_counter() - started
    report = {
        "schema_version": artifact_schema,
        "status": "passed" if accepted else "failed",
        "protocol": {
            "path": str(protocol.source_path),
            "sha256": protocol.source_sha256,
            "version": protocol.protocol_version,
        },
        "authorization": {
            "path": str(authorization_path.resolve()),
            "sha256": _sha256_file(authorization_path),
            "schema_version": authorization["schema_version"],
        },
        "implementation_hash": implementation_hash,
        "parallelism": state["parallelism"],
        "dataset_tasks": len(plan),
        "method_fits": len(records),
        "successful_method_fits": sum(record["success"] for record in records),
        "wall_seconds_this_invocation": wall_seconds,
        "artifacts": {
            "replications": records_path.name,
            "summary_json": summary_json_path.name,
            "summary_csv": summary_csv_path.name,
            "task_directory": task_directory.name,
        },
        "acceptance": {"passed": accepted, "gates": gates},
        "automatic_production_transition": False,
        "interpretation": (
            "Publication production operating characteristics; no post-result "
            "retuning or automatic follow-on run is authorized"
            if artifact_schema == PRODUCTION_SCHEMA_VERSION
            else "R=200 calibration evidence only; publication production requires "
            "separate authorization and a new seed"
        ),
    }
    _atomic_json(report_path, report)
    state.update(
        {
            "status": "completed_passed" if accepted else "completed_failed",
            "completed_dataset_tasks": len(plan),
            "report": report_path.name,
            "elapsed_seconds_this_invocation": wall_seconds,
        }
    )
    _atomic_json(state_path, state)
    return report


def summarize_calibration(
    records: list[dict[str, Any]], acceptance: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute paper-style operating characteristics and frozen calibration gates."""

    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    parameter_names = tuple(acceptance["parameters"])
    for record in records:
        for coordinate, parameter in enumerate(parameter_names):
            scope = record.get(
                "calibration_role", record.get("inferential_scope", "descriptive")
            )
            key = (
                record["cell"],
                record["method"],
                scope,
                coordinate,
            )
            grouped.setdefault(key, []).append(record)

    rows: list[dict[str, Any]] = []
    for (cell, method, scope, coordinate), items in sorted(grouped.items()):
        successful = [item for item in items if item["success"]]
        estimates = np.asarray(
            [item["estimate"][coordinate] for item in successful], dtype=np.float64
        )
        standard_errors = np.asarray(
            [item["standard_error"][coordinate] for item in successful],
            dtype=np.float64,
        )
        truth = float(items[0]["truth"][coordinate])
        n_success = int(estimates.size)
        if n_success >= 2:
            bias = float(estimates.mean() - truth)
            mcsd = float(estimates.std(ddof=1))
            mean_se = float(standard_errors.mean())
            se_ratio = mean_se / mcsd if mcsd > 0.0 else float("inf")
            standardized_bias = abs(bias) / mcsd if mcsd > 0.0 else float("inf")
            z = float(acceptance["wald_multiplier"])
            covered = np.abs(estimates - truth) <= z * standard_errors
            coverage = float(covered.mean())
            coverage_mcse = float(np.sqrt(coverage * (1.0 - coverage) / n_success))
        else:
            bias = mcsd = mean_se = se_ratio = standardized_bias = float("nan")
            coverage = coverage_mcse = float("nan")
        rows.append(
            {
                "cell": cell,
                "method": method,
                "calibration_role": scope,
                "parameter": parameter_names[coordinate],
                "truth": truth,
                "n_attempted": len(items),
                "n_success": n_success,
                "bias": bias,
                "mcsd": mcsd,
                "mean_se": mean_se,
                "se_to_mcsd": se_ratio,
                "absolute_bias_to_mcsd": standardized_bias,
                "coverage": coverage,
                "coverage_mcse": coverage_mcse,
            }
        )

    gates: list[dict[str, Any]] = []
    blocking_rows = {
        (item["cell"], item["method"])
        for item in acceptance.get("blocking_rows", [])
    }
    formal_scopes = set(acceptance.get("formal_scopes", []))
    for row in rows:
        if blocking_rows:
            is_blocking = (row["cell"], row["method"]) in blocking_rows
        else:
            is_blocking = row["calibration_role"] in formal_scopes
        if not is_blocking:
            continue
        passed = bool(
            row["n_success"] >= int(acceptance["minimum_successful_replications"])
            and row["absolute_bias_to_mcsd"]
            <= float(acceptance["maximum_absolute_bias_to_mcsd"])
            and float(acceptance["minimum_se_to_mcsd"])
            <= row["se_to_mcsd"]
            <= float(acceptance["maximum_se_to_mcsd"])
            and float(acceptance["minimum_coverage"])
            <= row["coverage"]
            <= float(acceptance["maximum_coverage"])
        )
        gates.append(
            {
                "gate": "formal_operating_characteristics",
                "cell": row["cell"],
                "method": row["method"],
                "parameter": row["parameter"],
                "passed": passed,
            }
        )

    negative_rows = [
        row
        for row in rows
        if row["cell"] == acceptance["negative_control"]["cell"]
        and row["method"] == acceptance["negative_control"]["method"]
    ]
    negative_success = min(row["n_success"] for row in negative_rows)
    negative_signal = max(row["absolute_bias_to_mcsd"] for row in negative_rows)
    gates.append(
        {
            "gate": "both_wrong_negative_control",
            "cell": acceptance["negative_control"]["cell"],
            "method": acceptance["negative_control"]["method"],
            "maximum_absolute_bias_to_mcsd": negative_signal,
            "passed": bool(
                negative_success
                >= int(acceptance["minimum_successful_replications"])
                and negative_signal
                >= float(
                    acceptance["negative_control"][
                        "minimum_maximum_absolute_bias_to_mcsd"
                    ]
                )
            ),
        }
    )
    return rows, gates


def _initialize_worker(protocol_path: str) -> None:
    global _WORKER_PROTOCOL
    _WORKER_PROTOCOL = load_aipw_production_protocol(Path(protocol_path))


def _run_dataset_task(
    correctness_value: str,
    replication: int,
    master_seed: int,
    artifact_schema: str = SCHEMA_VERSION,
) -> dict[str, Any]:
    protocol = _WORKER_PROTOCOL
    if protocol is None:
        raise RuntimeError("calibration worker was not initialized")
    correctness = AIPWCorrectness(correctness_value)
    designs = protocol.core_designs()
    design_index = next(
        index
        for index, design in enumerate(designs)
        if design.correctness is correctness
    )
    design = designs[design_index]
    seed_material = [master_seed, design_index, replication]
    started = perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence(seed_material))
    generated = generate_aipw_dataset(design, rng)
    observed = _prepare_aipw_data(generated.observed, protocol.estimator_options)
    full = _prepare_aipw_data(generated.full_data, protocol.estimator_options)
    aipw_stack: np.ndarray | None = None
    records: list[dict[str, Any]] = []
    for method in protocol.methods:
        data = full if method is ModelIIComparisonMethod.FULL_DATA_ORACLE else observed
        input_data = (
            "full_data"
            if method is ModelIIComparisonMethod.FULL_DATA_ORACLE
            else "observed_data"
        )
        fit_started = perf_counter()
        try:
            initial = comparison_initial_from_aipw(aipw_stack, data, method)
            fit = fit_model_ii_comparator_prepared(
                data,
                method,
                options=protocol.estimator_options,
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
                data, method, fit.stacked_estimate, protocol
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
        except Exception as error:  # preserve failed replications for calibration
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
                "schema_version": artifact_schema,
                "protocol_config_hash": protocol.source_sha256,
                "cell": f"M2-{correctness.value}",
                "correctness": correctness.value,
                "method": method.value,
                "inferential_scope": protocol.document["analysis"][
                    "inferential_scope"
                ][method.value][correctness.value],
                "replication": replication,
                "seed_material": seed_material,
                "input_data": input_data,
                "estimate": estimate,
                "standard_error": standard_error,
                "truth": [design.beta, design.gamma],
                "success": success,
                "diagnostics": diagnostics,
                "method_fit_seconds": perf_counter() - fit_started,
            }
        )
    return {
        "schema_version": artifact_schema,
        "task_key": _task_key(correctness.value, replication),
        "protocol_config_hash": protocol.source_sha256,
        "cell": f"M2-{correctness.value}",
        "correctness": correctness.value,
        "replication": replication,
        "seed_material": seed_material,
        "wall_seconds": perf_counter() - started,
        "records": records,
    }


def _load_authorization(
    path: Path, protocol: AIPWProductionProtocol
) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") not in {
        "aipw-calibration-ledger-1",
        "aipw-calibration-ledger-2",
        "aipw-production-ledger-1",
    }:
        raise ValueError("unsupported Monte Carlo authorization ledger")
    if document.get("status") != "authorized_not_run":
        raise PermissionError("Monte Carlo run is not authorized")
    if document.get("simulation_authorized") is not True:
        raise PermissionError("Monte Carlo run is not authorized")
    current = document.get("current_required")
    if not isinstance(current, dict):
        raise ValueError("authorization ledger lacks current_required")
    if current.get("status") != "authorized_not_run":
        raise PermissionError("Monte Carlo run is not authorized")
    if current.get("protocol_sha256") != protocol.source_sha256:
        raise ValueError("calibration authorization does not match the protocol")
    replications = int(current.get("replications_per_cell", -1))
    if document["schema_version"] == "aipw-production-ledger-1":
        if replications != 1000:
            raise ValueError("publication production requires exactly R=1000")
    elif replications != int(protocol.calibration_spec["replications"]):
        raise ValueError("calibration replication count differs from the protocol")
    master_seed = int(current.get("master_seed", -1))
    if document["schema_version"] == "aipw-calibration-ledger-1":
        if master_seed != int(protocol.calibration_spec["master_seed"]):
            raise ValueError("calibration seed differs from the frozen protocol")
    else:
        prior_seeds = {
            int(protocol.preflight_spec["master_seed"]),
            int(protocol.smoke_spec["master_seed"]),
            int(protocol.calibration_spec["master_seed"]),
        }
        prior_seeds.update(int(value) for value in current.get("excluded_prior_master_seeds", []))
        if master_seed <= 0 or master_seed in prior_seeds:
            raise ValueError("the run requires a new positive master seed")
        role_matrix = current.get("role_matrix")
        if not isinstance(role_matrix, dict):
            raise ValueError("the run requires an explicit role matrix")
        correctness_values = {member.value for member in AIPWCorrectness}
        for method in protocol.methods:
            if set(role_matrix.get(method.value, {})) != correctness_values:
                raise ValueError(
                    f"run role matrix is incomplete for {method.value}"
                )
    project_root = protocol.source_path.resolve().parents[3]
    for path_key, hash_key in (
        ("preflight_report", "preflight_report_sha256"),
        ("smoke_manifest", "smoke_manifest_sha256"),
    ):
        evidence_path = project_root / str(current[path_key])
        if not evidence_path.is_file():
            raise FileNotFoundError(f"required calibration evidence is missing: {evidence_path}")
        if _sha256_file(evidence_path) != current[hash_key]:
            raise ValueError(f"required calibration evidence hash mismatch: {path_key}")
    if document["schema_version"] in {
        "aipw-calibration-ledger-2",
        "aipw-production-ledger-1",
    }:
        failed_report = project_root / str(current["v11_failed_calibration_report"])
        if not failed_report.is_file():
            raise FileNotFoundError(
                f"required v11 failure evidence is missing: {failed_report}"
            )
        if _sha256_file(failed_report) != current[
            "v11_failed_calibration_report_sha256"
        ]:
            raise ValueError("required v11 failure evidence hash mismatch")
    if document["schema_version"] == "aipw-production-ledger-1":
        calibration_report = project_root / str(current["v12_calibration_report"])
        if not calibration_report.is_file():
            raise FileNotFoundError(
                f"required v12 calibration evidence is missing: {calibration_report}"
            )
        if _sha256_file(calibration_report) != current[
            "v12_calibration_report_sha256"
        ]:
            raise ValueError("required v12 calibration evidence hash mismatch")
        report = json.loads(calibration_report.read_text(encoding="utf-8"))
        if report.get("status") != "passed":
            raise ValueError("v12 calibration evidence did not pass")
    return document


def _initialize_or_resume_state(
    state_path: Path,
    output_directory: Path,
    protocol: AIPWProductionProtocol,
    authorization_path: Path,
    authorization: dict[str, Any],
    implementation_hash: str,
    task_count: int,
    master_seed: int,
    artifact_schema: str,
) -> dict[str, Any]:
    allowed_names = {"tasks", "run_state.json"}
    unexpected = {
        path.name for path in output_directory.iterdir() if path.name not in allowed_names
    }
    if unexpected:
        raise FileExistsError(
            f"calibration output contains non-resumable artifacts: {sorted(unexpected)}"
        )
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        expected = {
            "protocol_config_hash": protocol.source_sha256,
            "implementation_hash": implementation_hash,
            "master_seed": master_seed,
            "dataset_tasks": task_count,
            "schema_version": artifact_schema,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"resume state mismatch for {key}")
        if state.get("status") not in {"running", "interrupted"}:
            raise FileExistsError("completed calibration output cannot be resumed")
        return state
    return {
        "schema_version": artifact_schema,
        "status": "initialized",
        "protocol_config_hash": protocol.source_sha256,
        "implementation_hash": implementation_hash,
        "authorization_path": str(authorization_path.resolve()),
        "authorization_schema": authorization["schema_version"],
        "master_seed": master_seed,
        "dataset_tasks": task_count,
        "completed_dataset_tasks": 0,
    }


def _validated_existing_tasks(
    directory: Path,
    protocol: AIPWProductionProtocol,
    plan: tuple[tuple[str, int], ...],
    master_seed: int,
    artifact_schema: str,
) -> dict[str, dict[str, Any]]:
    allowed = {_task_key(*task) for task in plan}
    existing: dict[str, dict[str, Any]] = {}
    for path in directory.glob("*.json"):
        result = json.loads(path.read_text(encoding="utf-8"))
        key = result.get("task_key")
        if key not in allowed or path.stem != key:
            raise ValueError(f"unexpected calibration task artifact: {path}")
        if result.get("protocol_config_hash") != protocol.source_sha256:
            raise ValueError(f"task protocol hash mismatch: {path}")
        if result.get("schema_version") != artifact_schema:
            raise ValueError(f"task schema mismatch: {path}")
        seed_material = result.get("seed_material", [])
        if not seed_material or int(seed_material[0]) != master_seed:
            raise ValueError(f"task master-seed mismatch: {path}")
        if len(result.get("records", [])) != len(protocol.methods):
            raise ValueError(f"task method count mismatch: {path}")
        if any(
            record.get("schema_version") != artifact_schema
            for record in result["records"]
        ):
            raise ValueError(f"task record schema mismatch: {path}")
        existing[key] = result
    return existing


def _apply_calibration_roles(
    result: dict[str, Any], role_matrix: dict[str, dict[str, str]]
) -> None:
    """Attach the versioned scientific role without changing the parent protocol."""

    correctness = str(result["correctness"])
    for record in result["records"]:
        method = str(record["method"])
        try:
            record["calibration_role"] = role_matrix[method][correctness]
        except KeyError as error:
            raise ValueError(
                f"calibration role matrix is incomplete for {method}/{correctness}"
            ) from error


def _print_progress(
    completed: int,
    total: int,
    completed_this_invocation: int,
    started: float,
    result: dict[str, Any],
    every: int,
) -> None:
    if completed not in {1, total} and completed % every != 0:
        return
    elapsed = perf_counter() - started
    rate = completed_this_invocation / elapsed if elapsed > 0.0 else 0.0
    remaining = (total - completed) / rate if rate > 0.0 else float("inf")
    print(
        f"[{completed:03d}/{total:03d}] {result['cell']}/r={result['replication']} "
        f"elapsed={elapsed:.1f}s eta={remaining:.1f}s",
        flush=True,
    )


def _task_key(correctness: str, replication: int) -> str:
    return f"M2-{correctness}_r{replication:06d}"


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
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
    report = run_calibration(
        load_aipw_production_protocol(arguments.protocol),
        arguments.authorization,
        arguments.output,
        requested_workers=arguments.workers,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
