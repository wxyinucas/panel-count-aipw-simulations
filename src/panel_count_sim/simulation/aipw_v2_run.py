"""Guarded runner for newly generated cells in the unified AIPW version 2."""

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

from ..estimators.aipw import (
    _initial_stack,
    _prepare_aipw_data,
    fit_aipw_prepared,
)
from .aipw_dgm import generate_aipw_dataset
from .aipw_v2_protocol import AIPWV2Protocol, load_aipw_v2_protocol


SCHEMA_VERSION = "aipw-v2-run-3"
AUTHORIZATION_SCHEMA_VERSION = "aipw-v2-run-authorization-1"
_WORKER_PROTOCOL: AIPWV2Protocol | None = None


def run_v2(
    protocol: AIPWV2Protocol,
    authorization_path: Path,
    output_directory: Path,
    *,
    requested_workers: int | None = None,
) -> dict[str, Any]:
    """Run a separately authorized stage; never follows on automatically."""

    authorization = _load_authorization(protocol, authorization_path)
    replications = int(authorization["replications_per_scenario"])
    master_seed = int(authorization["master_seed"])
    output_directory.mkdir(parents=True, exist_ok=False)
    snapshot = output_directory / "authorization_snapshot.json"
    snapshot.write_bytes(authorization_path.read_bytes())
    started = perf_counter()
    plan = tuple(
        (scenario_index, replication)
        for scenario_index in range(len(protocol.scenarios))
        for replication in range(replications)
    )
    workers = _select_worker_count(authorization, requested_workers, len(plan))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    tasks: dict[tuple[int, int], dict[str, Any]] = {}
    if workers == 1:
        _initialize_worker(str(protocol.source_path))
        for completed, (scenario_index, replication) in enumerate(plan, start=1):
            result = _run_task(scenario_index, replication, master_seed)
            tasks[(scenario_index, replication)] = result
            _print_progress(completed, len(plan), started, result, authorization)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize_worker,
            initargs=(str(protocol.source_path),),
        ) as executor:
            futures = {
                executor.submit(_run_task, scenario_index, replication, master_seed): (
                    scenario_index,
                    replication,
                )
                for scenario_index, replication in plan
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                key = futures[future]
                tasks[key] = result
                _print_progress(completed, len(plan), started, result, authorization)
    ordered_tasks = [tasks[key] for key in plan]
    records = [record for task in ordered_tasks for record in task["records"]]

    report_path = output_directory / "run_report.json"
    records_path = output_directory / "replications.jsonl"
    _atomic_text(
        records_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
    )
    baseline_pointwise, baseline_summary = _summarize_model_i_baseline(records)
    pointwise_path = output_directory / "baseline_pointwise.csv"
    summary_path = output_directory / "baseline_summary.csv"
    _atomic_csv(pointwise_path, baseline_pointwise)
    _atomic_csv(summary_path, baseline_summary)
    if authorization["stage"] == "smoke":
        summary_rows: list[dict[str, Any]] = []
        gates = [{
            "gate": "all_smoke_fits_successful",
            "passed": all(bool(row["success"]) for row in records),
        }]
    else:
        summary_rows, gates = _summarize_calibration(
            records, baseline_summary, dict(authorization["acceptance"])
        )
    summary_table_path = output_directory / "summary.csv"
    _atomic_csv(summary_table_path, summary_rows)
    passed = all(bool(item["passed"]) for item in gates)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if passed else "failed",
        "stage": authorization["stage"],
        "protocol_sha256": protocol.source_sha256,
        "authorization_sha256": sha256(
            authorization_path.read_bytes()
        ).hexdigest(),
        "statistical_core_implementation_hash": (
            _statistical_core_implementation_hash()
        ),
        "master_seed": master_seed,
        "replications_per_scenario": replications,
        "new_scenarios": len(protocol.scenarios),
        "method_variance_fits": len(records),
        "successful_method_variance_fits": sum(
            bool(row["success"]) for row in records
        ),
        "failed_dataset_tasks": sum(not task["task_success"] for task in ordered_tasks),
        "gates": gates,
        "parallelism": {
            "logical_cpu_count": os.cpu_count() or 1,
            "workers_used": workers,
            "numeric_threads_per_worker": 1,
        },
        "wall_seconds": perf_counter() - started,
        "artifacts": {
            "replications": records_path.name,
            "authorization_snapshot": snapshot.name,
            "model_i_baseline_pointwise": pointwise_path.name,
            "model_i_baseline_summary": summary_path.name,
            "operating_characteristics": summary_table_path.name,
        },
        "automatic_follow_on_run": False,
    }
    _atomic_json(report_path, report)
    return report


def _load_authorization(
    protocol: AIPWV2Protocol, path: Path
) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema_version") != AUTHORIZATION_SCHEMA_VERSION:
        raise ValueError("unsupported AIPW v2 authorization schema")
    if (
        document.get("status") != "authorized_not_run"
        or document.get("simulation_authorized") is not True
    ):
        raise PermissionError("AIPW v2 stage is not authorized")
    if document.get("protocol_sha256") != protocol.source_sha256:
        raise ValueError("AIPW v2 authorization protocol hash mismatch")
    if document.get("expected_statistical_core_implementation_hash") != (
        _statistical_core_implementation_hash()
    ):
        raise ValueError("AIPW v2 statistical-core implementation hash mismatch")
    stage = str(document["stage"])
    if stage not in {"smoke", "calibration", "production"}:
        raise ValueError("unsupported AIPW v2 stage")
    specification = protocol.document[
        {"smoke": "smoke_R2", "calibration": "calibration_R200", "production": "production_R1000"}[stage]
    ]
    expected_replications = int(specification["replications_per_scenario"])
    expected_seed = int(specification["candidate_master_seed"])
    if int(document["replications_per_scenario"]) != expected_replications:
        raise ValueError("AIPW v2 replication count mismatch")
    if int(document["master_seed"]) != expected_seed:
        raise ValueError("AIPW v2 stage seed mismatch")
    _verify_required_evidence(protocol, document)
    return document


def _verify_required_evidence(
    protocol: AIPWV2Protocol, authorization: dict[str, Any]
) -> None:
    root = protocol.source_path.parents[3]
    evidence = authorization.get("required_evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("AIPW v2 authorization requires preflight evidence")
    for item in evidence:
        path = root / str(item["path"])
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != str(item["sha256"]):
            raise ValueError("AIPW v2 evidence hash mismatch")


def _initialize_worker(protocol_path: str) -> None:
    global _WORKER_PROTOCOL
    _WORKER_PROTOCOL = load_aipw_v2_protocol(protocol_path)


def _run_task(
    scenario_index: int, replication: int, master_seed: int
) -> dict[str, Any]:
    """Run one dataset and convert every exception into an auditable failed task."""

    protocol = _WORKER_PROTOCOL
    if protocol is None:
        raise RuntimeError("AIPW v2 worker is not initialized")
    scenario = protocol.scenarios[scenario_index]
    seed_material = [master_seed, scenario_index, replication]
    started = perf_counter()
    try:
        generated = generate_aipw_dataset(
            scenario.design,
            np.random.default_rng(np.random.SeedSequence(seed_material)),
        )
        data = _prepare_aipw_data(
            generated.observed, protocol.base_protocol.estimator_options
        )
        fit = fit_aipw_prepared(
            data,
            scenario.model,
            options=protocol.base_protocol.estimator_options,
        )
        boundary = _has_boundary_hit(
            data,
            fit.stacked_estimate,
            scenario.model,
            protocol.base_protocol.estimator_options,
        )
        baseline_diagnostics = _baseline_diagnostics(
            fit,
            scenario.design,
            scenario.model.value,
            dict(protocol.document["baseline_success_gate"]),
        )
        records = [
            _fit_record(
                protocol,
                scenario,
                replication,
                seed_material,
                fit,
                variance_variant,
                boundary,
                baseline_diagnostics,
            )
            for variance_variant in scenario.variance_variants
        ]
        return {
            "scenario_index": scenario_index,
            "cell": scenario.scenario_id,
            "replication": replication,
            "seed_material": seed_material,
            "task_success": all(row["success"] for row in records),
            "elapsed_seconds": perf_counter() - started,
            "records": records,
            "exception": None,
        }
    except Exception as error:  # preserve the remaining Monte Carlo run
        records = [
            _failed_record(
                protocol,
                scenario,
                replication,
                seed_material,
                variance_variant,
                error,
            )
            for variance_variant in scenario.variance_variants
        ]
        return {
            "scenario_index": scenario_index,
            "cell": scenario.scenario_id,
            "replication": replication,
            "seed_material": seed_material,
            "task_success": False,
            "elapsed_seconds": perf_counter() - started,
            "records": records,
            "exception": {
                "type": type(error).__name__,
                "message": str(error),
            },
        }


def _fit_record(
    protocol,
    scenario,
    replication: int,
    seed_material: list[int],
    fit,
    variance_variant: str,
    boundary: bool,
    baseline_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    standard_error = (
        fit.standard_error
        if variance_variant == "projected_full_stack"
        else fit.unprofiled_theta_standard_error
    )
    finite = bool(
        np.all(np.isfinite(fit.estimate))
        and np.all(np.isfinite(standard_error))
    )
    success = bool(
        fit.diagnostics.success
        and finite
        and not boundary
        and baseline_diagnostics["passed"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol.source_sha256,
        "cell": scenario.scenario_id,
        "family": scenario.family,
        "paper_location": scenario.paper_location,
        "model": scenario.model.value,
        "correctness": scenario.correctness.value,
        "method": fit.method_name,
        "variance_variant": variance_variant,
        "inferential_scope": (
            "formal"
            if variance_variant == "projected_full_stack"
            else "descriptive_naive_comparator"
        ),
        "replication": replication,
        "seed_material": seed_material,
        "estimate": fit.estimate.tolist(),
        "standard_error": standard_error.tolist(),
        "truth": [scenario.design.beta, scenario.design.gamma],
        "baseline": _baseline_payload(fit, scenario.design),
        "success": success,
        "diagnostics": {
            "estimator_success": fit.diagnostics.success,
            "finite_output": finite,
            "boundary_hit": boundary,
            "baseline": baseline_diagnostics,
            "score_infinity_norm": fit.diagnostics.score_infinity_norm,
            "jacobian_condition_number": fit.diagnostics.jacobian_condition_number,
            "exception": None,
        },
    }


def _failed_record(
    protocol,
    scenario,
    replication: int,
    seed_material: list[int],
    variance_variant: str,
    error: Exception,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_sha256": protocol.source_sha256,
        "cell": scenario.scenario_id,
        "family": scenario.family,
        "paper_location": scenario.paper_location,
        "model": scenario.model.value,
        "correctness": scenario.correctness.value,
        "method": "AIPW-I" if scenario.model.value == "common_baseline" else "AIPW-II",
        "variance_variant": variance_variant,
        "inferential_scope": (
            "formal"
            if variance_variant == "projected_full_stack"
            else "descriptive_naive_comparator"
        ),
        "replication": replication,
        "seed_material": seed_material,
        "estimate": [float("nan"), float("nan")],
        "standard_error": [float("nan"), float("nan")],
        "truth": [scenario.design.beta, scenario.design.gamma],
        "baseline": None,
        "success": False,
        "diagnostics": {
            "estimator_success": False,
            "finite_output": False,
            "boundary_hit": False,
            "baseline": {"passed": False, "exception_before_validation": True},
            "score_infinity_norm": float("nan"),
            "jacobian_condition_number": float("nan"),
            "exception": {"type": type(error).__name__, "message": str(error)},
        },
    }


def _select_worker_count(
    authorization: dict[str, Any], requested_workers: int | None, n_tasks: int
) -> int:
    logical = os.cpu_count() or 1
    configured = int(authorization.get("workers", 1))
    requested = configured if requested_workers is None else int(requested_workers)
    maximum_fraction = float(authorization.get("maximum_cpu_fraction", 0.8))
    cap = max(1, floor(logical * maximum_fraction))
    return min(logical, cap, requested, max(1, n_tasks))


def _print_progress(
    completed: int,
    total: int,
    started: float,
    task: dict[str, Any],
    authorization: dict[str, Any],
) -> None:
    every = int(authorization.get("progress_every", max(1, total)))
    if completed == total or completed % every == 0:
        elapsed = perf_counter() - started
        rate = completed / elapsed if elapsed > 0 else 0.0
        remaining = (total - completed) / rate if rate > 0 else float("inf")
        print(
            f"[{completed}/{total}] cell={task['cell']} "
            f"rep={task['replication']} success={task['task_success']} "
            f"elapsed={elapsed:.1f}s eta={remaining:.1f}s",
            flush=True,
        )


def _has_boundary_hit(data, parameters, model, options) -> bool:
    _, lower, upper = _initial_stack(data, model, options)
    tolerance = 1e-6 * np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
    return bool(
        np.any(parameters - lower <= tolerance)
        or np.any(upper - parameters <= tolerance)
    )


def _baseline_payload(fit, design) -> dict[str, Any] | None:
    if fit.baseline is None:
        return None
    times = fit.baseline.times
    truth = (
        design.baseline_rate * times
        + design.baseline_quadratic_coefficient * np.square(times)
    )
    return {
        "times": times.tolist(),
        "raw_values": fit.baseline.raw_values.tolist(),
        "monotone_values": fit.baseline.monotone_values.tolist(),
        "denominators": fit.baseline.denominators.tolist(),
        "truth": truth.tolist(),
        "definition": "fixed-grid cumulative baseline; running maximum applied",
    }


def _baseline_diagnostics(
    fit,
    design,
    model: str,
    gate: dict[str, Any],
) -> dict[str, Any]:
    """Make Model-I baseline validity part of replication success."""

    if model != "common_baseline":
        return {
            "passed": fit.baseline is None,
            "applicable": False,
            "unexpected_baseline": fit.baseline is not None,
        }
    baseline = fit.baseline
    if baseline is None:
        return {"passed": False, "applicable": True, "baseline_present": False}
    arrays = (
        np.asarray(baseline.times, dtype=float),
        np.asarray(baseline.raw_values, dtype=float),
        np.asarray(baseline.monotone_values, dtype=float),
        np.asarray(baseline.denominators, dtype=float),
    )
    expected_grid = np.asarray(design.grid, dtype=float)
    correct_shapes = all(array.shape == expected_grid.shape for array in arrays)
    finite = correct_shapes and all(np.all(np.isfinite(array)) for array in arrays)
    grid_tolerance = float(gate["grid_absolute_tolerance"])
    monotonicity_tolerance = float(gate["monotonicity_tolerance"])
    denominator_floor = float(gate["minimum_denominator_per_subject"])
    grid_matches = bool(
        correct_shapes
        and np.allclose(arrays[0], expected_grid, rtol=0.0, atol=grid_tolerance)
    )
    nonnegative = bool(
        correct_shapes and np.all(arrays[2] >= -monotonicity_tolerance)
    )
    monotone = bool(
        correct_shapes and np.all(np.diff(arrays[2]) >= -monotonicity_tolerance)
    )
    n_subjects = int(design.n_clusters * design.cluster_size)
    minimum_scaled_denominator = (
        float(np.min(arrays[3]) / n_subjects) if finite else float("nan")
    )
    denominator_nondegenerate = bool(
        finite and minimum_scaled_denominator >= denominator_floor
    )
    return {
        "passed": bool(
            finite
            and grid_matches
            and nonnegative
            and monotone
            and denominator_nondegenerate
        ),
        "applicable": True,
        "baseline_present": True,
        "correct_shapes": correct_shapes,
        "finite": finite,
        "grid_matches_frozen_design": grid_matches,
        "nonnegative": nonnegative,
        "monotone_nondecreasing": monotone,
        "denominator_nondegenerate": denominator_nondegenerate,
        "minimum_denominator_per_subject": minimum_scaled_denominator,
    }


def _summarize_model_i_baseline(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate fixed-grid baseline recovery without interpolating the curve."""

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        if (
            row["model"] == "common_baseline"
            and row["variance_variant"] == "projected_full_stack"
            and row["success"]
            and row["baseline"] is not None
        ):
            grouped.setdefault(str(row["cell"]), []).append(row)
    pointwise: list[dict[str, Any]] = []
    aggregate: list[dict[str, Any]] = []
    for cell, rows in sorted(grouped.items()):
        estimates = np.asarray(
            [row["baseline"]["monotone_values"] for row in rows], dtype=float
        )
        truth = np.asarray(rows[0]["baseline"]["truth"], dtype=float)
        times = np.asarray(rows[0]["baseline"]["times"], dtype=float)
        bias = np.mean(estimates - truth, axis=0)
        rmse = np.sqrt(np.mean(np.square(estimates - truth), axis=0))
        for index, time in enumerate(times):
            pointwise.append(
                {
                    "cell": cell,
                    "time": float(time),
                    "n_success": len(rows),
                    "truth": float(truth[index]),
                    "mean_estimate": float(np.mean(estimates[:, index])),
                    "bias": float(bias[index]),
                    "rmse": float(rmse[index]),
                }
            )
        aggregate.append(
            {
                "cell": cell,
                "n_success": len(rows),
                "n_positive_grid_times": len(times),
                "mean_absolute_grid_bias": float(np.mean(np.abs(bias))),
                "maximum_absolute_grid_bias": float(np.max(np.abs(bias))),
                "mean_grid_rmse": float(np.mean(rmse)),
                "maximum_grid_rmse": float(np.max(rmse)),
            }
        )
    return pointwise, aggregate


def _summarize_calibration(
    records: list[dict[str, Any]],
    baseline_summary: list[dict[str, Any]],
    acceptance: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create frozen R=200 operating characteristics and blocking gates."""

    parameters = tuple(str(value) for value in acceptance["parameters"])
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = {}
    for record in records:
        for coordinate in range(len(parameters)):
            key = (
                str(record["cell"]),
                str(record["variance_variant"]),
                str(record["inferential_scope"]),
                coordinate,
            )
            grouped.setdefault(key, []).append(record)
    rows: list[dict[str, Any]] = []
    z = float(acceptance["wald_multiplier"])
    for (cell, variant, scope, coordinate), items in sorted(grouped.items()):
        successful = [item for item in items if bool(item["success"])]
        estimates = np.asarray(
            [item["estimate"][coordinate] for item in successful], dtype=float
        )
        standard_errors = np.asarray(
            [item["standard_error"][coordinate] for item in successful], dtype=float
        )
        truth = float(items[0]["truth"][coordinate])
        if estimates.size >= 2:
            bias = float(np.mean(estimates) - truth)
            mcsd = float(np.std(estimates, ddof=1))
            mean_se = float(np.mean(standard_errors))
            se_ratio = mean_se / mcsd if mcsd > 0 else float("inf")
            bias_ratio = abs(bias) / mcsd if mcsd > 0 else float("inf")
            covered = np.abs(estimates - truth) <= z * standard_errors
            coverage = float(np.mean(covered))
            coverage_mcse = float(
                np.sqrt(coverage * (1.0 - coverage) / estimates.size)
            )
        else:
            bias = mcsd = mean_se = se_ratio = bias_ratio = float("nan")
            coverage = coverage_mcse = float("nan")
        rows.append(
            {
                "cell": cell,
                "variance_variant": variant,
                "inferential_scope": scope,
                "parameter": parameters[coordinate],
                "truth": truth,
                "n_attempted": len(items),
                "n_success": int(estimates.size),
                "bias": bias,
                "mcsd": mcsd,
                "mean_se": mean_se,
                "se_to_mcsd": se_ratio,
                "absolute_bias_to_mcsd": bias_ratio,
                "coverage": coverage,
                "coverage_mcse": coverage_mcse,
            }
        )
    gates: list[dict[str, Any]] = []
    blocking_cells = set(str(value) for value in acceptance["blocking_cells"])
    for row in rows:
        if not (
            row["cell"] in blocking_cells
            and row["variance_variant"] == "projected_full_stack"
        ):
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
                "parameter": row["parameter"],
                "passed": passed,
            }
        )
    baseline_by_cell = {str(row["cell"]): row for row in baseline_summary}
    for cell in ("M1-BC", "M1-P", "M1-Q"):
        row = baseline_by_cell.get(cell)
        passed = bool(
            row is not None
            and int(row["n_success"])
            >= int(acceptance["minimum_successful_replications"])
            and float(row["maximum_absolute_grid_bias"])
            <= float(acceptance["baseline_maximum_absolute_grid_bias"])
            and float(row["maximum_grid_rmse"])
            <= float(acceptance["baseline_maximum_grid_rmse"])
        )
        gates.append(
            {
                "gate": "model_i_grid_point_recovery",
                "cell": cell,
                "passed": passed,
            }
        )
    return rows, gates


def _statistical_core_implementation_hash() -> str:
    paths = (
        Path(__file__),
        Path(__file__).parents[1] / "config.py",
        Path(__file__).parents[1] / "estimators" / "aipw.py",
        Path(__file__).with_name("aipw_dgm.py"),
        Path(__file__).with_name("aipw_v2_protocol.py"),
    )
    digest = sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(document, indent=2, sort_keys=True) + "\n")


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0]) if rows else ["cell"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    protocol = load_aipw_v2_protocol(arguments.protocol)
    report = run_v2(
        protocol,
        arguments.authorization,
        arguments.output,
        requested_workers=arguments.workers,
    )
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
