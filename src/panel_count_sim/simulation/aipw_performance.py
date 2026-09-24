"""R=2 performance-only comparison for exact and tolerance-level accelerations."""

from __future__ import annotations

import json
import multiprocessing
import os
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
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
from ..validation.provenance import aipw_performance_implementation_hash
from .aipw_dgm import generate_aipw_dataset
from .aipw_protocol import load_aipw_production_protocol


SCHEMA_VERSION = "aipw-performance-result-1"


def run_performance_benchmark(
    performance_config_path: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Run the authorized R=2 timing comparison; never authorize simulation."""

    configuration = json.loads(
        performance_config_path.read_text(encoding="utf-8")
    )
    if configuration.get("schema_version") != "aipw-performance-benchmark-1":
        raise ValueError("unsupported performance benchmark schema")
    if configuration.get("status") != "authorized_performance_only":
        raise PermissionError("R=2 performance comparison is not authorized")
    if configuration.get("scientific_evidence") is not False:
        raise ValueError("performance output must be excluded from scientific evidence")

    project_root = performance_config_path.resolve().parents[3]
    protocol_path = project_root / configuration["protocol"]
    protocol = load_aipw_production_protocol(protocol_path)
    if protocol.source_sha256 != configuration["protocol_sha256"]:
        raise ValueError("performance config does not match the production protocol")
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"performance output directory is not empty: {output_directory}"
        )
    output_directory.mkdir(parents=True, exist_ok=True)

    logical_cpus = os.cpu_count() or 1
    cpu_fraction = float(
        configuration["parallelism"]["maximum_logical_cpu_fraction"]
    )
    workers = max(1, min(floor(logical_cpus * cpu_fraction), logical_cpus))
    replications = int(configuration["replications_per_core_cell"])
    tasks = [
        (correctness.value, replication)
        for correctness in AIPWCorrectness
        for replication in range(replications)
    ]
    workers = min(workers, len(tasks))

    # Child processes import NumPy after inheriting these limits under spawn.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    started = perf_counter()
    task_results: list[dict[str, Any]] = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {
            executor.submit(
                _run_cell_replication,
                str(protocol_path),
                correctness,
                replication,
                int(configuration["master_seed"]),
                configuration["variants"],
            ): (correctness, replication)
            for correctness, replication in tasks
        }
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            task_results.append(result)
            completed += 1
            print(
                f"[{completed:02d}/{len(tasks):02d}] {result['cell']}/"
                f"r={result['replication']} wall={result['wall_seconds']:.3f}s",
                flush=True,
            )
    wall_seconds = perf_counter() - started
    task_results.sort(key=lambda item: (item["cell"], item["replication"]))
    summary = _summarize(task_results, configuration)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if summary["accepted"] else "failed",
        "scientific_evidence": False,
        "protocol": {
            "path": str(protocol_path),
            "sha256": protocol.source_sha256,
            "version": protocol.protocol_version,
        },
        "performance_config": str(performance_config_path.resolve()),
        "implementation_hash": aipw_performance_implementation_hash(),
        "parallelism": {
            "logical_cpu_count": logical_cpus,
            "maximum_cpu_fraction": cpu_fraction,
            "workers_used": workers,
            "numeric_threads_per_worker": 1,
        },
        "wall_seconds": wall_seconds,
        "summary": summary,
        "tasks": task_results,
        "prohibition": (
            "This R=2 output is performance calibration only and cannot be merged "
            "with preflight, smoke, R=200, or production evidence."
        ),
    }
    _atomic_json(output_directory / "performance_report.json", report)
    return report


def _run_cell_replication(
    protocol_path: str,
    correctness_value: str,
    replication: int,
    master_seed: int,
    variants: dict[str, dict[str, float]],
) -> dict[str, Any]:
    protocol = load_aipw_production_protocol(protocol_path)
    correctness = AIPWCorrectness(correctness_value)
    design = next(
        item for item in protocol.core_designs() if item.correctness is correctness
    )
    design_index = list(AIPWCorrectness).index(correctness)
    seed_material = [master_seed, design_index, replication]
    task_started = perf_counter()
    generated = generate_aipw_dataset(
        design, np.random.default_rng(np.random.SeedSequence(seed_material))
    )
    prepared_observed = _prepare_aipw_data(
        generated.observed, protocol.estimator_options
    )
    prepared_full = _prepare_aipw_data(
        generated.full_data, protocol.estimator_options
    )

    records: list[dict[str, Any]] = []
    for variant_name, tolerances in variants.items():
        options = replace(
            protocol.estimator_options,
            optimizer_x_tolerance=float(tolerances["optimizer_x_tolerance"]),
            optimizer_f_tolerance=float(tolerances["optimizer_f_tolerance"]),
            optimizer_g_tolerance=float(tolerances["optimizer_g_tolerance"]),
        )
        options.validate()
        aipw_stack: np.ndarray | None = None
        for method in protocol.methods:
            data = (
                prepared_full
                if method is ModelIIComparisonMethod.FULL_DATA_ORACLE
                else prepared_observed
            )
            initial = comparison_initial_from_aipw(aipw_stack, data, method)
            fit_started = perf_counter()
            fit = fit_model_ii_comparator_prepared(
                data,
                method,
                options=options,
                initial_override=initial,
            )
            fit_seconds = perf_counter() - fit_started
            if method is ModelIIComparisonMethod.AIPW and fit.success:
                aipw_stack = fit.stacked_estimate.copy()
            records.append(
                {
                    "variant": variant_name,
                    "method": method.value,
                    "success": fit.success,
                    "estimate": fit.estimate.tolist(),
                    "standard_error": fit.standard_error.tolist(),
                    "score_infinity_norm": fit.score_infinity_norm,
                    "function_evaluations": fit.function_evaluations,
                    "jacobian_evaluations": fit.jacobian_evaluations,
                    "fit_seconds": fit_seconds,
                }
            )
    return {
        "cell": f"M2-{correctness.value}",
        "replication": replication,
        "seed_material": seed_material,
        "wall_seconds": perf_counter() - task_started,
        "records": records,
    }


def _summarize(
    tasks: list[dict[str, Any]], configuration: dict[str, Any]
) -> dict[str, Any]:
    strict: dict[tuple[str, int, str], dict[str, Any]] = {}
    candidate: dict[tuple[str, int, str], dict[str, Any]] = {}
    for task in tasks:
        for record in task["records"]:
            key = (task["cell"], task["replication"], record["method"])
            target = strict if record["variant"] == "strict" else candidate
            target[key] = record
    if strict.keys() != candidate.keys():
        raise RuntimeError("strict and candidate benchmark records are not paired")

    estimate_difference = 0.0
    standard_error_difference = 0.0
    candidate_score = 0.0
    all_successful = True
    strict_seconds = 0.0
    candidate_seconds = 0.0
    by_method: dict[str, dict[str, float]] = {}
    for key in strict:
        left, right = strict[key], candidate[key]
        estimate_difference = max(
            estimate_difference,
            float(np.max(np.abs(np.asarray(left["estimate"]) - right["estimate"]))),
        )
        standard_error_difference = max(
            standard_error_difference,
            float(
                np.max(
                    np.abs(
                        np.asarray(left["standard_error"])
                        - right["standard_error"]
                    )
                )
            ),
        )
        candidate_score = max(candidate_score, float(right["score_infinity_norm"]))
        all_successful = all_successful and left["success"] and right["success"]
        strict_seconds += float(left["fit_seconds"])
        candidate_seconds += float(right["fit_seconds"])
        method_summary = by_method.setdefault(
            key[2], {"strict_seconds": 0.0, "candidate_seconds": 0.0}
        )
        method_summary["strict_seconds"] += float(left["fit_seconds"])
        method_summary["candidate_seconds"] += float(right["fit_seconds"])
    for values in by_method.values():
        values["speedup"] = (
            values["strict_seconds"] / values["candidate_seconds"]
        )

    acceptance = configuration["acceptance"]
    accepted = bool(
        all_successful
        and estimate_difference
        <= float(acceptance["maximum_absolute_theta_difference"])
        and standard_error_difference
        <= float(acceptance["maximum_absolute_standard_error_difference"])
        and candidate_score <= float(acceptance["candidate_score_infinity_norm"])
    )
    return {
        "accepted": accepted,
        "all_fits_successful": all_successful,
        "maximum_absolute_theta_difference": estimate_difference,
        "maximum_absolute_standard_error_difference": standard_error_difference,
        "maximum_candidate_score_infinity_norm": candidate_score,
        "strict_total_fit_seconds": strict_seconds,
        "candidate_total_fit_seconds": candidate_seconds,
        "candidate_speedup": strict_seconds / candidate_seconds,
        "by_method": by_method,
        "acceptance_thresholds": acceptance,
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = run_performance_benchmark(arguments.config, arguments.output)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0 if report["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
