"""Replay every frozen Model-I calibration task under the exact acceleration."""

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

from ..simulation.aipw_v2_protocol import load_aipw_v2_protocol
from ..simulation.aipw_v2_run import (
    _initialize_worker,
    _run_task,
    _statistical_core_implementation_hash,
)


SCHEMA_VERSION = "aipw-v2-model-i-replay-report-1"
AUTHORIZATION_SCHEMA_VERSION = "aipw-v2-model-i-replay-1"


def run_replay(
    authorization_path: Path,
    output_directory: Path,
    *,
    requested_workers: int | None = None,
) -> dict[str, Any]:
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if authorization.get("schema_version") != AUTHORIZATION_SCHEMA_VERSION:
        raise ValueError("unsupported Model-I replay authorization schema")
    if (
        authorization.get("status") != "authorized_not_run"
        or authorization.get("validation_authorized") is not True
    ):
        raise PermissionError("Model-I replay is not authorized")
    experiment_root = authorization_path.parents[3]
    protocol_path = experiment_root / str(authorization["protocol_path"])
    protocol = load_aipw_v2_protocol(protocol_path)
    if protocol.source_sha256 != str(authorization["protocol_sha256"]):
        raise ValueError("Model-I replay protocol hash mismatch")
    core_hash = _statistical_core_implementation_hash()
    if core_hash != str(authorization["expected_statistical_core_implementation_hash"]):
        raise ValueError("Model-I replay implementation hash mismatch")
    frozen_reference = authorization["frozen_records"]
    frozen_path = experiment_root / str(frozen_reference["path"])
    frozen_hash = sha256(frozen_path.read_bytes()).hexdigest()
    if frozen_hash != str(frozen_reference["sha256"]):
        raise ValueError("frozen Model-I record hash mismatch")

    cells = tuple(str(value) for value in authorization["cells"])
    scenario_indices = {
        scenario.scenario_id: index for index, scenario in enumerate(protocol.scenarios)
    }
    if any(cell not in scenario_indices for cell in cells):
        raise ValueError("Model-I replay cell set does not match the protocol")
    frozen_rows = [
        json.loads(line) for line in frozen_path.read_text(encoding="utf-8").splitlines()
    ]
    variant = str(authorization["variance_variant"])
    frozen = {
        (str(row["cell"]), int(row["replication"])): row
        for row in frozen_rows
        if row["cell"] in cells and row["variance_variant"] == variant
    }
    replications = int(authorization["replications_per_cell"])
    plan = tuple(
        (scenario_indices[cell], replication)
        for cell in cells
        for replication in range(replications)
    )
    if len(frozen) != len(plan):
        raise ValueError("frozen Model-I replay record count mismatch")

    logical = os.cpu_count() or 1
    requested = (
        int(authorization["workers"])
        if requested_workers is None
        else int(requested_workers)
    )
    worker_cap = max(
        1, floor(logical * float(authorization["maximum_cpu_fraction"]))
    )
    workers = min(logical, worker_cap, requested, len(plan))
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    started = perf_counter()
    tasks: dict[tuple[int, int], dict[str, Any]] = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_initialize_worker,
        initargs=(str(protocol.source_path),),
    ) as executor:
        futures = {
            executor.submit(
                _run_task,
                scenario_index,
                replication,
                int(authorization["master_seed"]),
            ): (scenario_index, replication)
            for scenario_index, replication in plan
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            task = future.result()
            tasks[futures[future]] = task
            every = int(authorization["progress_every"])
            if completed == len(plan) or completed % every == 0:
                elapsed = perf_counter() - started
                rate = completed / elapsed
                eta = (len(plan) - completed) / rate
                print(
                    f"[{completed}/{len(plan)}] cell={task['cell']} "
                    f"rep={task['replication']} success={task['task_success']} "
                    f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )

    comparisons: list[dict[str, Any]] = []
    for scenario_index, replication in plan:
        task = tasks[(scenario_index, replication)]
        cell = str(task["cell"])
        current = next(
            row for row in task["records"] if row["variance_variant"] == variant
        )
        previous = frozen[(cell, replication)]
        baseline_current = current["baseline"]
        baseline_previous = previous["baseline"]
        baseline_fields = ("times", "raw_values", "monotone_values", "denominators")
        baseline_difference = max(
            float(
                np.max(
                    np.abs(
                        np.asarray(baseline_current[field], dtype=float)
                        - np.asarray(baseline_previous[field], dtype=float)
                    )
                )
            )
            for field in baseline_fields
        )
        comparisons.append(
            {
                "cell": cell,
                "replication": replication,
                "task_success": bool(task["task_success"]),
                "success_status_match": bool(current["success"] == previous["success"]),
                "maximum_absolute_estimate_difference": float(
                    np.max(
                        np.abs(
                            np.asarray(current["estimate"], dtype=float)
                            - np.asarray(previous["estimate"], dtype=float)
                        )
                    )
                ),
                "maximum_absolute_standard_error_difference": float(
                    np.max(
                        np.abs(
                            np.asarray(current["standard_error"], dtype=float)
                            - np.asarray(previous["standard_error"], dtype=float)
                        )
                    )
                ),
                "maximum_absolute_baseline_difference": baseline_difference,
            }
        )

    maxima = {
        key: max(float(row[key]) for row in comparisons)
        for key in (
            "maximum_absolute_estimate_difference",
            "maximum_absolute_standard_error_difference",
            "maximum_absolute_baseline_difference",
        )
    }
    status_mismatches = sum(not row["success_status_match"] for row in comparisons)
    task_failures = sum(not row["task_success"] for row in comparisons)
    tolerances = authorization["tolerances"]
    passed = bool(
        task_failures == 0
        and status_mismatches == int(tolerances["success_status_mismatches"])
        and maxima["maximum_absolute_estimate_difference"]
        <= float(tolerances["maximum_absolute_estimate_difference"])
        and maxima["maximum_absolute_standard_error_difference"]
        <= float(tolerances["maximum_absolute_standard_error_difference"])
        and maxima["maximum_absolute_baseline_difference"]
        <= float(tolerances["maximum_absolute_baseline_difference"])
    )
    output_directory.mkdir(parents=True, exist_ok=False)
    snapshot_path = output_directory / "authorization_snapshot.json"
    snapshot_path.write_bytes(authorization_path.read_bytes())
    comparison_path = output_directory / "comparisons.csv"
    _write_csv(comparison_path, comparisons)
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if passed else "failed",
        "protocol_sha256": protocol.source_sha256,
        "statistical_core_implementation_hash": core_hash,
        "authorization_sha256": sha256(authorization_path.read_bytes()).hexdigest(),
        "frozen_records_sha256": frozen_hash,
        "tasks": len(plan),
        "task_failures": task_failures,
        "success_status_mismatches": status_mismatches,
        "maximum_differences": maxima,
        "tolerances": tolerances,
        "parallelism": {
            "logical_cpu_count": logical,
            "workers_used": workers,
            "numeric_threads_per_worker": 1,
        },
        "wall_seconds": perf_counter() - started,
        "artifacts": {
            "authorization_snapshot": snapshot_path.name,
            "comparisons": comparison_path.name,
        },
        "automatic_follow_on_run": False,
    }
    _write_json(output_directory / "replay_report.json", report)
    return report


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path: Path, document: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    report = run_replay(
        arguments.authorization,
        arguments.output,
        requested_workers=arguments.workers,
    )
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
