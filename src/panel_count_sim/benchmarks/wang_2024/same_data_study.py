"""Paired AIPW-II versus Wang-II smoke and calibration study."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ...config import AIPWCorrectness, ModelKind
from ...estimators.aipw import fit_aipw
from ...rng import replication_rng
from ...simulation.aipw_dgm import AIPWDesign, generate_aipw_dataset
from ...validation.provenance import (
    aipw_comparison_implementation_hash,
    wang_2024_implementation_hash,
)
from .estimator import fit_wang_2024_project_sample
from .model import WangBaselineModel


PROTOCOL_SCHEMA = "wang-2024-same-data-protocol-1"
PRODUCTION_PROTOCOL_SCHEMA = "wang-2024-same-data-production-protocol-1"
STAGE_SCHEMA = "wang-2024-same-data-stage-1"
REPORT_SCHEMA = "wang-2024-same-data-report-1"


def run_same_data_stage(
    stage_config_path: Path | str,
    *,
    results_root: Path | str,
) -> Path:
    """Run one authorized paired same-data stage."""

    stage_path = Path(stage_config_path).resolve()
    stage = _load_json(stage_path)
    if stage.get("schema_version") != STAGE_SCHEMA:
        raise ValueError("unsupported same-data stage schema")
    if stage.get("simulation_authorized") is not True:
        raise PermissionError("same-data stage is not authorized")

    protocol_path = _resolve_reference(stage_path, str(stage["protocol_path"]))
    _verify_sha(protocol_path, str(stage["protocol_sha256"]), "protocol")
    protocol_document = _load_json(protocol_path)
    protocol_dependencies: dict[str, Path] = {}
    if protocol_document.get("schema_version") == PROTOCOL_SCHEMA:
        protocol = protocol_document
    elif (
        protocol_document.get("schema_version")
        == PRODUCTION_PROTOCOL_SCHEMA
    ):
        expected_runner = str(protocol_document["runner_sha256"])
        actual_runner = _sha256_file(Path(__file__))
        if actual_runner != expected_runner:
            raise ValueError(
                "same-data production runner hash mismatch: "
                f"expected {expected_runner}, got {actual_runner}"
            )
        base_path = _resolve_reference(
            protocol_path,
            str(protocol_document["base_protocol_path"]),
        )
        _verify_sha(
            base_path,
            str(protocol_document["base_protocol_sha256"]),
            "base protocol",
        )
        base = _load_json(base_path)
        if base.get("schema_version") != PROTOCOL_SCHEMA:
            raise ValueError("unsupported base same-data protocol schema")
        protocol = dict(base)
        protocol["stages"] = {
            **base["stages"],
            "production": dict(protocol_document["production_stage"]),
        }
        protocol_dependencies["base_protocol"] = base_path
    else:
        raise ValueError("unsupported same-data protocol schema")

    stage_name = str(stage["stage"])
    stage_spec = protocol["stages"].get(stage_name)
    if not isinstance(stage_spec, dict):
        raise ValueError(f"stage is absent from protocol: {stage_name}")
    replications = int(stage["replications"])
    master_seed = int(stage["master_seed"])
    if replications != int(stage_spec["replications"]):
        raise ValueError("replication count differs from frozen protocol")
    if master_seed != int(stage_spec["master_seed"]):
        raise ValueError("master seed differs from frozen protocol")

    actual_wang = wang_2024_implementation_hash()
    actual_aipw = aipw_comparison_implementation_hash()
    if actual_wang != str(protocol["wang_implementation_sha256"]):
        raise ValueError("Wang statistical-core hash mismatch")
    if actual_aipw != str(protocol["aipw_implementation_sha256"]):
        raise ValueError("AIPW statistical-core hash mismatch")
    _verify_prerequisites(stage_path, stage)

    cells = list(protocol["cells"])
    workers = int(stage.get("workers", 1))
    if workers <= 0:
        raise ValueError("workers must be positive")
    output = _new_output_directory(
        Path(results_root),
        stage_name,
        "wang_2024_same_data_v1",
    )

    started = perf_counter()
    tasks = [
        (cell_index, cell, replication, master_seed)
        for cell_index, cell in enumerate(cells)
        for replication in range(replications)
    ]
    records: list[dict[str, Any]] = []
    if workers == 1:
        for completed, task in enumerate(tasks, start=1):
            records.append(_run_paired_replication(*task))
            _print_progress(completed, len(tasks), records[-1])
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_run_paired_replication, *task): task
                for task in tasks
            }
            for completed, future in enumerate(as_completed(futures), start=1):
                record = future.result()
                records.append(record)
                _print_progress(completed, len(tasks), record)

    cell_order = {str(cell["cell"]): index for index, cell in enumerate(cells)}
    records.sort(key=lambda row: (cell_order[row["cell"]], row["replication"]))
    summaries = _summarize(records)
    passed, gate_details = _evaluate_gates(
        stage_name,
        protocol,
        summaries,
        records,
    )
    elapsed = perf_counter() - started

    raw_path = output / "raw_records.jsonl"
    raw_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    summary_path = output / "summary.csv"
    _write_csv(summary_path, summaries)
    report = {
        "schema_version": REPORT_SCHEMA,
        "stage": stage_name,
        "passed": passed,
        "replications_per_cell": replications,
        "master_seed": master_seed,
        "workers": workers,
        "protocol_sha256": _sha256_file(protocol_path),
        "base_protocol_sha256": (
            _sha256_file(protocol_dependencies["base_protocol"])
            if "base_protocol" in protocol_dependencies
            else None
        ),
        "stage_config_sha256": _sha256_file(stage_path),
        "runner_sha256": _sha256_file(Path(__file__)),
        "wang_implementation_sha256": actual_wang,
        "aipw_implementation_sha256": actual_aipw,
        "elapsed_seconds": elapsed,
        "gate_details": gate_details,
        "summaries": summaries,
    }
    report_path = output / "report.json"
    _write_json(report_path, report)
    _write_manifest(
        output,
        {
            "stage_config": stage_path,
            "protocol": protocol_path,
            **protocol_dependencies,
            "raw_records": raw_path,
            "summary": summary_path,
            "report": report_path,
        },
        runner_sha256=report["runner_sha256"],
        wang_sha256=actual_wang,
        aipw_sha256=actual_aipw,
    )
    if not passed:
        raise RuntimeError(f"same-data stage failed frozen gates: {output}")
    return output


def _run_paired_replication(
    cell_index: int,
    item: dict[str, Any],
    replication: int,
    master_seed: int,
) -> dict[str, Any]:
    started = perf_counter()
    design = _design(item)
    rng = replication_rng(master_seed, str(item["cell"]), replication)
    try:
        generated = generate_aipw_dataset(design, rng)
    except Exception as error:
        return {
            "cell": str(item["cell"]),
            "cell_index": cell_index,
            "correctness": str(item["correctness"]),
            "attendance_role": str(item["attendance_role"]),
            "replication": replication,
            "truth": [design.beta, design.gamma],
            "sample_sha256": None,
            "n_observations": None,
            "aipw": _failed_fit(error),
            "wang": _failed_fit(error),
            "elapsed_seconds": perf_counter() - started,
        }

    aipw_started = perf_counter()
    try:
        fit = fit_aipw(
            generated.observed,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
        )
        aipw = {
            "success": bool(
                fit.diagnostics.success
                and np.all(np.isfinite(fit.estimate))
                and np.all(np.isfinite(fit.standard_error))
                and np.all(fit.standard_error > 0)
            ),
            "estimate": [float(value) for value in fit.estimate],
            "standard_error": [float(value) for value in fit.standard_error],
            "score_infinity_norm": float(
                fit.diagnostics.score_infinity_norm
            ),
            "condition_number": float(
                fit.diagnostics.jacobian_condition_number
            ),
            "minimum_working_probability": float(
                fit.diagnostics.minimum_working_probability
            ),
            "exception": None,
            "elapsed_seconds": perf_counter() - aipw_started,
        }
    except Exception as error:
        aipw = _failed_fit(error, elapsed=perf_counter() - aipw_started)

    wang_started = perf_counter()
    try:
        fit = fit_wang_2024_project_sample(
            generated.observed,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )
        wang = {
            "success": bool(
                fit.diagnostics.success
                and np.all(np.isfinite(fit.estimate))
                and np.all(np.isfinite(fit.standard_error))
                and np.all(fit.standard_error > 0)
            ),
            "estimate": [float(value) for value in fit.estimate],
            "standard_error": [float(value) for value in fit.standard_error],
            "score_infinity_norm": float(
                fit.diagnostics.score_infinity_norm
            ),
            "condition_number": float(
                fit.diagnostics.sensitivity_condition_number
            ),
            "minimum_working_probability": None,
            "exception": None,
            "elapsed_seconds": perf_counter() - wang_started,
        }
    except Exception as error:
        wang = _failed_fit(error, elapsed=perf_counter() - wang_started)

    return {
        "cell": str(item["cell"]),
        "cell_index": cell_index,
        "correctness": str(item["correctness"]),
        "attendance_role": str(item["attendance_role"]),
        "replication": replication,
        "truth": [design.beta, design.gamma],
        "sample_sha256": _sample_sha256(generated.observed),
        "n_observations": generated.observed.n_observations,
        "aipw": aipw,
        "wang": wang,
        "elapsed_seconds": perf_counter() - started,
    }


def _failed_fit(error: Exception, *, elapsed: float = 0.0) -> dict[str, Any]:
    return {
        "success": False,
        "estimate": None,
        "standard_error": None,
        "score_infinity_norm": None,
        "condition_number": None,
        "minimum_working_probability": None,
        "exception": f"{type(error).__name__}: {error}",
        "elapsed_seconds": elapsed,
    }


def _summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    cells = list(dict.fromkeys(str(row["cell"]) for row in records))
    for cell in cells:
        cell_rows = [row for row in records if row["cell"] == cell]
        definitions = (
            ("AIPW-II", "aipw", 0, "beta"),
            ("AIPW-II", "aipw", 1, "gamma"),
            ("Wang-II", "wang", 0, "beta"),
        )
        for method, key, coordinate, parameter in definitions:
            successful = [row for row in cell_rows if row[key]["success"]]
            estimates = np.asarray(
                [row[key]["estimate"][coordinate] for row in successful],
                dtype=np.float64,
            )
            standard_errors = np.asarray(
                [row[key]["standard_error"][coordinate] for row in successful],
                dtype=np.float64,
            )
            truth = float(cell_rows[0]["truth"][coordinate])
            summaries.append(
                {
                    "cell": cell,
                    "correctness": cell_rows[0]["correctness"],
                    "attendance_role": cell_rows[0]["attendance_role"],
                    "method": method,
                    "parameter": parameter,
                    "truth": truth,
                    "n_success": len(successful),
                    "R": len(cell_rows),
                    "Bias": (
                        float(estimates.mean() - truth)
                        if estimates.size
                        else float("nan")
                    ),
                    "MCSD": (
                        float(estimates.std(ddof=1))
                        if estimates.size > 1
                        else float("nan")
                    ),
                    "AvgSE": (
                        float(standard_errors.mean())
                        if standard_errors.size
                        else float("nan")
                    ),
                    "CP": (
                        float(
                            np.mean(
                                np.abs(estimates - truth)
                                <= 1.96 * standard_errors
                            )
                        )
                        if estimates.size
                        else float("nan")
                    ),
                }
            )
    return summaries


def _evaluate_gates(
    stage_name: str,
    protocol: dict[str, Any],
    summaries: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    gates = protocol["acceptance_gates"]
    details: list[dict[str, Any]] = []
    for row in summaries:
        success_fraction = row["n_success"] / row["R"]
        checks: dict[str, bool] = {
            "success_fraction": (
                success_fraction >= float(gates["minimum_success_fraction"])
            )
        }
        if stage_name in {"calibration", "production"}:
            formal = row["method"] == "AIPW-II" or (
                row["method"] == "Wang-II"
                and row["attendance_role"] == "noninformative"
            )
            if formal:
                method_key = (
                    "aipw" if row["method"] == "AIPW-II" else "wang"
                )
                checks.update(
                    {
                        "absolute_bias": abs(row["Bias"])
                        <= float(gates[f"maximum_{method_key}_absolute_bias"]),
                        "se_ratio": _inside_ratio(
                            row["AvgSE"],
                            row["MCSD"],
                            gates[f"{method_key}_se_mcsd_ratio_bounds"],
                        ),
                        "coverage": (
                            float(gates[f"{method_key}_coverage_bounds"][0])
                            <= row["CP"]
                            <= float(
                                gates[f"{method_key}_coverage_bounds"][1]
                            )
                        ),
                    }
                )
        details.append(
            {
                "cell": row["cell"],
                "method": row["method"],
                "parameter": row["parameter"],
                "checks": checks,
                "passed": all(checks.values()),
            }
        )

    if stage_name in {"calibration", "production"}:
        for cell in protocol["scientific_bias_gates"]["cells"]:
            aipw = _summary_row(summaries, cell, "AIPW-II", "beta")
            wang = _summary_row(summaries, cell, "Wang-II", "beta")
            standardized_improvement = (
                abs(wang["Bias"]) - abs(aipw["Bias"])
            ) / aipw["MCSD"]
            checks = {
                "minimum_wang_absolute_bias": abs(wang["Bias"])
                >= float(
                    protocol["scientific_bias_gates"][
                        "minimum_wang_absolute_bias"
                    ]
                ),
                "standardized_aipw_bias_improvement": (
                    standardized_improvement
                    >= float(
                        protocol["scientific_bias_gates"][
                            "minimum_standardized_aipw_bias_improvement"
                        ]
                    )
                ),
            }
            details.append(
                {
                    "cell": cell,
                    "method": "paired-bias-comparison",
                    "parameter": "beta",
                    "standardized_improvement": standardized_improvement,
                    "checks": checks,
                    "passed": all(checks.values()),
                }
            )

    retained = len(records) == len(protocol["cells"]) * int(
        protocol["stages"][stage_name]["replications"]
    )
    return bool(all(item["passed"] for item in details) and retained), details


def _summary_row(
    summaries: list[dict[str, Any]],
    cell: str,
    method: str,
    parameter: str,
) -> dict[str, Any]:
    matches = [
        row
        for row in summaries
        if row["cell"] == cell
        and row["method"] == method
        and row["parameter"] == parameter
    ]
    if len(matches) != 1:
        raise ValueError(f"summary row is not unique: {cell}/{method}/{parameter}")
    return matches[0]


def _design(item: dict[str, Any]) -> AIPWDesign:
    values = dict(item["design"])
    values["model"] = ModelKind.CLUSTER_SPECIFIC_BASELINE
    values["correctness"] = AIPWCorrectness(item["correctness"])
    values["grid"] = tuple(float(value) for value in values["grid"])
    design = AIPWDesign(**values)
    design.validate()
    return design


def _inside_ratio(
    numerator: float,
    denominator: float,
    bounds: list[float],
) -> bool:
    if not np.isfinite(numerator) or not np.isfinite(denominator):
        return False
    if denominator <= 0:
        return False
    ratio = numerator / denominator
    return float(bounds[0]) <= ratio <= float(bounds[1])


def _sample_sha256(sample: Any) -> str:
    digest = sha256()
    for name in (
        "cluster_id",
        "additive_covariate",
        "multiplicative_covariate",
        "censoring_time",
        "visit_offsets",
        "observation_subject",
        "visit_time",
        "panel_count",
    ):
        array = np.ascontiguousarray(getattr(sample, name))
        digest.update(name.encode("utf-8"))
        digest.update(array.dtype.str.encode("utf-8"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _verify_prerequisites(stage_path: Path, stage: dict[str, Any]) -> None:
    for item in stage.get("prerequisites", []):
        path = _resolve_reference(stage_path, str(item["path"]))
        _verify_sha(path, str(item["sha256"]), str(item["label"]))
        report = _load_json(path)
        if report.get("passed") is not True:
            raise ValueError(f"prerequisite did not pass: {item['label']}")


def _resolve_reference(config_path: Path, reference: str) -> Path:
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate
    experiment_root = config_path.parents[3]
    return (experiment_root / candidate).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return document


def _verify_sha(path: Path, expected: str, label: str) -> None:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} hash mismatch: expected {expected}, got {actual}")


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _new_output_directory(root: Path, stage: str, study: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = root / stage / study / timestamp
    output.mkdir(parents=True, exist_ok=False)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_manifest(
    output: Path,
    artifacts: dict[str, Path],
    *,
    runner_sha256: str,
    wang_sha256: str,
    aipw_sha256: str,
) -> None:
    manifest = {
        "schema_version": "wang-2024-same-data-manifest-1",
        "runner_sha256": runner_sha256,
        "wang_implementation_sha256": wang_sha256,
        "aipw_implementation_sha256": aipw_sha256,
        "artifacts": {
            name: {"path": str(path), "sha256": _sha256_file(path)}
            for name, path in artifacts.items()
        },
    }
    _write_json(output / "manifest.json", manifest)


def _print_progress(completed: int, total: int, record: dict[str, Any]) -> None:
    interval = max(1, total // 20)
    if completed == total or completed % interval == 0:
        print(
            f"[{completed}/{total}] {record['cell']} "
            f"rep={record['replication']} "
            f"aipw={record['aipw']['success']} "
            f"wang={record['wang']['success']}",
            flush=True,
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    return parser


def main() -> None:
    arguments = _build_parser().parse_args()
    output = run_same_data_stage(
        arguments.stage_config,
        results_root=arguments.results_root,
    )
    print(output, flush=True)


if __name__ == "__main__":
    main()
