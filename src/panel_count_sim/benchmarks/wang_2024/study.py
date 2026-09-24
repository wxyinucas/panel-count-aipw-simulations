"""Auditable smoke, calibration, and same-data preflight for Wang 2024."""

from __future__ import annotations

import argparse
import csv
import json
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
from ...validation.provenance import wang_2024_implementation_hash
from ...validation.provenance import aipw_comparison_implementation_hash
from .dgm import simulate_wang_2024_replication
from .estimator import fit_wang_2024, fit_wang_2024_project_sample
from .model import (
    WangBaselineModel,
    WangBaselineShape,
    WangCovariateDesign,
    WangSimulationDesign,
)


ORIGINAL_STAGE_SCHEMA = "wang-2024-original-stage-1"
PREFLIGHT_SCHEMA = "wang-2024-same-data-preflight-1"


def run_original_stage(
    stage_config_path: Path | str,
    *,
    results_root: Path | str,
) -> Path:
    """Run an authorized original-paper smoke or calibration stage."""

    stage_path = Path(stage_config_path).resolve()
    stage = _load_json(stage_path)
    if stage.get("schema_version") != ORIGINAL_STAGE_SCHEMA:
        raise ValueError("unsupported Wang original-stage schema")
    if stage.get("simulation_authorized") is not True:
        raise PermissionError("Wang original-paper stage is not authorized")
    design_path = _resolve_reference(stage_path, str(stage["design_path"]))
    _verify_sha(design_path, str(stage["design_sha256"]), "Wang design")
    expected_core = str(stage["implementation_sha256"])
    actual_core = wang_2024_implementation_hash()
    if actual_core != expected_core:
        raise ValueError("Wang statistical-core hash mismatch")
    design_document = _load_json(design_path)
    cells = _original_designs(design_document)
    replications = int(stage["replications"])
    if replications <= 0:
        raise ValueError("replications must be positive")
    master_seed = int(stage["master_seed"])

    output = _new_output_directory(
        Path(results_root),
        str(stage["stage"]),
        "wang_2024_v1",
    )
    started = perf_counter()
    records: list[dict[str, Any]] = []
    total = len(cells) * replications
    completed = 0
    for cell, published in cells:
        for replication in range(replications):
            row = _run_original_replication(
                cell,
                published,
                master_seed=master_seed,
                replication=replication,
            )
            records.append(row)
            completed += 1
            if completed == total or completed % max(1, total // 10) == 0:
                print(
                    f"[{completed}/{total}] {cell.scenario_id} "
                    f"rep={replication} success={row['success']}",
                    flush=True,
                )
    summaries = _summarize_original(records)
    passed, gate_details = _evaluate_original_gates(stage, summaries, records)
    elapsed = perf_counter() - started
    report = {
        "schema_version": "wang-2024-original-report-1",
        "stage": stage["stage"],
        "passed": passed,
        "replications_per_cell": replications,
        "master_seed": master_seed,
        "design_sha256": _sha256_file(design_path),
        "stage_config_sha256": _sha256_file(stage_path),
        "implementation_sha256": actual_core,
        "elapsed_seconds": elapsed,
        "gate_details": gate_details,
        "summaries": summaries,
    }
    raw_path = output / "raw_records.jsonl"
    raw_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    summary_path = output / "summary.csv"
    _write_csv(summary_path, summaries)
    report_path = output / "report.json"
    _write_json(report_path, report)
    _write_manifest(
        output,
        {
            "stage_config": stage_path,
            "design": design_path,
            "raw_records": raw_path,
            "summary": summary_path,
            "report": report_path,
        },
        implementation_sha256=actual_core,
    )
    if not passed:
        raise RuntimeError(f"Wang stage failed frozen gates: {output}")
    return output


def run_same_data_preflight(
    preflight_config_path: Path | str,
    *,
    results_root: Path | str,
) -> Path:
    """Run the authorized structural AIPW-II versus Wang-II preflight."""

    config_path = Path(preflight_config_path).resolve()
    document = _load_json(config_path)
    if document.get("schema_version") != PREFLIGHT_SCHEMA:
        raise ValueError("unsupported Wang same-data preflight schema")
    if document.get("preflight_authorized") is not True:
        raise PermissionError("Wang same-data preflight is not authorized")
    expected_wang = str(document["wang_implementation_sha256"])
    actual_wang = wang_2024_implementation_hash()
    if actual_wang != expected_wang:
        raise ValueError("Wang statistical-core hash mismatch")
    expected_aipw = str(document["aipw_implementation_sha256"])
    actual_aipw = aipw_comparison_implementation_hash()
    if actual_aipw != expected_aipw:
        raise ValueError("AIPW same-data implementation hash mismatch")
    master_seed = int(document["master_seed"])
    output = _new_output_directory(
        Path(results_root),
        "preflight",
        "wang_2024_same_data_v1",
    )
    started = perf_counter()
    rows: list[dict[str, Any]] = []
    for item in document["cells"]:
        design = _same_data_design(item)
        rng = replication_rng(master_seed, str(item["cell"]), 0)
        generated = generate_aipw_dataset(design, rng)
        sample_hash = _sample_sha256(generated.observed)
        aipw = fit_aipw(generated.observed, ModelKind.CLUSTER_SPECIFIC_BASELINE)
        wang = fit_wang_2024_project_sample(
            generated.observed,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )
        rows.append(
            {
                "cell": str(item["cell"]),
                "attendance_role": str(item["attendance_role"]),
                "sample_sha256": sample_hash,
                "n_observations": generated.observed.n_observations,
                "aipw_success": aipw.diagnostics.success,
                "aipw_beta": aipw.beta,
                "aipw_gamma": aipw.gamma,
                "aipw_beta_error": aipw.beta - design.beta,
                "aipw_gamma_error": aipw.gamma - design.gamma,
                "aipw_score_infinity_norm": (
                    aipw.diagnostics.score_infinity_norm
                ),
                "aipw_jacobian_condition": (
                    aipw.diagnostics.jacobian_condition_number
                ),
                "aipw_minimum_working_probability": (
                    aipw.diagnostics.minimum_working_probability
                ),
                "wang_success": wang.diagnostics.success,
                "wang_beta": float(wang.estimate[0]),
                "wang_beta_error": float(wang.estimate[0] - design.beta),
                "wang_score_infinity_norm": (
                    wang.diagnostics.score_infinity_norm
                ),
                "wang_sensitivity_condition": (
                    wang.diagnostics.sensitivity_condition_number
                ),
                "wang_inferential_scope": (
                    "formal_calibration"
                    if item["attendance_role"] == "noninformative"
                    else "descriptive_misspecification"
                ),
            }
        )
    passed, gate_details = _evaluate_preflight_gates(document, rows)
    report = {
        "schema_version": "wang-2024-same-data-preflight-report-1",
        "passed": passed,
        "master_seed": master_seed,
        "config_sha256": _sha256_file(config_path),
        "wang_implementation_sha256": actual_wang,
        "aipw_implementation_sha256": actual_aipw,
        "elapsed_seconds": perf_counter() - started,
        "gate_details": gate_details,
        "cells": rows,
    }
    rows_path = output / "cell_diagnostics.csv"
    _write_csv(rows_path, rows)
    report_path = output / "preflight_report.json"
    _write_json(report_path, report)
    _write_manifest(
        output,
        {
            "preflight_config": config_path,
            "cell_diagnostics": rows_path,
            "report": report_path,
        },
        implementation_sha256=actual_wang,
    )
    if not passed:
        raise RuntimeError(f"Wang same-data preflight failed: {output}")
    return output


def _run_original_replication(
    design: WangSimulationDesign,
    published: dict[str, float],
    *,
    master_seed: int,
    replication: int,
) -> dict[str, Any]:
    started = perf_counter()
    try:
        generated = simulate_wang_2024_replication(
            design,
            master_seed=master_seed,
            replication_id=replication,
        )
        fit = fit_wang_2024(generated.observed, design.model)
        estimate = float(fit.estimate[0])
        standard_error = float(fit.standard_error[0])
        success = bool(
            fit.diagnostics.success
            and np.isfinite(estimate)
            and np.isfinite(standard_error)
            and standard_error > 0
        )
        exception = None
    except Exception as error:  # retained as a failed replication
        estimate = float("nan")
        standard_error = float("nan")
        success = False
        exception = {"type": type(error).__name__, "message": str(error)}
    return {
        "scenario_id": design.scenario_id,
        "model": design.model.value,
        "replication": replication,
        "truth": design.beta[0],
        "estimate": estimate,
        "standard_error": standard_error,
        "covered": bool(
            success
            and abs(estimate - design.beta[0]) <= 1.96 * standard_error
        ),
        "success": success,
        "published_target": published,
        "elapsed_seconds": perf_counter() - started,
        "exception": exception,
    }


def _summarize_original(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    scenario_ids = list(dict.fromkeys(str(row["scenario_id"]) for row in records))
    for scenario_id in scenario_ids:
        rows = [row for row in records if row["scenario_id"] == scenario_id]
        successful = [row for row in rows if row["success"]]
        estimates = np.asarray(
            [row["estimate"] for row in successful],
            dtype=np.float64,
        )
        standard_errors = np.asarray(
            [row["standard_error"] for row in successful],
            dtype=np.float64,
        )
        published = rows[0]["published_target"]
        result.append(
            {
                "scenario_id": scenario_id,
                "model": rows[0]["model"],
                "n_success": len(successful),
                "R": len(rows),
                "EST": float(estimates.mean()) if estimates.size else float("nan"),
                "SSE": (
                    float(estimates.std(ddof=1))
                    if estimates.size > 1
                    else float("nan")
                ),
                "ESE": (
                    float(standard_errors.mean())
                    if standard_errors.size
                    else float("nan")
                ),
                "CP": (
                    float(np.mean([row["covered"] for row in successful]))
                    if successful
                    else float("nan")
                ),
                "published_EST": float(published["EST"]),
                "published_SSE": float(published["SSE"]),
                "published_ESE": float(published["ESE"]),
                "published_CP": float(published["CP"]),
            }
        )
    return result


def _evaluate_original_gates(
    stage: dict[str, Any],
    summaries: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    gates = stage["acceptance_gates"]
    details: list[dict[str, Any]] = []
    is_smoke = str(stage["stage"]) == "smoke"
    for row in summaries:
        success_fraction = row["n_success"] / row["R"]
        checks: dict[str, bool] = {
            "success_fraction": success_fraction
            >= float(gates["minimum_success_fraction"]),
        }
        if not is_smoke:
            checks.update(
                {
                    "published_EST": abs(row["EST"] - row["published_EST"])
                    <= float(gates["maximum_absolute_est_difference"]),
                    "published_SSE_ratio": _inside_ratio(
                        row["SSE"],
                        row["published_SSE"],
                        gates["published_scale_ratio_bounds"],
                    ),
                    "published_ESE_ratio": _inside_ratio(
                        row["ESE"],
                        row["published_ESE"],
                        gates["published_scale_ratio_bounds"],
                    ),
                    "internal_ESE_SSE_ratio": _inside_ratio(
                        row["ESE"],
                        row["SSE"],
                        gates["internal_ese_sse_ratio_bounds"],
                    ),
                    "coverage": (
                        float(gates["coverage_bounds"][0])
                        <= row["CP"]
                        <= float(gates["coverage_bounds"][1])
                    ),
                }
            )
        details.append(
            {
                "scenario_id": row["scenario_id"],
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    no_unretained_records = len(records) == sum(row["R"] for row in summaries)
    return bool(all(item["passed"] for item in details) and no_unretained_records), details


def _evaluate_preflight_gates(
    document: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[bool, list[dict[str, Any]]]:
    gates = document["acceptance_gates"]
    details: list[dict[str, Any]] = []
    for row in rows:
        checks = {
            "aipw_success": bool(row["aipw_success"]),
            "wang_success": bool(row["wang_success"]),
            "aipw_theta_error": max(
                abs(float(row["aipw_beta_error"])),
                abs(float(row["aipw_gamma_error"])),
            )
            <= float(gates["maximum_aipw_theta_error"]),
            "aipw_condition": float(row["aipw_jacobian_condition"])
            <= float(gates["maximum_condition_number"]),
            "wang_condition": float(row["wang_sensitivity_condition"])
            <= float(gates["maximum_condition_number"]),
            "aipw_working_positivity": float(
                row["aipw_minimum_working_probability"]
            )
            >= float(gates["minimum_working_probability"]),
        }
        if row["attendance_role"] == "noninformative":
            checks["wang_calibration_beta_error"] = abs(
                float(row["wang_beta_error"])
            ) <= float(gates["maximum_wang_calibration_beta_error"])
        details.append(
            {
                "cell": row["cell"],
                "checks": checks,
                "passed": all(checks.values()),
            }
        )
    return all(item["passed"] for item in details), details


def _original_designs(
    document: dict[str, Any],
) -> list[tuple[WangSimulationDesign, dict[str, float]]]:
    section = document["original_paper_reproduction"]
    common = section["common_parameters"]
    result = []
    for cell in section["cells"]:
        design = WangSimulationDesign(
            scenario_id=str(cell["scenario_id"]),
            model=WangBaselineModel(cell["model"]),
            baseline_shape=WangBaselineShape(common["baseline_shape"]),
            n_clusters=int(common["n_clusters"]),
            cluster_size=int(common["cluster_size"]),
            beta=tuple(float(value) for value in common["beta"]),
            cluster_effect_variance=float(
                common["cluster_effect_variance"]
            ),
            covariate_design=WangCovariateDesign(cell["covariate_design"]),
            tau=float(common["tau"]),
            censoring_lower_fraction=float(
                common["censoring_lower_fraction"]
            ),
            censoring_upper_fraction=float(
                common["censoring_upper_fraction"]
            ),
            observation_rate=float(common["observation_rate"]),
        )
        design.validate()
        result.append((design, dict(cell["published_target"])))
    return result


def _same_data_design(item: dict[str, Any]) -> AIPWDesign:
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
    ratio = numerator / denominator
    return float(bounds[0]) <= ratio <= float(bounds[1])


def _sample_sha256(sample) -> str:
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


def _load_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return document


def _resolve_reference(config_path: Path, reference: str) -> Path:
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate
    experiment_root = config_path.parents[3]
    return (experiment_root / candidate).resolve()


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
    implementation_sha256: str,
) -> None:
    manifest = {
        "schema_version": "wang-2024-artifact-manifest-1",
        "implementation_sha256": implementation_sha256,
        "artifacts": {
            name: {
                "path": str(path),
                "sha256": _sha256_file(path),
            }
            for name, path in artifacts.items()
        },
    }
    _write_json(output / "manifest.json", manifest)


def _verify_sha(path: Path, expected: str, label: str) -> None:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} hash mismatch: expected {expected}, got {actual}")


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    original = subparsers.add_parser("original")
    original.add_argument("--stage-config", type=Path, required=True)
    original.add_argument("--results-root", type=Path, default=Path("results"))
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--config", type=Path, required=True)
    preflight.add_argument("--results-root", type=Path, default=Path("results"))
    return parser


def main() -> None:
    arguments = _build_parser().parse_args()
    if arguments.command == "original":
        output = run_original_stage(
            arguments.stage_config,
            results_root=arguments.results_root,
        )
    else:
        output = run_same_data_preflight(
            arguments.config,
            results_root=arguments.results_root,
        )
    print(output, flush=True)


if __name__ == "__main__":
    main()
