"""Design-matched R=2 smoke through the complete Model-II production path.

The command is intentionally separate from the archived four-cell version-1 smoke.
It reads every design and solver value from the resolved protocol and never advances
to R=200 automatically.
"""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import AIPWCorrectness, ModelKind
from ..estimators.aipw import _initial_stack, _prepare_aipw_data
from ..estimators.aipw_comparators import (
    ModelIIComparisonMethod,
    comparison_initial_from_aipw,
    fit_model_ii_comparator_prepared,
)
from ..validation.provenance import (
    aipw_comparison_implementation_hash,
    aipw_production_smoke_implementation_hash,
)
from .aipw_dgm import AIPWDesign, generate_aipw_dataset
from .aipw_protocol import (
    AIPWProductionProtocol,
    load_aipw_production_protocol,
)


SCHEMA_VERSION = "aipw-production-smoke-2"


def production_smoke_plan(
    protocol: AIPWProductionProtocol,
) -> tuple[tuple[AIPWDesign, int, ModelIIComparisonMethod], ...]:
    """Return the exact ordered R=2 task plan without generating data."""

    specification = protocol.smoke_spec
    replications = int(specification["replications"])
    required_cells = list(specification["required_cells"])
    designs = protocol.core_designs()
    actual_cells = [f"M2-{design.correctness.value}" for design in designs]
    if actual_cells != required_cells:
        raise ValueError("smoke cell order differs from the frozen protocol")
    required_methods = tuple(
        ModelIIComparisonMethod(value)
        for value in specification["required_methods"]
    )
    if required_methods != protocol.methods:
        raise ValueError("smoke method order differs from the frozen protocol")
    return tuple(
        (design, replication, method)
        for design in designs
        for replication in range(replications)
        for method in required_methods
    )


def run_production_smoke(
    protocol: AIPWProductionProtocol,
    authorization_path: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Run the authorized design-matched R=2 smoke and write append-only output."""

    specification = protocol.smoke_spec
    authorization = _load_smoke_authorization(authorization_path, protocol)
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"smoke output directory is not empty: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)

    plan = production_smoke_plan(protocol)
    master_seed = int(specification["master_seed"])
    methods = protocol.methods
    designs = protocol.core_designs()
    records: list[dict[str, Any]] = []
    started = perf_counter()
    task_index = 0
    for design_index, design in enumerate(designs):
        for replication in range(int(specification["replications"])):
            seed_material = [master_seed, design_index, replication]
            rng = np.random.default_rng(np.random.SeedSequence(seed_material))
            generation_started = perf_counter()
            generated = generate_aipw_dataset(design, rng)
            generation_seconds = perf_counter() - generation_started
            preparation_started = perf_counter()
            observed_data = _prepare_aipw_data(
                generated.observed, protocol.estimator_options
            )
            full_data = _prepare_aipw_data(
                generated.full_data, protocol.estimator_options
            )
            preparation_seconds = perf_counter() - preparation_started
            aipw_stack: np.ndarray | None = None
            for method in methods:
                task_index += 1
                fit_started = perf_counter()
                data = (
                    full_data
                    if method is ModelIIComparisonMethod.FULL_DATA_ORACLE
                    else observed_data
                )
                warm_start = comparison_initial_from_aipw(
                    aipw_stack, data, method
                )
                fit = fit_model_ii_comparator_prepared(
                    data,
                    method,
                    options=protocol.estimator_options,
                    initial_override=warm_start,
                )
                if method is ModelIIComparisonMethod.AIPW and fit.success:
                    aipw_stack = fit.stacked_estimate.copy()
                fit_seconds = perf_counter() - fit_started
                finite_output = bool(
                    np.all(np.isfinite(fit.estimate))
                    and np.all(np.isfinite(fit.standard_error))
                    and np.all(np.isfinite(fit.covariance))
                    and np.isfinite(fit.score_infinity_norm)
                    and np.isfinite(fit.jacobian_condition_number)
                )
                boundary_hit = _has_boundary_hit(
                    data,
                    method,
                    fit.stacked_estimate,
                    protocol,
                )
                success = bool(fit.success and finite_output and not boundary_hit)
                scope = protocol.document["analysis"]["inferential_scope"][
                    method.value
                ][design.correctness.value]
                records.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "protocol_config_hash": protocol.source_sha256,
                        "cell": f"M2-{design.correctness.value}",
                        "correctness": design.correctness.value,
                        "method": method.value,
                        "inferential_scope": scope,
                        "replication": replication,
                        "seed_material": seed_material,
                        "input_data": (
                            "full_data"
                            if method is ModelIIComparisonMethod.FULL_DATA_ORACLE
                            else "observed_data"
                        ),
                        "estimate": fit.estimate.tolist(),
                        "standard_error": fit.standard_error.tolist(),
                        "truth": [design.beta, design.gamma],
                        "success": success,
                        "diagnostics": {
                            "estimator_success": fit.success,
                            "finite_output": finite_output,
                            "boundary_hit": boundary_hit,
                            "score_infinity_norm": fit.score_infinity_norm,
                            "jacobian_condition_number": fit.jacobian_condition_number,
                        },
                        "timing_seconds": {
                            "shared_data_generation": generation_seconds,
                            "shared_data_preparation": preparation_seconds,
                            "method_fit": fit_seconds,
                        },
                    }
                )
                print(
                    f"[{task_index:02d}/{len(plan):02d}] M2-{design.correctness.value}/"
                    f"{method.value}/r={replication}: success={success} "
                    f"fit={fit_seconds:.3f}s",
                    flush=True,
                )

    records_path = output_directory / "replications.jsonl"
    _atomic_text(
        records_path,
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
    )
    elapsed = perf_counter() - started
    fit_times = np.asarray(
        [record["timing_seconds"]["method_fit"] for record in records]
    )
    calibration_fits = len(designs) * len(methods) * int(
        protocol.calibration_spec["replications"]
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if all(record["success"] for record in records) else "failed",
        "protocol": {
            "path": str(protocol.source_path),
            "sha256": protocol.source_sha256,
            "version": protocol.protocol_version,
        },
        "authorization": {
            "path": str(authorization_path.resolve()),
            "schema_version": authorization["schema_version"],
        },
        "designs": [_jsonable(asdict(design)) for design in designs],
        "estimator_options": asdict(protocol.estimator_options),
        "methods": [method.value for method in methods],
        "implementation_hashes": {
            "smoke": aipw_production_smoke_implementation_hash(),
            "comparison": aipw_comparison_implementation_hash(),
        },
        "records": {"path": records_path.name, "count": len(records)},
        "timing_seconds": {
            "wall": elapsed,
            "method_fit_mean": float(fit_times.mean()),
            "method_fit_median": float(np.median(fit_times)),
        },
        "r200_projection": {
            "method_fits": calibration_fits,
            "serial_hours_from_method_fit_only": float(
                fit_times.mean() * calibration_fits / 3600.0
            ),
            "warning": "data-generation and orchestration costs must be added before authorization",
        },
        "runtime": {
            "logical_cpu_count": os.cpu_count(),
            "parallel_execution_used": False,
        },
        "automatic_R200_transition": False,
    }
    manifest_path = output_directory / "smoke_manifest.json"
    _atomic_text(manifest_path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _has_boundary_hit(
    data: Any,
    method: ModelIIComparisonMethod,
    estimate: np.ndarray,
    protocol: AIPWProductionProtocol,
) -> bool:
    _, full_lower, full_upper = _initial_stack(
        data, ModelKind.CLUSTER_SPECIFIC_BASELINE, protocol.estimator_options
    )
    alpha_stop = 2 + 2 * data.n_later_visits
    if method is ModelIIComparisonMethod.AIPW:
        lower, upper = full_lower, full_upper
    elif method is ModelIIComparisonMethod.IPW:
        lower = np.concatenate((full_lower[:2], full_lower[alpha_stop:]))
        upper = np.concatenate((full_upper[:2], full_upper[alpha_stop:]))
    elif method is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        lower, upper = full_lower[:alpha_stop], full_upper[:alpha_stop]
    else:
        lower, upper = full_lower[:2], full_upper[:2]
    tolerance = 1e-6 * np.maximum(1.0, np.maximum(np.abs(lower), np.abs(upper)))
    return bool(np.any(estimate - lower <= tolerance) or np.any(upper - estimate <= tolerance))


def _load_smoke_authorization(
    path: Path, protocol: AIPWProductionProtocol
) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    current = document.get("current_required")
    if not isinstance(current, dict):
        raise ValueError("smoke ledger lacks current_required authorization")
    if current.get("status") != "authorized_not_run":
        raise PermissionError("production-path smoke is not authorized by its ledger")
    if current.get("protocol_sha256") != protocol.source_sha256:
        raise ValueError("smoke authorization does not match the production protocol")
    if int(current.get("replications_per_cell", -1)) != int(
        protocol.smoke_spec["replications"]
    ):
        raise ValueError("smoke authorization replication count is inconsistent")
    return document


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (ModelKind, AIPWCorrectness, ModelIIComparisonMethod)):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    manifest = run_production_smoke(
        load_aipw_production_protocol(arguments.protocol),
        arguments.authorization,
        arguments.output,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
