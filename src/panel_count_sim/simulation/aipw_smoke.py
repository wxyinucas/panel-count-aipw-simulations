"""Authorized R=2 smoke runner for the four AIPW union-model cells."""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from ..config import ModelKind
from ..estimators.aipw import fit_aipw
from ..validation.provenance import aipw_smoke_implementation_hash
from .aipw_dgm import (
    AIPWBranch,
    AIPWDesign,
    generate_aipw_dataset,
    legacy_v1_smoke_designs,
)


SCHEMA_VERSION = "aipw-smoke-1"


@dataclass(frozen=True, slots=True)
class AIPWSmokeControls:
    """Frozen controls for the first authorized replication run."""

    replications: int = 2
    n_clusters: int = 200
    master_seed: int = 20261122

    def validate(self) -> None:
        if self.replications != 2:
            raise ValueError("this command is restricted to the authorized R=2 smoke")
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        if self.master_seed < 0:
            raise ValueError("master_seed cannot be negative")


def run_aipw_smoke(
    output_directory: Path,
    controls: AIPWSmokeControls | None = None,
) -> dict[str, Any]:
    """Run exactly four cells by two replications and write immutable-style output."""

    frozen = AIPWSmokeControls() if controls is None else controls
    frozen.validate()
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(f"smoke output directory is not empty: {output_directory}")
    output_directory.mkdir(parents=True, exist_ok=True)
    designs = legacy_v1_smoke_designs(n_clusters=frozen.n_clusters)
    records: list[dict[str, Any]] = []
    started = perf_counter()
    for model_index, design in enumerate(designs):
        for replication in range(frozen.replications):
            seed_material = [
                frozen.master_seed,
                model_index,
                replication,
            ]
            rng = np.random.default_rng(np.random.SeedSequence(seed_material))
            replication_started = perf_counter()
            generated = generate_aipw_dataset(design, rng)
            generation_seconds = perf_counter() - replication_started
            fit_started = perf_counter()
            fit = fit_aipw(generated.observed, design.model)
            fit_seconds = perf_counter() - fit_started
            elapsed_seconds = perf_counter() - replication_started
            record = {
                "schema_version": SCHEMA_VERSION,
                "model": design.model.value,
                "branch": design.branch.value,
                "replication": replication,
                "seed_material": seed_material,
                "estimate": fit.estimate.tolist(),
                "standard_error": fit.standard_error.tolist(),
                "truth": [design.beta, design.gamma],
                "success": fit.diagnostics.success,
                "diagnostics": {
                    "solver_converged": fit.diagnostics.solver_converged,
                    "identified": fit.diagnostics.identified,
                    "working_positivity_satisfied": (
                        fit.diagnostics.working_positivity_satisfied
                    ),
                    "variance_available": fit.diagnostics.variance_available,
                    "score_infinity_norm": fit.diagnostics.score_infinity_norm,
                    "jacobian_condition_number": (
                        fit.diagnostics.jacobian_condition_number
                    ),
                    "minimum_working_probability": (
                        fit.diagnostics.minimum_working_probability
                    ),
                    "maximum_working_probability": (
                        fit.diagnostics.maximum_working_probability
                    ),
                    "message": fit.diagnostics.message,
                },
                "timing_seconds": {
                    "generation": generation_seconds,
                    "fit": fit_seconds,
                    "total": elapsed_seconds,
                },
            }
            records.append(record)
            print(
                f"[{len(records):02d}/08] {design.model.value}/{design.branch.value} "
                f"r={replication}: success={fit.diagnostics.success} "
                f"elapsed={elapsed_seconds:.3f}s",
                flush=True,
            )

    elapsed = perf_counter() - started
    records_path = output_directory / "replications.jsonl"
    records_path.write_text(
        "".join(json.dumps(record, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )
    per_fit = np.asarray(
        [record["timing_seconds"]["total"] for record in records],
        dtype=np.float64,
    )
    serial_r200_seconds = float(per_fit.mean() * len(designs) * 200)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if all(record["success"] for record in records) else "failed",
        "controls": asdict(frozen),
        "design_version": designs[0].design_version,
        "designs": [_jsonable(asdict(design)) for design in designs],
        "implementation_hash": aipw_smoke_implementation_hash(),
        "records": {
            "path": records_path.name,
            "count": len(records),
        },
        "timing_seconds": {
            "wall": elapsed,
            "per_fit_mean": float(per_fit.mean()),
            "per_fit_median": float(np.median(per_fit)),
            "per_fit_min": float(per_fit.min()),
            "per_fit_max": float(per_fit.max()),
        },
        "r200_projection": {
            "fits": len(designs) * 200,
            "serial_seconds": serial_r200_seconds,
            "serial_hours": serial_r200_seconds / 3600.0,
            "ideal_four_worker_hours": serial_r200_seconds / 4.0 / 3600.0,
            "planning_four_worker_hours_with_20pct_overhead": (
                serial_r200_seconds / 4.0 * 1.2 / 3600.0
            ),
            "basis": "mean observed R=2 elapsed time per independent fit",
        },
        "runtime": {
            "logical_cpu_count": os.cpu_count(),
            "parallel_execution_used": False,
        },
    }
    manifest_path = output_directory / "smoke_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _jsonable(value: Any) -> Any:
    if isinstance(value, (ModelKind, AIPWBranch)):
        return value.value
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--master-seed", type=int, default=20261122)
    parser.add_argument("--clusters", type=int, default=200)
    arguments = parser.parse_args()
    manifest = run_aipw_smoke(
        arguments.output,
        AIPWSmokeControls(
            n_clusters=arguments.clusters,
            master_seed=arguments.master_seed,
        ),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
