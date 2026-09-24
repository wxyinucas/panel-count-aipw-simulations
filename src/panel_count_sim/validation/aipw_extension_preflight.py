"""Design-matched structural preflight for the AIPW external-design extension."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from ..simulation.aipw_dgm import AIPWDesign, generate_aipw_dataset
from ..simulation.aipw_extension_protocol import (
    AIPWExtensionProtocol,
    load_aipw_extension_protocol,
)
from .aipw_preflight import (
    AIPWPreflightControls,
    _run_preflight_suite,
    protocol_matched_preflight_plan,
)


SCHEMA_VERSION = "aipw-extension-preflight-1"


def extension_preflight_plan(
    protocol: AIPWExtensionProtocol,
) -> tuple[AIPWPreflightControls, tuple[AIPWDesign, ...], AIPWDesign]:
    """Resolve the frozen plan without generating data or starting a run."""

    parent_controls, _, _, _ = protocol_matched_preflight_plan(
        protocol.base_protocol
    )
    specification = protocol.preflight_spec
    controls = replace(
        parent_controls,
        clusters_per_batch=int(specification["clusters_per_batch"]),
        n_batches=int(specification["n_batches"]),
        master_seed=int(specification["master_seed"]),
        batch_assignment=str(specification["batch_assignment"]),
    )
    controls.validate()
    designs = tuple(
        scenario.design_for_clusters(controls.total_clusters)
        for scenario in protocol.preflight_scenarios()
    )
    projected = protocol.scenario("NI-BC").design_for_clusters(
        controls.total_clusters
    )
    return controls, designs, projected


def run_extension_preflight(
    protocol: AIPWExtensionProtocol,
    *,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Run all new population designs plus the frozen positivity diagnostic."""

    controls, designs, projected = extension_preflight_plan(protocol)
    workers = (
        int(protocol.preflight_spec["workers"])
        if max_workers is None
        else int(max_workers)
    )
    parent_options = protocol.base_protocol.estimator_options
    report = _run_preflight_suite(
        controls,
        designs,
        projected,
        parent_options,
        protocol_config_hash=protocol.source_sha256,
        design_version=str(protocol.document["protocol_version"]),
        max_workers=workers,
        blocking_result_count=len(designs),
    )
    positivity = _joint_positivity_diagnostic(protocol, controls)
    reused = _validate_reused_preflight(protocol)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if report.passed and positivity["passed"] else "failed",
        "extension_protocol": {
            "path": str(protocol.source_path),
            "sha256": protocol.source_sha256,
            "version": protocol.document["protocol_version"],
        },
        "base_protocol": {
            "path": str(protocol.base_protocol.source_path),
            "sha256": protocol.base_protocol.source_sha256,
            "version": protocol.base_protocol.protocol_version,
        },
        "reused_v11_population_preflight": reused,
        "new_design_preflight": report.to_dict(),
        "joint_positivity": positivity,
        "implementation_hash": _implementation_hash(),
        "interpretation": (
            "Local numerical support for the frozen extension designs; not a "
            "global identification proof and not Monte Carlo operating-characteristic "
            "evidence."
        ),
    }
    return payload


def write_extension_preflight(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _joint_positivity_diagnostic(
    protocol: AIPWExtensionProtocol, controls: AIPWPreflightControls
) -> dict[str, Any]:
    scenario = protocol.scenario("POS-P")
    design = scenario.design_for_clusters(controls.total_clusters)
    generated = generate_aipw_dataset(
        design,
        np.random.default_rng(
            np.random.SeedSequence([controls.master_seed, 99173])
        ),
    )
    probabilities = generated.individual_attendance_probability.reshape(
        design.n_clusters, design.cluster_size, len(design.grid) - 1
    )
    left, right = np.triu_indices(design.cluster_size, k=1)
    pair = probabilities[:, left, :] * probabilities[:, right, :]
    flattened = pair.ravel()
    minimum = float(np.min(flattened))
    fifth = float(np.quantile(flattened, 0.05))
    median = float(np.median(flattened))
    gate = protocol.preflight_spec["joint_positivity_gate"]
    passed = bool(
        minimum >= float(gate["minimum_true_pair_probability"])
        and float(gate["minimum_fifth_percentile"])
        <= fifth
        <= float(gate["maximum_fifth_percentile"])
    )
    return {
        "scenario_id": scenario.scenario_id,
        "definition": (
            "true conditional joint attendance probability for each within-center "
            "pair and post-anchor visit"
        ),
        "n_pair_visit_probabilities": int(flattened.size),
        "minimum": minimum,
        "fifth_percentile": fifth,
        "median": median,
        "gates": dict(gate),
        "passed": passed,
    }


def _validate_reused_preflight(protocol: AIPWExtensionProtocol) -> dict[str, Any]:
    specification = protocol.preflight_spec
    experiment_root = protocol.source_path.parents[3]
    path = experiment_root / str(specification["reuse_v11_report"])
    expected = str(specification["reuse_v11_report_sha256"])
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("reused v11 preflight hash mismatch")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise ValueError("reused v11 preflight did not pass")
    return {
        "path": str(path),
        "sha256": actual,
        "passed": True,
        "scope": "N100 cells reuse the unchanged v13 population DGM",
    }


def _implementation_hash() -> str:
    paths = (
        Path(__file__),
        Path(__file__).with_name("aipw_preflight.py"),
        Path(__file__).parents[1] / "simulation" / "aipw_dgm.py",
        Path(__file__).parents[1] / "simulation" / "aipw_extension_protocol.py",
        Path(__file__).parents[1] / "estimators" / "aipw.py",
    )
    digest = sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    payload = run_extension_preflight(
        load_aipw_extension_protocol(arguments.protocol),
        max_workers=arguments.workers,
    )
    write_extension_preflight(arguments.output, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "report": str(arguments.output),
                "joint_positivity": payload["joint_positivity"],
                "new_design_count": len(
                    payload["new_design_preflight"]["results"]
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if payload["status"] == "passed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
