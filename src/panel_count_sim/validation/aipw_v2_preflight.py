"""Design-matched structural preflight for the unified AIPW version 2."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..simulation.aipw_dgm import AIPWDesign
from ..simulation.aipw_v2_protocol import AIPWV2Protocol, load_aipw_v2_protocol
from .aipw_preflight import (
    AIPWPreflightControls,
    _run_preflight_suite,
    protocol_matched_preflight_plan,
)


SCHEMA_VERSION = "aipw-v2-preflight-1"


def v2_preflight_plan(
    protocol: AIPWV2Protocol,
) -> tuple[AIPWPreflightControls, tuple[AIPWDesign, ...], AIPWDesign]:
    """Resolve the pre-authorized structural plan without drawing data."""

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
        for scenario in protocol.required_preflight_scenarios()
    )
    projected = protocol.base_protocol.projected_centering_design(
        n_clusters=controls.total_clusters
    )
    return controls, designs, projected


def run_v2_preflight(
    protocol: AIPWV2Protocol,
    *,
    max_workers: int | None = None,
) -> dict[str, Any]:
    controls, designs, projected = v2_preflight_plan(protocol)
    workers = (
        int(protocol.preflight_spec["workers"])
        if max_workers is None
        else int(max_workers)
    )
    report = _run_preflight_suite(
        controls,
        designs,
        projected,
        protocol.base_protocol.estimator_options,
        protocol_config_hash=protocol.source_sha256,
        design_version=str(protocol.document["protocol_version"]),
        max_workers=workers,
        blocking_result_count=len(designs),
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "passed" if report.passed else "failed",
        "protocol": {
            "path": str(protocol.source_path),
            "sha256": protocol.source_sha256,
            "version": protocol.document["protocol_version"],
        },
        "new_design_preflight": report.to_dict(),
        "reused_variance_design_evidence": _reused_variance_evidence(protocol),
        "implementation_hash": _implementation_hash(),
        "interpretation": (
            "Local truth-root and rank support for new version-2 DGM cells; "
            "not Monte Carlo operating-characteristic evidence."
        ),
    }


def write_v2_preflight(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite preflight artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _reused_variance_evidence(protocol: AIPWV2Protocol) -> dict[str, Any]:
    root = protocol.extension_protocol.source_path.parents[3]
    evidence_mode = str(protocol.document.get("evidence_mode", "historical_archive"))
    ledger_path: Path | None = None
    if evidence_mode == "clean_reproduction":
        reference = protocol.preflight_spec["reused_variance_evidence"]
        path = root / str(reference["path"])
        expected = str(reference["sha256"])
    else:
        ledger_path = protocol.extension_protocol.source_path.with_name(
            "preflight_ledger.json"
        )
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if ledger.get("status") != "completed_passed":
            raise ValueError("extension preflight ledger did not pass")
        if ledger.get("protocol_sha256") != protocol.extension_protocol.source_sha256:
            raise ValueError("extension preflight ledger protocol mismatch")
        path = root / str(ledger["report"])
        expected = str(ledger["report_sha256"])
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("extension preflight report hash mismatch")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("status") != "passed":
        raise ValueError("extension preflight report did not pass")
    results = document["new_design_preflight"]["results"]
    ni_results = {
        str(item["design"]["design_version"]).rsplit("_", 1)[-1]: item
        for item in results
        if "_NI-" in str(item["design"]["design_version"])
    }
    if set(ni_results) != {"NI-BC", "NI-P", "NI-Q"}:
        raise ValueError("extension preflight NI cell set has drifted")
    if not all(bool(item["passed"]) for item in ni_results.values()):
        raise ValueError("an extension NI preflight cell did not pass")
    projected = document["new_design_preflight"]["projected_centering"]
    if not bool(projected["passed"]):
        raise ValueError("extension NI projected-centering gate did not pass")
    evidence = {
        "path": str(path),
        "sha256": actual,
        "passed": True,
        "scope": ["NI-BC-VAR", "NI-P-VAR", "NI-Q-VAR"],
        "matched_extension_cells": sorted(ni_results),
        "projected_centering_maximum_standardized_mean": projected[
            "maximum_standardized_absolute_mean"
        ],
        "note": (
            "The NI DGM and estimating roots match the completed extension "
            "preflight. The additional naive unprofiled variance is a "
            "deterministic post-fit diagnostic."
        ),
    }
    if ledger_path is not None:
        evidence["ledger_path"] = str(ledger_path)
        evidence["ledger_sha256"] = sha256(ledger_path.read_bytes()).hexdigest()
    return evidence


def _implementation_hash() -> str:
    paths = (
        Path(__file__),
        Path(__file__).with_name("aipw_preflight.py"),
        Path(__file__).parents[1] / "estimators" / "aipw.py",
        Path(__file__).parents[1] / "simulation" / "aipw_dgm.py",
        Path(__file__).parents[1] / "simulation" / "aipw_v2_protocol.py",
    )
    digest = sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    protocol = load_aipw_v2_protocol(arguments.protocol)
    payload = run_v2_preflight(protocol, max_workers=arguments.workers)
    write_v2_preflight(arguments.output, payload)
    print(json.dumps({"status": payload["status"], "output": str(arguments.output)}))
    return 0 if payload["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
