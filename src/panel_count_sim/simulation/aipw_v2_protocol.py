"""Unified companion protocol for the paper-facing AIPW study.

The historical protocol may register frozen anchor and extension artifacts.  A
public clean-reproduction protocol instead registers evidence generated earlier
in the same fresh run.  Both modes use the same DGM and estimator definitions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..config import AIPWCorrectness, ModelKind
from .aipw_dgm import AIPWDesign
from .aipw_extension_protocol import (
    AIPWExtensionProtocol,
    load_aipw_extension_protocol,
)
from .aipw_protocol import AIPWProductionProtocol, load_aipw_production_protocol


SCHEMA_VERSION = "aipw-unified-protocol-2"


@dataclass(frozen=True, slots=True)
class AIPWV2Scenario:
    """One newly generated cell in the version-2 study."""

    scenario_id: str
    family: str
    paper_location: str
    model: ModelKind
    correctness: AIPWCorrectness
    methods: tuple[str, ...]
    variance_variants: tuple[str, ...]
    preflight: str
    design: AIPWDesign

    def design_for_clusters(self, n_clusters: int) -> AIPWDesign:
        candidate = replace(self.design, n_clusters=n_clusters)
        candidate.validate()
        return candidate


@dataclass(frozen=True, slots=True)
class AIPWV2Protocol:
    source_path: Path
    source_sha256: str
    document: dict[str, Any]
    base_protocol: AIPWProductionProtocol
    extension_protocol: AIPWExtensionProtocol
    scenarios: tuple[AIPWV2Scenario, ...]

    @property
    def preflight_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "preflight"))

    def required_preflight_scenarios(self) -> tuple[AIPWV2Scenario, ...]:
        return tuple(item for item in self.scenarios if item.preflight == "required")


def load_aipw_v2_protocol(path: Path | str) -> AIPWV2Protocol:
    source = Path(path).resolve()
    raw = source.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported AIPW v2 protocol schema")
    if document.get("status") != "design_candidate_simulation_not_authorized":
        raise ValueError("AIPW v2 must remain simulation-not-authorized")

    experiment_root = source.parents[3]
    base_ref = _mapping(document, "base_protocol")
    base_path = experiment_root / str(base_ref["path"])
    _verify_hash(base_path, str(base_ref["sha256"]), "base protocol")
    base = load_aipw_production_protocol(base_path)
    extension_ref = _mapping(document, "extension_protocol")
    extension_path = experiment_root / str(extension_ref["path"])
    _verify_hash(extension_path, str(extension_ref["sha256"]), "extension protocol")
    extension = load_aipw_extension_protocol(extension_path)

    evidence = document.get("inherited_evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("AIPW v2 requires inherited evidence references")
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("invalid inherited evidence entry")
        artifact = experiment_root / str(item["path"])
        _verify_hash(artifact, str(item["sha256"]), "inherited evidence")

    raw_scenarios = document.get("new_scenarios")
    if not isinstance(raw_scenarios, list):
        raise ValueError("AIPW v2 new_scenarios must be a list")
    scenarios = tuple(
        _resolve_scenario(item, base, extension) for item in raw_scenarios
    )
    preflight = _mapping(document, "preflight")
    evidence_mode = str(document.get("evidence_mode", "historical_archive"))
    if evidence_mode == "historical_archive":
        development = _mapping(preflight, "development_evidence")
        _verify_hash(
            experiment_root / str(development["path"]),
            str(development["sha256"]),
            "AIPW v2 development preflight",
        )
        superseded = _mapping(preflight, "superseded_confirmation_evidence")
        _verify_hash(
            experiment_root / str(superseded["path"]),
            str(superseded["sha256"]),
            "AIPW v2 superseded confirmation preflight",
        )
    elif evidence_mode == "clean_reproduction":
        reused = _mapping(preflight, "reused_variance_evidence")
        _verify_hash(
            experiment_root / str(reused["path"]),
            str(reused["sha256"]),
            "clean-reproduction extension preflight",
        )
    else:
        raise ValueError(f"unsupported AIPW v2 evidence mode: {evidence_mode}")
    _validate(document, scenarios)
    return AIPWV2Protocol(
        source_path=source,
        source_sha256=sha256(raw).hexdigest(),
        document=document,
        base_protocol=base,
        extension_protocol=extension,
        scenarios=scenarios,
    )


def _resolve_scenario(
    item: dict[str, Any],
    base: AIPWProductionProtocol,
    extension: AIPWExtensionProtocol,
) -> AIPWV2Scenario:
    if not isinstance(item, dict):
        raise ValueError("each AIPW v2 scenario must be an object")
    scenario_id = str(item["scenario_id"])
    model = ModelKind(item["model"])
    correctness = AIPWCorrectness(item["correctness"])
    parent = str(item["parent"])
    if parent == "core":
        design = next(
            candidate for candidate in base.core_designs()
            if candidate.correctness is correctness
        )
    elif parent.startswith("extension:"):
        design = extension.scenario(parent.split(":", 1)[1]).design
    else:
        raise ValueError(f"{scenario_id}: unknown parent {parent!r}")
    overrides = item.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"{scenario_id}: overrides must be an object")
    design = replace(
        design,
        design_version=f"aipw_v2_{scenario_id}",
        model=model,
        **overrides,
    )
    design.validate()
    return AIPWV2Scenario(
        scenario_id=scenario_id,
        family=str(item["family"]),
        paper_location=str(item["paper_location"]),
        model=model,
        correctness=correctness,
        methods=tuple(str(value) for value in item["methods"]),
        variance_variants=tuple(str(value) for value in item["variance_variants"]),
        preflight=str(item["preflight"]),
        design=design,
    )


def _validate(document: dict[str, Any], scenarios: tuple[AIPWV2Scenario, ...]) -> None:
    required = {
        "M1-BC", "M1-P", "M1-Q",
        "NI-BC-VAR", "NI-P-VAR", "NI-Q-VAR",
        "CF-BC", "CF-Q",
    }
    identifiers = {item.scenario_id for item in scenarios}
    if identifiers != required or len(scenarios) != len(required):
        raise ValueError("AIPW v2 scenario matrix has drifted")
    if any(item.scenario_id == "POS-Q" for item in scenarios):
        raise ValueError("POS-Q is deliberately outside AIPW v2")
    for item in scenarios:
        expected_method = "AIPW-I" if item.model is ModelKind.COMMON_BASELINE else "AIPW-II"
        if item.methods != (expected_method,):
            raise ValueError(f"{item.scenario_id}: unexpected method set")
        if "projected_full_stack" not in item.variance_variants:
            raise ValueError(f"{item.scenario_id}: projected variance must be reported")
        if item.family == "variance_construction":
            if item.variance_variants != (
                "projected_full_stack", "unprofiled_theta_score"
            ):
                raise ValueError(f"{item.scenario_id}: variance variants drifted")
        elif item.variance_variants != ("projected_full_stack",):
            raise ValueError(f"{item.scenario_id}: unexpected variance comparator")
        if item.preflight not in {"required", "reuse_extension_preflight"}:
            raise ValueError(f"{item.scenario_id}: invalid preflight disposition")

    baseline_gate = _mapping(document, "baseline_success_gate")
    if float(baseline_gate["grid_absolute_tolerance"]) <= 0:
        raise ValueError("AIPW v2 baseline grid tolerance must be positive")
    if float(baseline_gate["monotonicity_tolerance"]) < 0:
        raise ValueError("AIPW v2 baseline monotonicity tolerance must be nonnegative")
    denominator_floor = float(baseline_gate["minimum_denominator_per_subject"])
    if not 0 < denominator_floor < 1:
        raise ValueError("AIPW v2 baseline denominator floor must lie in (0,1)")

    for stage in ("smoke_R2", "calibration_R200", "production_R1000"):
        spec = _mapping(document, stage)
        if spec.get("simulation_authorized") is not False:
            raise PermissionError(f"{stage} must remain unauthorized")


def _verify_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} hash mismatch")


def _mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document[key]
    if not isinstance(value, dict):
        raise ValueError(f"AIPW v2 field {key!r} must be an object")
    return value
