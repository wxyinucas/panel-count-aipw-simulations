"""Validated protocol for the paper-facing AIPW external-design extension."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..config import AIPWCorrectness, ModelKind
from ..estimators.aipw_comparators import ModelIIComparisonMethod
from .aipw_dgm import AIPWDesign
from .aipw_protocol import AIPWProductionProtocol, load_aipw_production_protocol


SCHEMA_VERSION = "aipw-extension-protocol-1"
_ALLOWED_OVERRIDES = {
    "n_clusters",
    "cluster_size",
    "cluster_heterogeneity",
    "propensity_intercept",
    "center_score_mode",
    "center_covariate_logit_slope",
    "n_center_strata",
    "baseline_shape",
    "baseline_rate",
    "baseline_quadratic_coefficient",
}


@dataclass(frozen=True, slots=True)
class AIPWExtensionScenario:
    """One frozen external-design cell and its reporting role."""

    scenario_id: str
    family: str
    paper_location: str
    correctness: AIPWCorrectness
    methods: tuple[ModelIIComparisonMethod, ...]
    preflight: str
    design: AIPWDesign

    def design_for_clusters(self, n_clusters: int) -> AIPWDesign:
        """Use a larger center count for population-level preflight only."""

        candidate = replace(self.design, n_clusters=n_clusters)
        candidate.validate()
        return candidate


@dataclass(frozen=True, slots=True)
class AIPWExtensionProtocol:
    """Resolved extension protocol with a hash-checked immutable v13 parent."""

    source_path: Path
    source_sha256: str
    document: dict[str, Any]
    base_protocol: AIPWProductionProtocol
    scenarios: tuple[AIPWExtensionScenario, ...]

    @property
    def preflight_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "preflight"))

    @property
    def smoke_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "smoke_R2"))

    @property
    def calibration_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "calibration_R200"))

    @property
    def production_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "production_R1000"))

    def scenario(self, scenario_id: str) -> AIPWExtensionScenario:
        try:
            return next(item for item in self.scenarios if item.scenario_id == scenario_id)
        except StopIteration as error:
            raise KeyError(f"unknown AIPW extension scenario: {scenario_id}") from error

    def preflight_scenarios(self) -> tuple[AIPWExtensionScenario, ...]:
        return tuple(item for item in self.scenarios if item.preflight == "required")


def load_aipw_extension_protocol(path: Path | str) -> AIPWExtensionProtocol:
    """Load, hash, and strictly validate an execution-disabled extension design."""

    source = Path(path).resolve()
    raw = source.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported AIPW extension protocol schema")
    if document.get("status") != "design_frozen_execution_not_authorized":
        raise ValueError("extension protocol must remain execution-not-authorized")

    experiment_root = source.parents[3]
    base_document = _mapping(document, "base_protocol")
    base_path = experiment_root / str(base_document["path"])
    if sha256(base_path.read_bytes()).hexdigest() != base_document["sha256"]:
        raise ValueError("AIPW extension parent protocol hash mismatch")
    base = load_aipw_production_protocol(base_path)

    raw_scenarios = document.get("scenarios")
    if not isinstance(raw_scenarios, list) or not raw_scenarios:
        raise ValueError("AIPW extension needs a nonempty scenario list")
    scenarios = tuple(_resolve_scenario(item, base) for item in raw_scenarios)
    _validate_extension(document, scenarios)
    return AIPWExtensionProtocol(
        source_path=source,
        source_sha256=sha256(raw).hexdigest(),
        document=document,
        base_protocol=base,
        scenarios=scenarios,
    )


def _resolve_scenario(
    document: dict[str, Any], base: AIPWProductionProtocol
) -> AIPWExtensionScenario:
    if not isinstance(document, dict):
        raise ValueError("each AIPW extension scenario must be an object")
    scenario_id = str(document["scenario_id"])
    correctness = AIPWCorrectness(document["correctness"])
    methods = tuple(ModelIIComparisonMethod(value) for value in document["methods"])
    if not methods or methods[0] is not ModelIIComparisonMethod.AIPW:
        raise ValueError(f"{scenario_id}: AIPW-II must be the first method")
    if len(set(methods)) != len(methods):
        raise ValueError(f"{scenario_id}: methods must be unique")
    overrides = document.get("overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"{scenario_id}: overrides must be an object")
    unknown = set(overrides) - _ALLOWED_OVERRIDES
    if unknown:
        raise ValueError(f"{scenario_id}: unsupported overrides {sorted(unknown)}")
    parent = next(
        item for item in base.core_designs() if item.correctness is correctness
    )
    design = replace(
        parent,
        design_version=f"{base.protocol_version}_extension_{scenario_id}",
        **overrides,
    )
    if design.model is not ModelKind.CLUSTER_SPECIFIC_BASELINE:
        raise ValueError(f"{scenario_id}: extension is restricted to Model II")
    design.validate()
    return AIPWExtensionScenario(
        scenario_id=scenario_id,
        family=str(document["family"]),
        paper_location=str(document["paper_location"]),
        correctness=correctness,
        methods=methods,
        preflight=str(document["preflight"]),
        design=design,
    )


def _validate_extension(
    document: dict[str, Any], scenarios: tuple[AIPWExtensionScenario, ...]
) -> None:
    identifiers = [item.scenario_id for item in scenarios]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("AIPW extension scenario IDs must be unique")
    required_ids = {
        "N100-BC", "N100-P", "N100-Q", "N100-BW", "POS-P",
        "NI-BC", "NI-P", "NI-Q", "M10-BC", "M10-Q",
        "HET-BC", "HET-Q", "NLB-BC", "NLB-Q",
    }
    if set(identifiers) != required_ids:
        raise ValueError("AIPW extension scenario matrix has drifted")
    for item in scenarios:
        if item.preflight not in {"required", "reuse_v11_population_design"}:
            raise ValueError(f"{item.scenario_id}: invalid preflight disposition")

    preflight = _mapping(document, "preflight")
    if preflight["status"] != "authorized_structural_diagnostic_not_run":
        raise ValueError("extension preflight status is not frozen")
    if int(preflight["clusters_per_batch"]) <= 0 or int(preflight["n_batches"]) < 2:
        raise ValueError("extension preflight needs independent center batches")
    gate = _mapping(preflight, "joint_positivity_gate")
    if not (
        0 < float(gate["minimum_true_pair_probability"])
        < float(gate["minimum_fifth_percentile"])
        < float(gate["maximum_fifth_percentile"])
        < 1
    ):
        raise ValueError("joint-positivity gates are incoherent")

    seeds = {
        int(preflight["master_seed"]),
        int(_mapping(document, "smoke_R2")["master_seed"]),
        int(_mapping(document, "calibration_R200")["master_seed"]),
        int(_mapping(document, "production_R1000")["candidate_master_seed"]),
    }
    if len(seeds) != 4:
        raise ValueError("extension stages require distinct master seeds")
    for stage in ("smoke_R2", "calibration_R200", "production_R1000"):
        specification = _mapping(document, stage)
        if specification["simulation_authorized"] is not False:
            raise PermissionError(f"{stage} must remain unauthorized")


def _mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document[key]
    if not isinstance(value, dict):
        raise ValueError(f"extension field {key!r} must be an object")
    return value
