"""Validated, self-contained protocol for the paper-facing AIPW experiment.

The protocol JSON is the sole source of numerical design values.  This module
intentionally has no fallback from a missing protocol field to an ``AIPWDesign`` or
``AIPWOptions`` default: changing a Python default must not silently change a frozen
experiment.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isclose
from pathlib import Path
from typing import Any

from ..config import AIPWCorrectness, ModelKind
from ..estimators.aipw import AIPWOptions
from ..estimators.aipw_comparators import ModelIIComparisonMethod
from .aipw_dgm import AIPWDesign


SCHEMA_VERSION = "aipw-production-protocol-5"
PRIOR_SCHEMA_VERSION = "aipw-production-protocol-4"
EARLIER_SCHEMA_VERSION = "aipw-production-protocol-3"
LEGACY_SCHEMA_VERSION = "aipw-production-protocol-2"


@dataclass(frozen=True, slots=True)
class AIPWProductionProtocol:
    """Resolved AIPW design plus immutable provenance metadata."""

    source_path: Path
    source_sha256: str
    document: dict[str, Any]
    protocol_version: str
    n_clusters: int
    cluster_size: int
    grid: tuple[float, ...]
    estimator_options: AIPWOptions

    @property
    def preflight_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "execution")["matched_preflight"])

    @property
    def smoke_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "execution")["production_path_smoke"])

    @property
    def calibration_spec(self) -> dict[str, Any]:
        return dict(_mapping(self.document, "execution")["calibration_R200"])

    @property
    def methods(self) -> tuple[ModelIIComparisonMethod, ...]:
        values = _mapping(self.document, "analysis")["methods"]
        return tuple(ModelIIComparisonMethod(value) for value in values)

    def core_designs(self, *, n_clusters: int | None = None) -> tuple[AIPWDesign, ...]:
        """Build the four Model-II cells from the fully resolved protocol."""

        count = self.n_clusters if n_clusters is None else n_clusters
        return tuple(
            self._design(
                model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
                correctness=AIPWCorrectness(cell["correctness"]),
                n_clusters=count,
            )
            for cell in _mapping(self.document, "analysis")["core_cells"]
        )

    def history_sensitivity_design(
        self, *, n_clusters: int | None = None
    ) -> AIPWDesign:
        """Build the prespecified history-dependent Model-II/Q sensitivity."""

        sensitivity = _mapping(self.document, "analysis")[
            "history_dependent_sensitivity"
        ]
        if sensitivity["correctness"] != AIPWCorrectness.OUTCOME_CORRECT.value:
            raise ValueError("history sensitivity must be the Model-II/Q branch")
        return self._design(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness(sensitivity["correctness"]),
            n_clusters=self.n_clusters if n_clusters is None else n_clusters,
            design_version=f"{self.protocol_version}_history_Q",
            history_dependent_attendance=True,
        )

    def projected_centering_design(
        self, *, n_clusters: int | None = None
    ) -> AIPWDesign:
        """Build the non-iid Model-I projected-centering diagnostic design."""

        diagnostic = _mapping(self.document, "analysis")[
            "projected_centering_diagnostic"
        ]
        return self._design(
            model=ModelKind.COMMON_BASELINE,
            correctness=AIPWCorrectness(diagnostic["correctness"]),
            n_clusters=self.n_clusters if n_clusters is None else n_clusters,
            design_version=f"{self.protocol_version}_projected_centering",
            center_covariate_logit_slope=float(
                diagnostic["center_covariate_logit_slope"]
            ),
            n_center_strata=int(diagnostic["n_center_strata"]),
        )

    def _design(
        self,
        *,
        model: ModelKind,
        correctness: AIPWCorrectness,
        n_clusters: int,
        design_version: str | None = None,
        history_dependent_attendance: bool = False,
        center_covariate_logit_slope: float | None = None,
        n_center_strata: int | None = None,
    ) -> AIPWDesign:
        dgm = _mapping(self.document, "dgm")
        attendance = _mapping(self.document, "attendance")
        center = _mapping(self.document, "center_design")
        legacy = self.document["schema_version"] == LEGACY_SCHEMA_VERSION
        supports_signed_anchor = self.document["schema_version"] in {
            PRIOR_SCHEMA_VERSION,
            SCHEMA_VERSION,
        }
        design = AIPWDesign(
            design_version=design_version or self.protocol_version,
            model=model,
            correctness=correctness,
            n_clusters=n_clusters,
            cluster_size=self.cluster_size,
            grid=self.grid,
            beta=float(dgm["beta"]),
            gamma=float(dgm["gamma"]),
            baseline_rate=float(dgm["baseline_rate"]),
            cluster_heterogeneity=float(dgm["model_ii_cluster_heterogeneity"]),
            propensity_intercept=float(attendance["intercept"]),
            propensity_anchor_log_odds=float(attendance["anchor_positive_log_odds"]),
            propensity_time_log_odds=float(attendance["visit_index_log_odds"]),
            omitted_additive_log_odds=float(attendance["omitted_W_log_odds"]),
            omitted_multiplicative_log_odds=float(attendance["omitted_X_log_odds"]),
            omitted_anchor_excess_log_odds=float(
                attendance["omitted_anchor_excess_log_odds"]
            ),
            omitted_high_anchor_log_odds=float(
                attendance["omitted_high_anchor_log_odds"]
            ),
            omitted_capped_anchor_log_odds=float(
                0.0
                if legacy
                else attendance["omitted_capped_anchor_log_odds"]
            ),
            omitted_signed_capped_anchor_log_odds=float(
                attendance["omitted_signed_capped_anchor_log_odds"]
                if supports_signed_anchor
                else 0.0
            ),
            anchor_excess_cap=float(attendance["anchor_excess_cap"]),
            misspecified_propensity_floor=float(
                attendance["misspecified_probability_floor"]
            ),
            misspecified_propensity_span=float(
                attendance["misspecified_probability_span"]
            ),
            subject_frailty_variance=float(dgm["subject_frailty_variance"]),
            outcome_history_strength=float(dgm["wrong_outcome_history_strength"]),
            outcome_misspecification_feature=str(
                "high_anchor_indicator"
                if legacy
                else dgm["wrong_outcome_feature"]
            ),
            outcome_anchor_threshold=int(dgm["wrong_outcome_anchor_threshold"]),
            anchor_count_cap=int(3 if legacy else dgm["anchor_count_cap"]),
            center_covariate_logit_slope=(
                float(center["core_covariate_logit_slope"])
                if center_covariate_logit_slope is None
                else center_covariate_logit_slope
            ),
            n_center_strata=(
                int(center["core_center_strata"])
                if n_center_strata is None
                else n_center_strata
            ),
            history_dependent_attendance=history_dependent_attendance,
            previous_attendance_log_odds=float(
                attendance["history_previous_attendance_log_odds"]
            ),
            last_observed_count_log_odds=float(
                attendance["history_last_observed_count_log_odds"]
            ),
            last_observed_count_cap=float(
                attendance["history_last_observed_count_cap"]
            ),
        )
        design.validate()
        return design


def load_aipw_production_protocol(path: Path | str) -> AIPWProductionProtocol:
    """Load and strictly validate the resolved paper-facing protocol JSON."""

    source = Path(path).resolve()
    raw = source.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise ValueError("AIPW protocol must be a JSON object")
    if document.get("schema_version") not in {
        LEGACY_SCHEMA_VERSION,
        EARLIER_SCHEMA_VERSION,
        PRIOR_SCHEMA_VERSION,
        SCHEMA_VERSION,
    }:
        raise ValueError(f"unsupported AIPW protocol schema: {document.get('schema_version')}")
    if document.get("status") != "design_frozen_execution_not_authorized":
        raise ValueError("protocol must remain execution-not-authorized at this stage")

    sample = _mapping(document, "sample_design")
    grid_document = _mapping(document, "common_grid")
    grid = tuple(float(value) for value in grid_document["times"])
    if len(grid) != 6:
        raise ValueError("paper-facing AIPW protocol requires six common visit times")
    spacings = [right - left for left, right in zip(grid, grid[1:])]
    if not isclose(
        min(spacings), float(grid_document["minimum_spacing"]), abs_tol=1e-6
    ):
        raise ValueError("recorded common-grid minimum spacing is inconsistent")
    if grid[-1] != float(grid_document["administrative_endpoint"]):
        raise ValueError("common-grid endpoint is inconsistent")
    if not grid_document["shared_across_cells_and_replications"]:
        raise ValueError("AIPW production grid must be shared and frozen")

    solver = _mapping(document, "solver")
    options = AIPWOptions(
        initial_beta=float(solver["initial_beta"]),
        initial_gamma=float(solver["initial_gamma"]),
        beta_bound=float(solver["beta_bound"]),
        gamma_bound=float(solver["gamma_bound"]),
        nuisance_bound=float(solver["nuisance_bound"]),
        propensity_coefficient_bound=float(solver["propensity_coefficient_bound"]),
        minimum_working_probability=float(solver["minimum_working_probability"]),
        maximum_covariate_absolute_value=float(
            solver["maximum_covariate_absolute_value"]
        ),
        max_function_evaluations=int(solver["max_function_evaluations"]),
        optimizer_x_tolerance=float(solver["optimizer_x_tolerance"]),
        optimizer_f_tolerance=float(solver["optimizer_f_tolerance"]),
        optimizer_g_tolerance=float(solver["optimizer_g_tolerance"]),
        optimizer_jacobian_scheme=str(solver["optimizer_jacobian_scheme"]),
        optimizer_parameter_scaling=str(solver["optimizer_parameter_scaling"]),
        full_jacobian_relative_step=float(
            solver["full_jacobian_relative_step"]
        ),
        score_tolerance=float(solver["score_tolerance"]),
        jacobian_condition_limit=float(solver["jacobian_condition_limit"]),
    )
    options.validate()
    expected_root_rule = (
        "single bounded least-squares solve with no multistart; AIPW starts from "
        "recorded theta and nuisance rules; IPW starts from converged AIPW theta "
        "and propensity block; OR analytically profiles its visit-specific linear "
        "outcome nuisance and uses the recorded fixed theta start; complete-pair "
        "and oracle start from converged AIPW theta"
    )
    if solver["root_selection_rule"] != expected_root_rule:
        raise ValueError("unrecognized root-selection rule")

    protocol = AIPWProductionProtocol(
        source_path=source,
        source_sha256=sha256(raw).hexdigest(),
        document=document,
        protocol_version=str(document["protocol_version"]),
        n_clusters=int(sample["n_clusters"]),
        cluster_size=int(sample["cluster_size"]),
        grid=grid,
        estimator_options=options,
    )
    _validate_protocol_semantics(protocol)
    return protocol


def _validate_protocol_semantics(protocol: AIPWProductionProtocol) -> None:
    sample = _mapping(protocol.document, "sample_design")
    if (
        sample["baseline_shape"] != "linear"
        or not sample["full_anchor_observed"]
        or not sample["full_later_eligibility"]
        or sample["dropout"] != "none"
    ):
        raise ValueError("protocol is outside the fixed-anchor theory scope")
    dgm = _mapping(protocol.document, "dgm")
    if dgm["outcome_increment_family"] != "Poisson":
        raise ValueError("unsupported AIPW outcome increment family")
    if float(dgm["subject_frailty_variance"]) != 0.0:
        raise ValueError("active AIPW protocol excludes latent subject frailty")
    attendance = _mapping(protocol.document, "attendance")
    if attendance["conditional_law"] != (
        "independent Bernoulli across subjects given previsit history"
    ):
        raise ValueError("unsupported joint attendance law")
    pair_model = attendance["joint_pair_probability_model"]
    if protocol.document["schema_version"] == LEGACY_SCHEMA_VERSION:
        if pair_model != "product of fitted individual probabilities":
            raise ValueError("unrecognized legacy pair-propensity description")
    elif pair_model != (
        "direct saturated joint logistic over visit and pair anchor-positive count"
    ):
        raise ValueError("pair propensity must use the direct saturated joint model")

    analysis = _mapping(protocol.document, "analysis")
    cells = analysis["core_cells"]
    correctness = [cell["correctness"] for cell in cells]
    if correctness != [member.value for member in AIPWCorrectness]:
        raise ValueError("core cells must freeze BC, P, Q, BW in enum order")
    expected_methods = [member.value for member in ModelIIComparisonMethod]
    if analysis["methods"] != expected_methods:
        raise ValueError("method order must freeze all five Model-II comparisons")
    interpretation = analysis["inferential_scope"]
    if set(interpretation) != set(expected_methods):
        raise ValueError("inferential-scope matrix must cover every method")
    for method in expected_methods:
        if set(interpretation[method]) != set(correctness):
            raise ValueError(f"inferential scope is incomplete for {method}")
    if protocol.document["schema_version"] == SCHEMA_VERSION:
        sensitivity = analysis["history_dependent_sensitivity"]
        if sensitivity.get("blocking") is not False:
            raise ValueError("history sensitivity must be explicitly nonblocking")
        if sensitivity.get("theory_status") != (
            "descriptive_misspecification_not_Q_branch"
        ):
            raise ValueError("history sensitivity theory status is not explicit")

    execution = _mapping(protocol.document, "execution")
    preflight = execution["matched_preflight"]
    smoke = execution["production_path_smoke"]
    calibration = execution["calibration_R200"]
    if preflight["status"] != "pending_not_run":
        raise ValueError("design-matched preflight must be pending before execution")
    if smoke["status"] != "pending_not_run" or smoke["replications"] != 2:
        raise ValueError("production-path smoke must remain a pending R=2 run")
    if calibration["authorized"] or calibration["replications"] != 200:
        raise ValueError("R=200 must be frozen but unauthorized")
    seeds = {
        int(preflight["master_seed"]),
        int(smoke["master_seed"]),
        int(calibration["master_seed"]),
    }
    if len(seeds) != 3:
        raise ValueError("preflight, smoke, and R=200 require independent master seeds")

    for design in protocol.core_designs():
        design.validate()
    protocol.history_sensitivity_design().validate()
    protocol.projected_centering_design().validate()


def _mapping(document: dict[str, Any], key: str) -> dict[str, Any]:
    value = document[key]
    if not isinstance(value, dict):
        raise ValueError(f"protocol field {key!r} must be an object")
    return value
