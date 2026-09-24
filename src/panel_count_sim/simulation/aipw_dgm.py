"""Theory-conforming fixed-anchor DGM for AIPW preflight and simulation.

The benchmark generator permits dropout and can miss the first visit.  Those
features are intentionally absent here: AIPW v1 requires a common observed anchor,
full later eligibility, and intermittent attendance with return.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray
from scipy.special import expit

from ..config import AIPWCorrectness, AIPWScenarioConfig, ModelKind
from ..dgm import PanelCountSample


FloatArray = NDArray[np.float64]


AIPWBranch = AIPWCorrectness


@dataclass(frozen=True, slots=True)
class AIPWDesign:
    """Frozen low-dimensional design for a branch-specific population check."""

    design_version: str = "aipw_preflight_v4"
    model: ModelKind = ModelKind.COMMON_BASELINE
    correctness: AIPWCorrectness = AIPWCorrectness.PROPENSITY_CORRECT
    n_clusters: int = 400
    cluster_size: int = 5
    grid: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)
    beta: float = 0.35
    gamma: float = log(1.4)
    baseline_rate: float = 0.8
    baseline_shape: str = "linear"
    baseline_quadratic_coefficient: float = 0.0
    cluster_heterogeneity: float = 0.35
    center_frailty_variance: float = 0.0
    propensity_intercept: float = 1.15
    propensity_anchor_log_odds: float = -0.8
    propensity_time_log_odds: float = -0.25
    omitted_additive_log_odds: float = 1.8
    omitted_multiplicative_log_odds: float = -1.2
    omitted_anchor_excess_log_odds: float = -2.0
    omitted_high_anchor_log_odds: float = 0.0
    anchor_excess_cap: float = 3.0
    misspecified_propensity_floor: float = 0.15
    misspecified_propensity_span: float = 0.75
    subject_frailty_variance: float = 0.0
    outcome_history_strength: float = 0.8
    outcome_misspecification_feature: str = "high_anchor_indicator"
    outcome_anchor_threshold: int = 2
    anchor_count_cap: int = 3
    omitted_capped_anchor_log_odds: float = 0.0
    omitted_signed_capped_anchor_log_odds: float = 0.0
    center_covariate_logit_slope: float = 0.0
    n_center_strata: int = 1
    center_score_mode: str = "cyclic_strata"
    history_dependent_attendance: bool = False
    previous_attendance_log_odds: float = 0.8
    last_observed_count_log_odds: float = -0.25
    last_observed_count_cap: float = 6.0

    @property
    def branch(self) -> AIPWCorrectness:
        """Backward-compatible name retained for version-1 evidence readers."""

        return self.correctness

    def validate(self) -> None:
        if not self.design_version.strip():
            raise ValueError("design_version must be nonempty")
        if self.n_clusters <= 0 or self.cluster_size < 2:
            raise ValueError("AIPW preflight needs positive centers and pairs")
        if len(self.grid) < 3 or self.grid[0] <= 0:
            raise ValueError("AIPW design needs an anchor and two later visits")
        if any(right <= left for left, right in zip(self.grid, self.grid[1:])):
            raise ValueError("AIPW grid must be strictly increasing")
        finite = (
            self.beta,
            self.gamma,
            self.baseline_rate,
            self.baseline_quadratic_coefficient,
            self.cluster_heterogeneity,
            self.center_frailty_variance,
            self.propensity_intercept,
            self.propensity_anchor_log_odds,
            self.propensity_time_log_odds,
            self.omitted_additive_log_odds,
            self.omitted_multiplicative_log_odds,
            self.omitted_anchor_excess_log_odds,
            self.omitted_high_anchor_log_odds,
            self.anchor_excess_cap,
            self.misspecified_propensity_floor,
            self.misspecified_propensity_span,
            self.subject_frailty_variance,
            self.outcome_history_strength,
            self.omitted_capped_anchor_log_odds,
            self.omitted_signed_capped_anchor_log_odds,
            self.center_covariate_logit_slope,
            self.previous_attendance_log_odds,
            self.last_observed_count_log_odds,
            self.last_observed_count_cap,
        )
        if not all(isfinite(value) for value in finite):
            raise ValueError("AIPW design parameters must be finite")
        if self.baseline_rate <= 0:
            raise ValueError("baseline_rate must be positive")
        if self.baseline_shape not in {"linear", "linear_quadratic"}:
            raise ValueError("unsupported AIPW cumulative-baseline shape")
        if self.baseline_quadratic_coefficient < 0:
            raise ValueError("baseline_quadratic_coefficient cannot be negative")
        if self.baseline_shape == "linear" and self.baseline_quadratic_coefficient != 0:
            raise ValueError("linear baseline cannot have a quadratic coefficient")
        if (
            self.baseline_shape == "linear_quadratic"
            and self.baseline_quadratic_coefficient <= 0
        ):
            raise ValueError("linear_quadratic baseline needs a positive quadratic term")
        if not 0 <= self.cluster_heterogeneity < 1:
            raise ValueError("cluster_heterogeneity must lie in [0, 1)")
        if self.center_frailty_variance < 0:
            raise ValueError("center_frailty_variance cannot be negative")
        if (
            self.model is ModelKind.COMMON_BASELINE
            and self.center_frailty_variance != 0
        ):
            raise ValueError("random center frailty is a Model-II sensitivity")
        if self.subject_frailty_variance != 0:
            raise ValueError("AIPW v3 does not use latent subject frailty")
        if not 0 < self.outcome_history_strength < 1:
            raise ValueError("outcome_history_strength must lie in (0, 1)")
        if self.outcome_misspecification_feature not in {
            "high_anchor_indicator",
            "residualized_capped_anchor_count",
            "additive_signed_residualized_capped_anchor_count",
        }:
            raise ValueError("unsupported outcome_misspecification_feature")
        if self.outcome_anchor_threshold != 2:
            raise ValueError("the legacy high-anchor law requires threshold 2")
        if self.anchor_count_cap < 1:
            raise ValueError("anchor_count_cap must be a positive integer")
        if self.anchor_excess_cap <= 0 or self.last_observed_count_cap <= 0:
            raise ValueError("attendance history caps must be positive")
        if self.n_center_strata <= 0:
            raise ValueError("n_center_strata must be positive")
        if self.center_score_mode not in {"cyclic_strata", "linear_centers"}:
            raise ValueError("unsupported center_score_mode")
        if not 0 < self.misspecified_propensity_floor < 0.5:
            raise ValueError("misspecified propensity floor must lie in (0, .5)")
        if not 0 < self.misspecified_propensity_span < 1:
            raise ValueError("misspecified propensity span must lie in (0, 1)")
        if self.misspecified_propensity_floor + self.misspecified_propensity_span >= 1:
            raise ValueError("misspecified propensity upper bound must be below one")

    def scenario_config(self) -> AIPWScenarioConfig:
        """Return authoritative metadata for the AIPW data container."""

        config = AIPWScenarioConfig(
            scenario_id=(
                f"{self.design_version}_{self.model.value}_{self.correctness.value}"
            ),
            model=self.model,
            correctness=self.correctness,
            n_clusters=self.n_clusters,
            cluster_size=self.cluster_size,
            fixed_grid_times=self.grid,
            beta=self.beta,
            gamma=self.gamma,
            baseline_rate=self.baseline_rate,
            baseline_shape=self.baseline_shape,
            baseline_quadratic_coefficient=self.baseline_quadratic_coefficient,
            cluster_heterogeneity=self.cluster_heterogeneity,
            center_frailty_variance=self.center_frailty_variance,
            subject_frailty_variance=0.0,
            outcome_mechanism=(
                "independent Poisson increments"
                if self.correctness.outcome_correct
                else (
                    "post-anchor means modulated by "
                    + (
                        "a centered indicator of anchor count at least two"
                        if self.outcome_misspecification_feature
                        == "high_anchor_indicator"
                        else (
                            "the centered capped anchor count"
                            if self.outcome_misspecification_feature
                            == "residualized_capped_anchor_count"
                            else (
                                "the centered capped anchor count multiplied "
                                "by the signed additive covariate"
                            )
                        )
                    )
                )
            ),
            attendance_mechanism=(
                "conditionally independent Bernoulli; "
                + (
                    "working visit-by-anchor propensity correct"
                    if self.correctness.propensity_correct
                    else (
                        "true propensity also uses omitted previsit W, X, "
                        "anchor-count summaries, and an explicit probability floor"
                    )
                )
                + (
                    "; true law also uses previous attendance and last observed count"
                    if self.history_dependent_attendance
                    else ""
                )
            ),
            center_covariate_mechanism=(
                "iid Bernoulli(0.5)"
                if self.center_covariate_logit_slope == 0.0
                else (
                    "conditionally independent Bernoulli with logit probability "
                    "equal to slope times a center score"
                )
            ),
        )
        config.validate()
        return config


@dataclass(frozen=True, slots=True)
class AIPWGeneratedData:
    """Observed sample plus preflight-only truth diagnostics."""

    observed: PanelCountSample
    full_data: PanelCountSample
    individual_attendance_probability: FloatArray
    subject_frailty: FloatArray
    cluster_baseline_multiplier: FloatArray
    conditional_increment_mean: FloatArray
    capped_anchor_scaled: FloatArray
    centered_capped_anchor: FloatArray
    center_score: FloatArray
    center_stratum: NDArray[np.int64]
    covariate_probability: FloatArray


def generate_aipw_dataset(
    design: AIPWDesign,
    rng: Generator,
) -> AIPWGeneratedData:
    """Generate one fixed-anchor dataset under a frozen union-model branch."""

    design.validate()
    config = design.scenario_config()
    grid = np.asarray(design.grid, dtype=np.float64)
    n_subjects = config.n_subjects
    cluster_id = np.repeat(
        np.arange(design.n_clusters, dtype=np.int64), design.cluster_size
    )
    subject_id = np.tile(
        np.arange(design.cluster_size, dtype=np.int64), design.n_clusters
    )
    if design.center_score_mode == "linear_centers":
        center_score = np.linspace(-1.0, 1.0, design.n_clusters)
        center_stratum = np.minimum(
            np.floor(
                np.arange(design.n_clusters) * design.n_center_strata
                / design.n_clusters
            ).astype(np.int64),
            design.n_center_strata - 1,
        )
    elif design.n_center_strata == 1:
        center_score = np.zeros(design.n_clusters, dtype=np.float64)
        center_stratum = np.zeros(design.n_clusters, dtype=np.int64)
    else:
        stratum_values = np.linspace(-1.0, 1.0, design.n_center_strata)
        center_stratum = (
            np.arange(design.n_clusters, dtype=np.int64) % design.n_center_strata
        )
        center_score = stratum_values[center_stratum]
    covariate_probability = expit(
        design.center_covariate_logit_slope * center_score
    )
    additive = rng.binomial(
        1, covariate_probability[cluster_id], n_subjects
    ).astype(np.float64)
    multiplicative = rng.binomial(
        1, covariate_probability[cluster_id], n_subjects
    ).astype(np.float64)
    h = np.exp(design.gamma * multiplicative)
    if design.model is ModelKind.COMMON_BASELINE:
        cluster_multiplier = np.ones(design.n_clusters, dtype=np.float64)
    else:
        cluster_multiplier = 1.0 + design.cluster_heterogeneity * np.linspace(
            -1.0, 1.0, design.n_clusters
        )
        if design.center_frailty_variance > 0:
            cluster_multiplier *= rng.gamma(
                shape=1.0 / design.center_frailty_variance,
                scale=design.center_frailty_variance,
                size=design.n_clusters,
            )

    latent = np.zeros((n_subjects, grid.size), dtype=np.int64)
    anchor_baseline = _cumulative_baseline(design, grid[0])
    anchor_mean = (
        design.beta * additive * grid[0]
        + h
        * cluster_multiplier[cluster_id]
        * anchor_baseline
    )
    latent[:, 0] = rng.poisson(anchor_mean)
    high_anchor_probability = 1.0 - np.exp(-anchor_mean) * (1.0 + anchor_mean)
    centered_high_anchor = (
        (latent[:, 0] >= design.outcome_anchor_threshold).astype(np.float64)
        - high_anchor_probability
    )
    capped_anchor_scaled = (
        np.minimum(latent[:, 0], design.anchor_count_cap)
        / design.anchor_count_cap
    )
    expected_capped_anchor_scaled = (
        _poisson_capped_mean(anchor_mean, design.anchor_count_cap)
        / design.anchor_count_cap
    )
    centered_capped_anchor = (
        capped_anchor_scaled - expected_capped_anchor_scaled
    )
    if design.outcome_misspecification_feature == "high_anchor_indicator":
        outcome_history_feature = centered_high_anchor
    elif design.outcome_misspecification_feature == (
        "residualized_capped_anchor_count"
    ):
        outcome_history_feature = centered_capped_anchor
    else:
        outcome_history_feature = (
            (2.0 * additive - 1.0) * centered_capped_anchor
        )
    conditional_increment_means = np.zeros(
        (n_subjects, grid.size - 1), dtype=np.float64
    )
    cumulative_conditional_increment = np.zeros(n_subjects, dtype=np.float64)
    previous_time = grid[0]
    for visit, time in enumerate(grid[1:], start=1):
        time_increment = time - previous_time
        baseline_increment = _cumulative_baseline(
            design, time
        ) - _cumulative_baseline(design, previous_time)
        marginal_increment = (
            design.beta * additive * time_increment
            + h
            * cluster_multiplier[cluster_id]
            * baseline_increment
        )
        conditional_increment = marginal_increment
        if not design.correctness.outcome_correct:
            conditional_increment = marginal_increment * (
                1.0 + design.outcome_history_strength * outcome_history_feature
            )
        cumulative_conditional_increment += conditional_increment
        conditional_increment_means[:, visit - 1] = (
            cumulative_conditional_increment
        )
        latent[:, visit] = latent[:, visit - 1] + rng.poisson(
            conditional_increment
        )
        previous_time = time
    frailty = np.ones(n_subjects, dtype=np.float64)

    attendance = np.ones((n_subjects, grid.size), dtype=np.bool_)
    probabilities = np.ones((n_subjects, grid.size - 1), dtype=np.float64)
    anchor_positive = (latent[:, 0] > 0).astype(np.float64)
    anchor_excess = np.clip(
        latent[:, 0] - 1, 0, design.anchor_excess_cap
    ).astype(np.float64)
    previous_attendance = np.ones(n_subjects, dtype=np.float64)
    last_observed_count = latent[:, 0].astype(np.float64)
    for later_visit in range(grid.size - 1):
        centered_visit = later_visit - 0.5 * (grid.size - 2)
        linear_predictor = (
            design.propensity_intercept
            + design.propensity_anchor_log_odds * anchor_positive
            + design.propensity_time_log_odds * centered_visit
        )
        if not design.correctness.propensity_correct:
            # Deliberately omitted from the frozen working propensity basis.
            linear_predictor = (
                linear_predictor
                + design.omitted_additive_log_odds * additive
                + design.omitted_multiplicative_log_odds * multiplicative
                + design.omitted_anchor_excess_log_odds * anchor_excess
                + design.omitted_high_anchor_log_odds
                * (latent[:, 0] >= design.outcome_anchor_threshold)
                + design.omitted_capped_anchor_log_odds * capped_anchor_scaled
                + design.omitted_signed_capped_anchor_log_odds
                * (2.0 * additive - 1.0)
                * capped_anchor_scaled
            )
            if design.history_dependent_attendance:
                linear_predictor = (
                    linear_predictor
                    + design.previous_attendance_log_odds * previous_attendance
                    + design.last_observed_count_log_odds
                    * np.minimum(
                        last_observed_count, design.last_observed_count_cap
                    )
                )
            probabilities[:, later_visit] = (
                design.misspecified_propensity_floor
                + design.misspecified_propensity_span * expit(linear_predictor)
            )
        else:
            probabilities[:, later_visit] = expit(linear_predictor)
        attendance[:, later_visit + 1] = rng.binomial(
            1, probabilities[:, later_visit]
        ).astype(np.bool_)
        current_attendance = attendance[:, later_visit + 1]
        last_observed_count = np.where(
            current_attendance,
            latent[:, later_visit + 1],
            last_observed_count,
        )
        previous_attendance = current_attendance.astype(np.float64)

    observation_subject: list[int] = []
    visit_order: list[int] = []
    visit_time: list[float] = []
    panel_count: list[int] = []
    offsets = np.zeros(n_subjects + 1, dtype=np.int64)
    for subject in range(n_subjects):
        positions = np.flatnonzero(attendance[subject])
        observation_subject.extend([subject] * positions.size)
        visit_order.extend(range(1, positions.size + 1))
        visit_time.extend(grid[positions].tolist())
        panel_count.extend(latent[subject, positions].tolist())
        offsets[subject + 1] = len(visit_time)

    observed = PanelCountSample(
        config=config,
        cluster_id=cluster_id,
        subject_id=subject_id,
        additive_covariate=additive,
        multiplicative_covariate=multiplicative,
        censoring_time=np.full(n_subjects, config.tau),
        visit_offsets=offsets,
        observation_subject=np.asarray(observation_subject, dtype=np.int64),
        visit_order=np.asarray(visit_order, dtype=np.int64),
        visit_time=np.asarray(visit_time, dtype=np.float64),
        panel_count=np.asarray(panel_count, dtype=np.int64),
    )
    observed.validate()
    full_data = PanelCountSample(
        config=config,
        cluster_id=cluster_id,
        subject_id=subject_id,
        additive_covariate=additive,
        multiplicative_covariate=multiplicative,
        censoring_time=np.full(n_subjects, config.tau),
        visit_offsets=np.arange(
            0, (n_subjects + 1) * grid.size, grid.size, dtype=np.int64
        ),
        observation_subject=np.repeat(
            np.arange(n_subjects, dtype=np.int64), grid.size
        ),
        visit_order=np.tile(
            np.arange(1, grid.size + 1, dtype=np.int64), n_subjects
        ),
        visit_time=np.tile(grid, n_subjects),
        panel_count=latent.ravel().astype(np.int64),
    )
    full_data.validate()
    return AIPWGeneratedData(
        observed=observed,
        full_data=full_data,
        individual_attendance_probability=probabilities,
        subject_frailty=np.asarray(frailty, dtype=np.float64),
        cluster_baseline_multiplier=cluster_multiplier,
        conditional_increment_mean=conditional_increment_means,
        capped_anchor_scaled=np.asarray(capped_anchor_scaled, dtype=np.float64),
        centered_capped_anchor=np.asarray(
            centered_capped_anchor, dtype=np.float64
        ),
        center_score=np.asarray(center_score, dtype=np.float64),
        center_stratum=np.asarray(center_stratum, dtype=np.int64),
        covariate_probability=np.asarray(covariate_probability, dtype=np.float64),
    )


def _cumulative_baseline(design: AIPWDesign, time: float) -> float:
    """Evaluate the frozen cumulative baseline mean at ``time``."""

    value = design.baseline_rate * time
    if design.baseline_shape == "linear_quadratic":
        value += design.baseline_quadratic_coefficient * time * time
    return float(value)


def _poisson_capped_mean(rate: FloatArray, cap: int) -> FloatArray:
    """Return E[min(Poisson(rate), cap)] without simulation."""

    probability = np.exp(-np.asarray(rate, dtype=np.float64))
    cumulative = probability.copy()
    expectation = np.zeros_like(probability)
    current = probability
    for count in range(1, cap):
        current = current * rate / count
        cumulative += current
        expectation += count * current
    return expectation + cap * np.maximum(1.0 - cumulative, 0.0)


def core_model_ii_designs(*, n_clusters: int) -> tuple[AIPWDesign, ...]:
    """Return the four paper-facing Model II correctness cells."""

    return tuple(
        AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=correctness,
            n_clusters=n_clusters,
        )
        for correctness in AIPWCorrectness
    )


def structural_aipw_designs(*, n_clusters: int) -> tuple[AIPWDesign, ...]:
    """Return supplemental Model I P/Q plus the Model II core matrix."""

    model_i = tuple(
        AIPWDesign(
            model=ModelKind.COMMON_BASELINE,
            correctness=correctness,
            n_clusters=n_clusters,
        )
        for correctness in (
            AIPWCorrectness.PROPENSITY_CORRECT,
            AIPWCorrectness.OUTCOME_CORRECT,
        )
    )
    return model_i + core_model_ii_designs(n_clusters=n_clusters)


def history_dependent_sensitivity_design(*, n_clusters: int) -> AIPWDesign:
    """Return the prespecified Model II/Q intermittent-history sensitivity."""

    return AIPWDesign(
        design_version="aipw_history_sensitivity_v1",
        model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
        correctness=AIPWCorrectness.OUTCOME_CORRECT,
        n_clusters=n_clusters,
        history_dependent_attendance=True,
    )


def legacy_v1_smoke_designs(*, n_clusters: int) -> tuple[AIPWDesign, ...]:
    """Reconstruct the already completed four-cell version-1 smoke only."""

    return tuple(
        AIPWDesign(model=model, correctness=correctness, n_clusters=n_clusters)
        for model in (
            ModelKind.COMMON_BASELINE,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
        )
        for correctness in (
            AIPWCorrectness.PROPENSITY_CORRECT,
            AIPWCorrectness.OUTCOME_CORRECT,
        )
    )


def frozen_aipw_designs(*, n_clusters: int) -> tuple[AIPWDesign, ...]:
    """Compatibility alias for the expanded structural design suite."""

    return structural_aipw_designs(n_clusters=n_clusters)
