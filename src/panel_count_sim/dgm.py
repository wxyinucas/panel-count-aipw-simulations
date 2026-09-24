"""Data-generating process for clustered panel-count experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from .config import (
    AIPWScenarioConfig,
    BaselineKind,
    CovariateDesign,
    ModelKind,
    ObservationScheme,
    ScenarioConfig,
)
from .rng import replication_rng


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
_MEAN_TOLERANCE: Final = 1e-10


@dataclass(frozen=True, slots=True)
class PanelCountSample:
    """Observed data available to an estimator.

    Subjects are stored once in the subject-level arrays.  Observation-level
    arrays are grouped by subject, and ``visit_offsets[s]:visit_offsets[s + 1]``
    gives the slice for subject ``s``.
    """

    config: ScenarioConfig | AIPWScenarioConfig
    cluster_id: IntArray
    subject_id: IntArray
    additive_covariate: FloatArray
    multiplicative_covariate: FloatArray
    censoring_time: FloatArray
    visit_offsets: IntArray
    observation_subject: IntArray
    visit_order: IntArray
    visit_time: FloatArray
    panel_count: IntArray

    @property
    def n_subjects(self) -> int:
        return self.cluster_id.size

    @property
    def n_observations(self) -> int:
        return self.visit_time.size

    def subject_slice(self, subject_index: int) -> slice:
        if not 0 <= subject_index < self.n_subjects:
            raise IndexError("subject_index is out of range")
        return slice(
            int(self.visit_offsets[subject_index]),
            int(self.visit_offsets[subject_index + 1]),
        )

    def validate(self) -> None:
        """Check structural invariants required by the estimating code."""

        n_subjects = self.config.n_subjects
        subject_arrays = (
            self.cluster_id,
            self.subject_id,
            self.additive_covariate,
            self.multiplicative_covariate,
            self.censoring_time,
        )
        if any(array.shape != (n_subjects,) for array in subject_arrays):
            raise ValueError("all subject-level arrays must have length n_subjects")
        if np.any(self.censoring_time <= 0) or np.any(
            self.censoring_time > self.config.tau
        ):
            raise ValueError("censoring times must lie in (0, tau]")
        if self.visit_offsets.shape != (n_subjects + 1,):
            raise ValueError("visit_offsets must have length n_subjects + 1")
        if self.visit_offsets[0] != 0 or self.visit_offsets[-1] != self.n_observations:
            raise ValueError("visit_offsets do not span the observation arrays")
        if np.any(np.diff(self.visit_offsets) < 0):
            raise ValueError("visit_offsets must be nondecreasing")

        observation_arrays = (
            self.observation_subject,
            self.visit_order,
            self.visit_time,
            self.panel_count,
        )
        if any(array.shape != (self.n_observations,) for array in observation_arrays):
            raise ValueError("all observation-level arrays must have equal length")
        if np.any(self.panel_count < 0):
            raise ValueError("panel counts cannot be negative")
        if np.any(self.visit_time <= 0) or np.any(self.visit_time > self.config.tau):
            raise ValueError("visit times must lie in (0, tau]")
        if np.any(np.diff(self.observation_subject) < 0):
            raise ValueError("observations must be grouped by subject")

        fixed_grid = fixed_observation_grid(self.config)
        for subject_index in range(n_subjects):
            subject_slice = self.subject_slice(subject_index)
            times = self.visit_time[subject_slice]
            counts = self.panel_count[subject_slice]
            orders = self.visit_order[subject_slice]
            observed_subjects = self.observation_subject[subject_slice]
            if np.any(observed_subjects != subject_index):
                raise ValueError("visit_offsets and observation_subject disagree")
            if not np.array_equal(orders, np.arange(1, times.size + 1)):
                raise ValueError("visit_order must restart at one for every subject")
            if np.any(np.diff(times) <= 0):
                raise ValueError("visit times must be strictly increasing within subject")
            if np.any(np.diff(counts) < 0):
                raise ValueError("panel counts must be nondecreasing within subject")
            if np.any(times > self.censoring_time[subject_index] + _MEAN_TOLERANCE):
                raise ValueError("an observation occurs after censoring")
            if self.config.observation_scheme is ObservationScheme.FIXED_GRID:
                if any(not np.any(np.isclose(time, fixed_grid)) for time in times):
                    raise ValueError("fixed-grid observations must belong to the common grid")


@dataclass(frozen=True, slots=True)
class LatentTruth:
    """Latent quantities retained for diagnostics but hidden from estimators."""

    dropout_time: FloatArray
    cluster_frailty: FloatArray
    subject_frailty: FloatArray
    cluster_baseline_multiplier: FloatArray
    marginal_mean_at_visits: FloatArray
    conditional_mean_at_visits: FloatArray


@dataclass(frozen=True, slots=True)
class SimulatedDataset:
    """Observed panel-count sample together with simulation-only truth."""

    observed: PanelCountSample
    truth: LatentTruth


def baseline_mean(times: FloatArray, config: ScenarioConfig) -> FloatArray:
    """Evaluate the common cumulative baseline mean at ``times``."""

    t = np.asarray(times, dtype=np.float64)
    if np.any(t < 0) or np.any(t > config.tau + _MEAN_TOLERANCE):
        raise ValueError("baseline evaluation times must lie in [0, tau]")

    evaluation_times = t
    if config.baseline_target_is_step:
        grid = fixed_observation_grid(config)
        positions = np.searchsorted(grid, t, side="right") - 1
        evaluation_times = np.zeros(t.shape, dtype=np.float64)
        on_or_after_first_grid_point = positions >= 0
        evaluation_times[on_or_after_first_grid_point] = grid[
            positions[on_or_after_first_grid_point]
        ]

    if config.baseline is BaselineKind.LINEAR:
        values = evaluation_times.copy()
    elif config.baseline is BaselineKind.QUADRATIC:
        values = np.square(evaluation_times)
    else:
        values = np.sqrt(evaluation_times)
    values = values + config.baseline_linear_floor * evaluation_times

    if config.normalize_baseline_endpoint:
        if config.baseline is BaselineKind.LINEAR:
            endpoint = config.tau
        elif config.baseline is BaselineKind.QUADRATIC:
            endpoint = config.tau**2
        else:
            endpoint = np.sqrt(config.tau)
        endpoint += config.baseline_linear_floor * config.tau
        values = values * (config.tau / endpoint)
    return config.baseline_scale * values


def cluster_baseline_multipliers(config: ScenarioConfig) -> FloatArray:
    """Return deterministic baseline multipliers indexed by zero-based cluster."""

    if config.model is ModelKind.COMMON_BASELINE:
        return np.ones(config.n_clusters, dtype=np.float64)
    if config.cluster_baseline_heterogeneity_delta is not None:
        return (
            1
            + config.cluster_baseline_heterogeneity_delta
            * center_scores(config)
        )
    k = np.arange(1, config.n_clusters + 1, dtype=np.float64)
    return 1 + (5 * k - config.n_clusters / 2) / config.n_clusters


def center_scores(config: ScenarioConfig) -> FloatArray:
    """Return the mean-zero fixed center scores used by the version-2 DGM."""

    if config.n_clusters == 1:
        return np.zeros(1, dtype=np.float64)
    return np.linspace(-1.0, 1.0, config.n_clusters, dtype=np.float64)


def cluster_covariate_probabilities(config: ScenarioConfig) -> FloatArray:
    """Return center-specific Bernoulli probabilities for confounded designs."""

    if config.covariates is not CovariateDesign.CLUSTER_SPECIFIC_BINARY:
        return np.full(config.n_clusters, 0.5, dtype=np.float64)
    if config.cluster_covariate_logit_slope is not None:
        linear_predictor = config.cluster_covariate_logit_slope * center_scores(config)
        return 1.0 / (1.0 + np.exp(-linear_predictor))
    k = np.arange(1, config.n_clusters + 1, dtype=np.float64)
    return (
        0.5
        / (1 + 1 / (2 * config.n_clusters))
        * (1 + (k - config.n_clusters / 2) / config.n_clusters)
    )


def marginal_cumulative_mean(
    times: FloatArray,
    additive_covariate: float,
    multiplicative_covariate: float,
    cluster_baseline_multiplier: float,
    config: ScenarioConfig,
) -> FloatArray:
    """Evaluate the subject-specific marginal cumulative event mean."""

    t = np.asarray(times, dtype=np.float64)
    return (
        config.beta * additive_covariate * t
        + np.exp(config.gamma * multiplicative_covariate)
        * cluster_baseline_multiplier
        * baseline_mean(t, config)
    )


def fixed_observation_grid(
    config: ScenarioConfig | AIPWScenarioConfig,
) -> FloatArray:
    """Return the common grid used by fixed-grid scenarios."""

    if config.fixed_grid_times is not None:
        return np.asarray(config.fixed_grid_times, dtype=np.float64)
    return np.linspace(
        config.tau / config.n_grid_points,
        config.tau,
        config.n_grid_points,
        dtype=np.float64,
    )


def simulate_replication(
    config: ScenarioConfig,
    *,
    master_seed: int,
    replication_id: int,
) -> SimulatedDataset:
    """Generate one reproducible Monte Carlo dataset."""

    rng = replication_rng(master_seed, config.scenario_id, replication_id)
    return generate_dataset(config, rng)


def generate_dataset(config: ScenarioConfig, rng: Generator) -> SimulatedDataset:
    """Generate clustered panel-count data under ``config`` using ``rng``."""

    config.validate()
    cluster_id = np.repeat(
        np.arange(config.n_clusters, dtype=np.int64), config.cluster_size
    )
    subject_id = np.tile(
        np.arange(config.cluster_size, dtype=np.int64), config.n_clusters
    )
    additive, multiplicative = _generate_covariates(config, cluster_id, rng)

    cluster_frailty = _mean_one_gamma(
        config.cluster_frailty_variance, config.n_clusters, rng
    )
    subject_frailty = _mean_one_gamma(
        config.subject_frailty_variance, config.n_subjects, rng
    )
    cluster_multiplier = cluster_baseline_multipliers(config)
    dropout_time = rng.uniform(
        config.dropout_lower_fraction * config.tau,
        config.dropout_upper_fraction * config.tau,
        size=config.n_subjects,
    ).astype(np.float64)
    censoring_time = np.minimum(dropout_time, config.tau)

    observation_subject: list[int] = []
    visit_order: list[int] = []
    visit_time: list[float] = []
    panel_count: list[int] = []
    marginal_mean_at_visits: list[float] = []
    conditional_mean_at_visits: list[float] = []
    visit_offsets = np.zeros(config.n_subjects + 1, dtype=np.int64)
    common_grid = fixed_observation_grid(config)

    for subject_index in range(config.n_subjects):
        times = _generate_visit_times(
            config, censoring_time[subject_index], common_grid, rng
        )
        cluster_index = int(cluster_id[subject_index])
        marginal_means = marginal_cumulative_mean(
            times,
            additive[subject_index],
            multiplicative[subject_index],
            cluster_multiplier[cluster_index],
            config,
        )
        conditional_multiplier = (
            cluster_frailty[cluster_index] * subject_frailty[subject_index]
        )
        conditional_means = conditional_multiplier * marginal_means
        increments = np.diff(np.concatenate(([0.0], conditional_means)))
        if np.any(increments < -_MEAN_TOLERANCE):
            raise ValueError(
                f"negative event-mean increment in scenario {config.scenario_id!r}"
            )
        increments[np.abs(increments) <= _MEAN_TOLERANCE] = 0.0
        counts = np.cumsum(rng.poisson(increments)).astype(np.int64)

        n_visits = times.size
        observation_subject.extend([subject_index] * n_visits)
        visit_order.extend(range(1, n_visits + 1))
        visit_time.extend(times.tolist())
        panel_count.extend(counts.tolist())
        marginal_mean_at_visits.extend(marginal_means.tolist())
        conditional_mean_at_visits.extend(conditional_means.tolist())
        visit_offsets[subject_index + 1] = len(visit_time)

    sample = PanelCountSample(
        config=config,
        cluster_id=cluster_id,
        subject_id=subject_id,
        additive_covariate=additive,
        multiplicative_covariate=multiplicative,
        censoring_time=censoring_time,
        visit_offsets=visit_offsets,
        observation_subject=np.asarray(observation_subject, dtype=np.int64),
        visit_order=np.asarray(visit_order, dtype=np.int64),
        visit_time=np.asarray(visit_time, dtype=np.float64),
        panel_count=np.asarray(panel_count, dtype=np.int64),
    )
    sample.validate()
    truth = LatentTruth(
        dropout_time=dropout_time,
        cluster_frailty=cluster_frailty,
        subject_frailty=subject_frailty,
        cluster_baseline_multiplier=cluster_multiplier,
        marginal_mean_at_visits=np.asarray(
            marginal_mean_at_visits, dtype=np.float64
        ),
        conditional_mean_at_visits=np.asarray(
            conditional_mean_at_visits, dtype=np.float64
        ),
    )
    return SimulatedDataset(observed=sample, truth=truth)


def _generate_covariates(
    config: ScenarioConfig,
    cluster_id: IntArray,
    rng: Generator,
) -> tuple[FloatArray, FloatArray]:
    if config.covariates is CovariateDesign.FOLDED_NORMAL_BINARY:
        additive = np.abs(rng.normal(size=config.n_subjects))
        multiplicative = rng.binomial(1, 0.5, size=config.n_subjects)
    elif config.covariates is CovariateDesign.CLUSTER_SPECIFIC_BINARY:
        probability = cluster_covariate_probabilities(config)[cluster_id]
        additive = rng.binomial(1, probability)
        multiplicative = rng.binomial(1, probability)
    else:
        additive = rng.binomial(1, 0.5, size=config.n_subjects)
        multiplicative = rng.binomial(1, 0.5, size=config.n_subjects)
    return additive.astype(np.float64), multiplicative.astype(np.float64)


def _generate_visit_times(
    config: ScenarioConfig,
    censoring_time: float,
    common_grid: FloatArray,
    rng: Generator,
) -> FloatArray:
    if config.observation_scheme is ObservationScheme.FIXED_GRID:
        eligible = common_grid[
            common_grid <= censoring_time + _MEAN_TOLERANCE
        ]
        probability = config.fixed_grid_attendance_probability
        if probability == 1.0:
            return eligible.copy()
        attended = rng.binomial(1, probability, size=eligible.size).astype(bool)
        return eligible[attended].copy()
    n_visits = int(rng.poisson(config.observation_rate * censoring_time))
    if n_visits == 0:
        return np.empty(0, dtype=np.float64)
    positive_zero = np.nextafter(0.0, 1.0)
    return np.sort(
        rng.uniform(positive_zero, censoring_time, size=n_visits)
    ).astype(np.float64)


def _mean_one_gamma(variance: float, size: int, rng: Generator) -> FloatArray:
    if variance == 0:
        return np.ones(size, dtype=np.float64)
    return rng.gamma(shape=1 / variance, scale=variance, size=size).astype(np.float64)
