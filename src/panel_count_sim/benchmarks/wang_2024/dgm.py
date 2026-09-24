"""Original-paper data generator for Wang et al. (2024)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from ...rng import replication_rng
from .model import (
    FloatArray,
    WangBaselineModel,
    WangBaselineShape,
    WangCovariateDesign,
    WangPanelCountData,
    WangSimulationDesign,
)


@dataclass(frozen=True, slots=True)
class WangSimulationTruth:
    """Latent quantities retained only for reproducibility diagnostics."""

    cluster_effect: FloatArray
    cluster_baseline_multiplier: FloatArray
    cumulative_mean_at_visits: FloatArray


@dataclass(frozen=True, slots=True)
class WangSimulatedDataset:
    """Observed data, latent truth, and the exact serialized design."""

    design: WangSimulationDesign
    observed: WangPanelCountData
    truth: WangSimulationTruth


def simulate_wang_2024_replication(
    design: WangSimulationDesign,
    *,
    master_seed: int,
    replication_id: int,
) -> WangSimulatedDataset:
    """Generate one execution-order-independent original-paper replication."""

    rng = replication_rng(master_seed, design.scenario_id, replication_id)
    return generate_wang_2024_dataset(design, rng)


def generate_wang_2024_dataset(
    design: WangSimulationDesign,
    rng: Generator,
) -> WangSimulatedDataset:
    """Generate Section 5's Poisson-increment panel-count design."""

    design.validate()
    n_subjects = design.n_subjects
    cluster_id = np.repeat(
        np.arange(design.n_clusters, dtype=np.int64),
        design.cluster_size,
    )
    covariate_probabilities = _covariate_probabilities(design)
    covariates = rng.binomial(
        1,
        covariate_probabilities[cluster_id, None],
        size=(n_subjects, design.covariate_dimension),
    ).astype(np.float64)
    cluster_effect = _mean_one_gamma(
        design.cluster_effect_variance,
        design.n_clusters,
        rng,
    )
    baseline_multiplier = _cluster_baseline_multipliers(design)
    censoring_time = rng.uniform(
        design.censoring_lower_fraction * design.tau,
        design.censoring_upper_fraction * design.tau,
        size=n_subjects,
    ).astype(np.float64)

    n_visits = rng.poisson(
        design.observation_rate * censoring_time
    ).astype(np.int64)
    visit_offsets = np.concatenate(
        (
            np.array([0], dtype=np.int64),
            np.cumsum(n_visits, dtype=np.int64),
        )
    )
    observation_subject = np.repeat(
        np.arange(n_subjects, dtype=np.int64),
        n_visits,
    )
    beta = np.asarray(design.beta, dtype=np.float64)
    positive_zero = np.nextafter(0.0, 1.0)
    uniform_fraction = rng.uniform(
        positive_zero,
        1.0,
        size=observation_subject.size,
    )
    order = np.lexsort((uniform_fraction, observation_subject))
    observation_subject = observation_subject[order]
    uniform_fraction = uniform_fraction[order]
    visit_time = (
        uniform_fraction * censoring_time[observation_subject]
    ).astype(np.float64)
    observation_cluster = cluster_id[observation_subject]
    covariate_effect = covariates @ beta
    cumulative_mean_at_visits = (
        baseline_multiplier[observation_cluster]
        * _baseline_mean(visit_time, design)
        + cluster_effect[observation_cluster]
        * covariate_effect[observation_subject]
        * visit_time
    )
    previous_mean = np.zeros_like(cumulative_mean_at_visits)
    if previous_mean.size > 1:
        previous_mean[1:] = cumulative_mean_at_visits[:-1]
    nonempty_subjects = n_visits > 0
    group_starts = visit_offsets[:-1][nonempty_subjects]
    previous_mean[group_starts] = 0.0
    mean_increments = cumulative_mean_at_visits - previous_mean
    if np.any(mean_increments < -1e-12):
        raise ValueError(
            "the Wang design produced a negative Poisson mean increment"
        )
    mean_increments[np.abs(mean_increments) <= 1e-12] = 0.0
    event_increments = rng.poisson(mean_increments).astype(np.int64)
    cumulative_events = np.cumsum(event_increments, dtype=np.int64)
    prior_events = np.zeros(n_subjects, dtype=np.int64)
    starts_after_zero = group_starts > 0
    prior_events[np.flatnonzero(nonempty_subjects)[starts_after_zero]] = (
        cumulative_events[group_starts[starts_after_zero] - 1]
    )
    panel_count = (
        cumulative_events - np.repeat(prior_events, n_visits)
    ).astype(np.int64)

    observed = WangPanelCountData(
        scenario_id=design.scenario_id,
        n_clusters=design.n_clusters,
        cluster_id=cluster_id,
        covariates=covariates,
        censoring_time=censoring_time,
        visit_offsets=visit_offsets,
        observation_subject=observation_subject,
        visit_time=visit_time,
        panel_count=panel_count,
    )
    observed.validate()
    return WangSimulatedDataset(
        design=design,
        observed=observed,
        truth=WangSimulationTruth(
            cluster_effect=cluster_effect,
            cluster_baseline_multiplier=baseline_multiplier,
            cumulative_mean_at_visits=cumulative_mean_at_visits,
        ),
    )


def _baseline_mean(
    times: FloatArray,
    design: WangSimulationDesign,
) -> FloatArray:
    if design.baseline_shape is WangBaselineShape.LINEAR:
        return np.asarray(times, dtype=np.float64)
    if design.baseline_shape is WangBaselineShape.QUADRATIC:
        return np.square(times)
    return np.sqrt(times)


def _cluster_baseline_multipliers(
    design: WangSimulationDesign,
) -> FloatArray:
    if design.model is WangBaselineModel.COMMON:
        return np.ones(design.n_clusters, dtype=np.float64)
    k = np.arange(1, design.n_clusters + 1, dtype=np.float64)
    return 1.0 + (5.0 * k - design.n_clusters / 2.0) / design.n_clusters


def _covariate_probabilities(
    design: WangSimulationDesign,
) -> FloatArray:
    if design.covariate_design is WangCovariateDesign.IID:
        return np.full(design.n_clusters, 0.5, dtype=np.float64)
    k = np.arange(1, design.n_clusters + 1, dtype=np.float64)
    return (
        0.5
        / (1.0 + 1.0 / (2.0 * design.n_clusters))
        * (1.0 + (k - design.n_clusters / 2.0) / design.n_clusters)
    )


def _mean_one_gamma(
    variance: float,
    size: int,
    rng: Generator,
) -> FloatArray:
    if variance == 0:
        return np.ones(size, dtype=np.float64)
    return rng.gamma(
        shape=1.0 / variance,
        scale=variance,
        size=size,
    ).astype(np.float64)
