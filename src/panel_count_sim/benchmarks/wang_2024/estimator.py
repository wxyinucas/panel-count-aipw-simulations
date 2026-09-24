"""Closed-form Wang et al. (2024) estimator and cluster sandwich."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from .model import (
    FloatArray,
    IntArray,
    WangBaselineModel,
    WangPanelCountData,
)

if TYPE_CHECKING:
    from ...dgm import PanelCountSample


@dataclass(frozen=True, slots=True)
class WangBaselineEstimate:
    """Pointwise common-baseline estimate and its running maximum."""

    times: FloatArray
    raw_values: FloatArray
    monotone_values: FloatArray

    def evaluate(self, times: FloatArray | float) -> FloatArray:
        query = np.asarray(times, dtype=np.float64)
        positions = np.searchsorted(self.times, query, side="right") - 1
        result = np.zeros(query.shape, dtype=np.float64)
        valid = positions >= 0
        result[valid] = self.monotone_values[positions[valid]]
        return result


@dataclass(frozen=True, slots=True)
class WangFitDiagnostics:
    """Numerical checks for the closed-form estimating equation."""

    success: bool
    identified: bool
    score_infinity_norm: float
    sensitivity_condition_number: float
    minimum_observation_mean_increment: float
    message: str


@dataclass(frozen=True, slots=True)
class WangFitResult:
    """Regression, baseline, and cluster-sandwich estimates."""

    model: WangBaselineModel
    estimate: FloatArray
    covariance: FloatArray
    standard_error: FloatArray
    sensitivity: FloatArray
    score: FloatArray
    cluster_influence: FloatArray
    observation_times: FloatArray
    observation_mean_increments: FloatArray
    baseline: WangBaselineEstimate | None
    diagnostics: WangFitDiagnostics


@dataclass(frozen=True, slots=True)
class _PreparedWangData:
    data: WangPanelCountData
    times: FloatArray
    time_index: IntArray
    risk_count: IntArray
    risk_sum_z: FloatArray
    risk_sum_zz: FloatArray
    observed_count: IntArray
    observed_panel_sum: FloatArray
    observed_panel_covariate_sum: FloatArray
    observation_mean_increments: FloatArray


def fit_wang_2024(
    data: WangPanelCountData,
    model: WangBaselineModel | str,
    *,
    condition_limit: float = 1e10,
    score_tolerance: float = 1e-8,
) -> WangFitResult:
    """Fit Wang et al.'s common- or cluster-specific-baseline additive model.

    The sensitivity matrix uses the paper's ``1/n`` normalization.  The returned
    covariance uses the corresponding M-estimation scale

    ``A^{-1} (sum_k xi_k xi_k.T) A^{-1} / n^2``.

    This normalization makes the reported standard error shrink at the
    cluster-level ``n^{-1/2}`` rate.  It also resolves an apparent missing factor
    of ``1/n`` in the displayed finite-sample variance formula in the article.
    """

    data.validate()
    selected_model = WangBaselineModel(model)
    if not isfinite(condition_limit) or condition_limit <= 1:
        raise ValueError("condition_limit must be finite and exceed one")
    if not isfinite(score_tolerance) or score_tolerance <= 0:
        raise ValueError("score_tolerance must be finite and positive")
    prepared = _prepare(data)
    sensitivity, right_hand_side, increments = _estimating_matrices(
        prepared,
        selected_model,
    )
    condition_number = float(np.linalg.cond(sensitivity))
    identified = bool(
        np.linalg.matrix_rank(sensitivity) == data.covariate_dimension
        and np.isfinite(condition_number)
        and condition_number <= condition_limit
    )
    if identified:
        estimate = np.linalg.solve(sensitivity, right_hand_side)
    else:
        estimate = np.full(data.covariate_dimension, np.nan, dtype=np.float64)
    score = right_hand_side - sensitivity @ estimate
    score_norm = float(np.linalg.norm(score, ord=np.inf))

    baseline = (
        _estimate_common_baseline(prepared, estimate, increments)
        if selected_model is WangBaselineModel.COMMON and identified
        else None
    )
    covariance = np.full(
        (data.covariate_dimension, data.covariate_dimension),
        np.nan,
        dtype=np.float64,
    )
    cluster_influence = np.full(
        (data.n_clusters, data.covariate_dimension),
        np.nan,
        dtype=np.float64,
    )
    if identified and score_norm <= score_tolerance:
        cluster_influence = _cluster_influence(
            prepared,
            selected_model,
            estimate,
            increments,
            baseline,
        )
        inverse_sensitivity = np.linalg.inv(sensitivity)
        covariance = (
            inverse_sensitivity
            @ (cluster_influence.T @ cluster_influence)
            @ inverse_sensitivity.T
            / data.n_clusters**2
        )
    diagonal = np.diag(covariance)
    standard_error = np.full(diagonal.shape, np.nan, dtype=np.float64)
    valid_diagonal = np.isfinite(diagonal) & (diagonal >= -1e-12)
    standard_error[valid_diagonal] = np.sqrt(
        np.maximum(diagonal[valid_diagonal], 0.0)
    )
    success = bool(
        identified
        and score_norm <= score_tolerance
        and np.all(np.isfinite(standard_error))
    )
    messages: list[str] = []
    if not identified:
        messages.append("sensitivity matrix is singular or ill-conditioned")
    if score_norm > score_tolerance:
        messages.append("closed-form score exceeds tolerance")
    if not np.all(np.isfinite(standard_error)):
        messages.append("cluster sandwich is unavailable")
    if not messages:
        messages.append("closed-form estimator and cluster sandwich succeeded")
    return WangFitResult(
        model=selected_model,
        estimate=estimate,
        covariance=covariance,
        standard_error=standard_error,
        sensitivity=sensitivity,
        score=score,
        cluster_influence=cluster_influence,
        observation_times=prepared.times.copy(),
        observation_mean_increments=increments,
        baseline=baseline,
        diagnostics=WangFitDiagnostics(
            success=success,
            identified=identified,
            score_infinity_norm=score_norm,
            sensitivity_condition_number=condition_number,
            minimum_observation_mean_increment=float(increments.min()),
            message="; ".join(messages),
        ),
    )


def fit_wang_2024_project_sample(
    sample: PanelCountSample,
    model: WangBaselineModel | str,
    *,
    covariates: FloatArray | None = None,
    condition_limit: float = 1e10,
    score_tolerance: float = 1e-8,
) -> WangFitResult:
    """Fit the independent Wang implementation to a project data container."""

    data = WangPanelCountData.from_panel_count_sample(
        sample,
        covariates=covariates,
    )
    return fit_wang_2024(
        data,
        model,
        condition_limit=condition_limit,
        score_tolerance=score_tolerance,
    )


def _prepare(data: WangPanelCountData) -> _PreparedWangData:
    times, inverse = np.unique(data.visit_time, return_inverse=True)
    time_index = inverse.astype(np.int64, copy=False)
    n_times = times.size
    n_clusters = data.n_clusters
    p = data.covariate_dimension

    initial_count = np.bincount(
        data.cluster_id,
        minlength=n_clusters,
    ).astype(np.int64)
    initial_sum_z = np.zeros((n_clusters, p), dtype=np.float64)
    initial_sum_zz = np.zeros((n_clusters, p, p), dtype=np.float64)
    np.add.at(initial_sum_z, data.cluster_id, data.covariates)
    np.add.at(
        initial_sum_zz,
        data.cluster_id,
        data.covariates[:, :, None] * data.covariates[:, None, :],
    )

    removal_index = np.searchsorted(
        times,
        data.censoring_time,
        side="right",
    )
    count_change = np.zeros((n_times + 1, n_clusters), dtype=np.int64)
    sum_z_change = np.zeros(
        (n_times + 1, n_clusters, p),
        dtype=np.float64,
    )
    sum_zz_change = np.zeros(
        (n_times + 1, n_clusters, p, p),
        dtype=np.float64,
    )
    np.add.at(
        count_change,
        (removal_index, data.cluster_id),
        -1,
    )
    np.add.at(
        sum_z_change,
        (removal_index, data.cluster_id),
        -data.covariates,
    )
    np.add.at(
        sum_zz_change,
        (removal_index, data.cluster_id),
        -(data.covariates[:, :, None] * data.covariates[:, None, :]),
    )
    risk_count = (
        initial_count[None, :]
        + np.cumsum(count_change[:-1], axis=0)
    )
    risk_sum_z = (
        initial_sum_z[None, :, :]
        + np.cumsum(sum_z_change[:-1], axis=0)
    )
    risk_sum_zz = (
        initial_sum_zz[None, :, :, :]
        + np.cumsum(sum_zz_change[:-1], axis=0)
    )
    total_risk = risk_count.sum(axis=1)
    if np.any(total_risk <= 0):
        raise ValueError("an observed time has an empty risk set")

    observation_cluster = data.cluster_id[data.observation_subject]
    observed_count = np.zeros((n_times, n_clusters), dtype=np.int64)
    observed_panel_sum = np.zeros(
        (n_times, n_clusters),
        dtype=np.float64,
    )
    observed_panel_covariate_sum = np.zeros(
        (n_times, n_clusters, p),
        dtype=np.float64,
    )
    observation_coordinates = (time_index, observation_cluster)
    np.add.at(observed_count, observation_coordinates, 1)
    np.add.at(
        observed_panel_sum,
        observation_coordinates,
        data.panel_count,
    )
    np.add.at(
        observed_panel_covariate_sum,
        observation_coordinates,
        data.panel_count[:, None]
        * data.covariates[data.observation_subject],
    )
    observation_mean_increments = (
        observed_count.sum(axis=1) / total_risk
    )
    return _PreparedWangData(
        data=data,
        times=times,
        time_index=time_index,
        risk_count=risk_count,
        risk_sum_z=risk_sum_z,
        risk_sum_zz=risk_sum_zz,
        observed_count=observed_count,
        observed_panel_sum=observed_panel_sum,
        observed_panel_covariate_sum=observed_panel_covariate_sum,
        observation_mean_increments=observation_mean_increments,
    )


def _centers_and_covariance(
    prepared: _PreparedWangData,
    model: WangBaselineModel,
) -> tuple[FloatArray, FloatArray]:
    if model is WangBaselineModel.COMMON:
        total_count = prepared.risk_count.sum(axis=1)
        total_sum_z = prepared.risk_sum_z.sum(axis=1)
        center = total_sum_z / total_count[:, None]
        covariance_sum = prepared.risk_sum_zz.sum(axis=1) - np.einsum(
            "ti,tj->tij",
            total_sum_z,
            total_sum_z,
        ) / total_count[:, None, None]
        centers = np.broadcast_to(
            center[:, None, :],
            prepared.risk_sum_z.shape,
        )
        return centers, covariance_sum
    centers = np.zeros_like(prepared.risk_sum_z)
    nonempty = prepared.risk_count > 0
    np.divide(
        prepared.risk_sum_z,
        prepared.risk_count[:, :, None],
        out=centers,
        where=nonempty[:, :, None],
    )
    covariance_sum = prepared.risk_sum_zz.sum(axis=1)
    covariance_sum -= np.einsum(
        "tk,tki,tkj->tij",
        prepared.risk_count.astype(np.float64),
        centers,
        centers,
    )
    return centers, covariance_sum


def _estimating_matrices(
    prepared: _PreparedWangData,
    model: WangBaselineModel,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    data = prepared.data
    centers, covariance_sum = _centers_and_covariance(prepared, model)
    increments = prepared.observation_mean_increments
    sensitivity = np.einsum(
        "tij,t->ij",
        covariance_sum,
        prepared.times * increments,
    ) / data.n_clusters
    right_hand_side = (
        prepared.observed_panel_covariate_sum
        - centers * prepared.observed_panel_sum[:, :, None]
    ).sum(axis=(0, 1)) / data.n_clusters
    return sensitivity, right_hand_side, increments


def _estimate_common_baseline(
    prepared: _PreparedWangData,
    estimate: FloatArray,
    increments: FloatArray,
) -> WangBaselineEstimate:
    total_risk = prepared.risk_count.sum(axis=1)
    total_sum_z = prepared.risk_sum_z.sum(axis=1)
    denominator = total_risk * increments
    raw = (
        prepared.observed_panel_sum.sum(axis=1)
        - increments
        * prepared.times
        * (total_sum_z @ estimate)
    ) / denominator
    monotone = np.maximum.accumulate(np.maximum(raw, 0.0))
    return WangBaselineEstimate(
        times=prepared.times.copy(),
        raw_values=raw,
        monotone_values=monotone,
    )


def _cluster_influence(
    prepared: _PreparedWangData,
    model: WangBaselineModel,
    estimate: FloatArray,
    increments: FloatArray,
    baseline: WangBaselineEstimate | None,
) -> FloatArray:
    data = prepared.data
    total_risk = prepared.risk_count.sum(axis=1)
    centers, covariance_sum = _centers_and_covariance(prepared, model)
    phi_beta_t = (
        np.einsum("tij,j->ti", covariance_sum, estimate)
        * prepared.times[:, None]
        / total_risk[:, None]
    )
    observed_mark = (
        prepared.observed_panel_covariate_sum
        - centers * prepared.observed_panel_sum[:, :, None]
    )
    beta_sum_z = np.einsum(
        "tkj,j->tk",
        prepared.risk_sum_z,
        estimate,
    )
    covariate_mean_drift = np.einsum(
        "tkij,j->tki",
        prepared.risk_sum_zz,
        estimate,
    ) - centers * beta_sum_z[:, :, None]
    covariate_mean_drift *= prepared.times[:, None, None]
    if model is WangBaselineModel.COMMON:
        if baseline is None:
            raise ValueError("common-baseline influence requires a baseline")
        covariate_mean_drift += baseline.raw_values[:, None, None] * (
            prepared.risk_sum_z
            - centers * prepared.risk_count[:, :, None]
        )
    first_term = (
        observed_mark
        - increments[:, None, None] * covariate_mean_drift
    )
    observation_residual = (
        prepared.observed_count
        - prepared.risk_count * increments[:, None]
    )
    return (
        first_term
        - observation_residual[:, :, None] * phi_beta_t[:, None, :]
    ).sum(axis=0)
