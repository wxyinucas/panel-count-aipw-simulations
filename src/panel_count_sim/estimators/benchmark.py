"""Regression estimation and sandwich inference for the two paper models.

The implementation follows the estimating equations in ``tex/contents/3_estimation``.
The additive and multiplicative links are respectively the identity and exponential
links used by the simulation design.  The current data container has one scalar
covariate in each component, so the full parameter is ``theta = (beta, gamma)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ..dgm import PanelCountSample
from ..config import (
    CovariateDesign,
    ModelKind,
    ObservationScheme,
    PopulationIdentificationStatus,
)

if TYPE_CHECKING:
    from ..validation.identification import IdentificationPreflightResult


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
_PARAMETER_NAMES: Final = ("beta", "gamma")


@dataclass(frozen=True, slots=True)
class FitOptions:
    """Numerical controls and optional restricted-model parameters."""

    initial_beta: float = 0.0
    initial_gamma: float = 0.0
    fixed_beta: float | None = None
    fixed_gamma: float | None = None
    max_function_evaluations: int = 500
    score_tolerance: float = 1e-7
    sensitivity_condition_limit: float = 1e10
    gamma_bound: float = 20.0

    def validate(self) -> None:
        values = (self.initial_beta, self.initial_gamma)
        if not all(isfinite(value) for value in values):
            raise ValueError("initial parameter values must be finite")
        fixed_values = (
            ("fixed_beta", self.fixed_beta),
            ("fixed_gamma", self.fixed_gamma),
        )
        for name, value in fixed_values:
            if value is not None and not isfinite(value):
                raise ValueError(f"{name} must be finite when supplied")
        if self.fixed_beta is not None and self.fixed_gamma is not None:
            raise ValueError("at least one regression parameter must remain free")
        if self.max_function_evaluations <= 0:
            raise ValueError("max_function_evaluations must be positive")
        if self.score_tolerance <= 0:
            raise ValueError("score_tolerance must be positive")
        if self.sensitivity_condition_limit <= 1:
            raise ValueError("sensitivity_condition_limit must exceed one")
        if not isfinite(self.gamma_bound) or self.gamma_bound <= 0:
            raise ValueError("gamma_bound must be finite and positive")
        candidate_gamma = (
            self.initial_gamma if self.fixed_gamma is None else self.fixed_gamma
        )
        if abs(candidate_gamma) > self.gamma_bound:
            raise ValueError("initial or fixed gamma lies outside gamma_bound")


@dataclass(frozen=True, slots=True)
class BaselineEstimate:
    """Raw and nonnegative running-maximum common-baseline estimates."""

    times: FloatArray
    raw_values: FloatArray
    monotone_values: FloatArray
    zero_denominator: BoolArray

    def evaluate(self, times: FloatArray | float) -> FloatArray:
        """Evaluate the right-continuous step estimator at arbitrary times."""

        query = np.asarray(times, dtype=np.float64)
        positions = np.searchsorted(self.times, query, side="right") - 1
        values = np.zeros(query.shape, dtype=np.float64)
        valid = positions >= 0
        values[valid] = self.monotone_values[positions[valid]]
        return values


@dataclass(frozen=True, slots=True)
class TheoryScope:
    """Design-level checks for invoking the paper's asymptotic results.

    These fields encode assumptions readable from ``ScenarioConfig``, the fitted
    sensitivity matrix, and a validated independent preflight result.  They are not
    a mechanical proof of all moment and empirical-process conditions in the paper.
    """

    baseline_structure_compatible: bool
    parameter_restriction_compatible: bool
    model_specification_compatible: bool
    bounded_covariate_condition: bool
    strict_mean_validity_condition: bool
    fixed_grid_condition: bool
    step_baseline_condition: bool
    population_identification_status: PopulationIdentificationStatus
    regression_asymptotics_within_scope: bool
    baseline_gridpoint_consistency_within_scope: bool | None
    baseline_uniform_curve_consistency_within_scope: bool | None
    sandwich_consistency_within_scope: bool
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FitDiagnostics:
    """Convergence, identification, and fitted-mean diagnostics."""

    solver_converged: bool
    identified: bool
    variance_available: bool
    theory_scope: TheoryScope
    message: str
    function_evaluations: int
    jacobian_evaluations: int | None
    score_infinity_norm: float
    sensitivity_condition_number: float
    zero_baseline_denominators: int
    mean_validity_violations: int | None
    minimum_fitted_mean_increment: float | None

    @property
    def success(self) -> bool:
        return self.solver_converged and self.identified and self.variance_available


@dataclass(frozen=True, slots=True)
class EstimationResult:
    """Parameter estimates, cluster sandwich inference, and optional baseline."""

    model: ModelKind
    parameter_names: tuple[str, str]
    estimate: FloatArray
    free_parameter_mask: BoolArray
    score: FloatArray
    covariance: FloatArray
    omit_observation_correction_covariance: FloatArray
    naive_covariance: FloatArray
    standard_error: FloatArray
    omit_observation_correction_standard_error: FloatArray
    naive_standard_error: FloatArray
    sensitivity: FloatArray
    meat: FloatArray
    omit_observation_correction_meat: FloatArray
    cluster_influence: FloatArray
    subject_influence: FloatArray
    uncorrected_cluster_influence: FloatArray
    uncorrected_subject_influence: FloatArray
    observation_correction_cluster: FloatArray
    observation_correction_subject: FloatArray
    observation_times: FloatArray
    observation_mean_increments: FloatArray
    baseline: BaselineEstimate | None
    identification_preflight: IdentificationPreflightResult | None
    diagnostics: FitDiagnostics

    @property
    def beta(self) -> float:
        return float(self.estimate[0])

    @property
    def gamma(self) -> float:
        return float(self.estimate[1])


@dataclass(frozen=True, slots=True)
class _PreparedData:
    sample: PanelCountSample
    times: FloatArray
    time_index_for_observation: IntArray
    observed_positions: tuple[IntArray, ...]
    censoring_order: IntArray
    risk_starts: IntArray
    cluster_censoring_orders: tuple[IntArray, ...]
    cluster_observed_positions: tuple[IntArray, ...]
    observation_mean_increments: FloatArray
    additive_covariate: FloatArray
    multiplicative_covariate: FloatArray
    covariates: FloatArray

    @property
    def n_clusters(self) -> int:
        return self.sample.config.n_clusters

    @property
    def n_subjects(self) -> int:
        return self.sample.n_subjects


def fit_panel_count_model(
    sample: PanelCountSample,
    model: ModelKind | str | None = None,
    *,
    options: FitOptions | None = None,
    identification_preflight: IdentificationPreflightResult | None = None,
) -> EstimationResult:
    """Fit Model I or Model II and compute cluster and naive sandwich covariance.

    ``fixed_gamma=0`` fits the additive-only restriction and ``fixed_beta=0`` fits
    the multiplicative-only restriction.  The returned two-vector always retains
    the order ``(beta, gamma)``; fixed parameters have zero reported variance.
    When supplied, ``identification_preflight`` must certify the exact scenario,
    fitted model, and restriction used by this fit.
    """

    sample.validate()
    selected_model = sample.config.model if model is None else ModelKind(model)
    controls = FitOptions() if options is None else options
    controls.validate()
    identification_status = _validated_identification_status(
        sample,
        selected_model,
        controls,
        identification_preflight,
    )
    prepared = _prepare_data(sample)

    fixed = np.array(
        [
            np.nan if controls.fixed_beta is None else controls.fixed_beta,
            np.nan if controls.fixed_gamma is None else controls.fixed_gamma,
        ],
        dtype=np.float64,
    )
    free_mask = np.isnan(fixed)
    initial_full = np.array(
        [controls.initial_beta, controls.initial_gamma], dtype=np.float64
    )
    initial_full[~free_mask] = fixed[~free_mask]

    def expand(free_parameters: FloatArray) -> FloatArray:
        theta = fixed.copy()
        theta[free_mask] = free_parameters
        return theta

    def objective(free_parameters: FloatArray) -> FloatArray:
        theta = expand(free_parameters)
        return _score(prepared, theta, selected_model)[free_mask] / prepared.n_clusters

    lower = np.array([-np.inf, -controls.gamma_bound], dtype=np.float64)[free_mask]
    upper = np.array([np.inf, controls.gamma_bound], dtype=np.float64)[free_mask]
    solution = least_squares(
        objective,
        initial_full[free_mask],
        bounds=(lower, upper),
        jac="3-point",
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        max_nfev=controls.max_function_evaluations,
        x_scale="jac",
    )
    estimate = expand(solution.x)
    full_score = _score(prepared, estimate, selected_model)
    free_score = full_score[free_mask]
    score_norm = float(np.linalg.norm(free_score / prepared.n_clusters, ord=np.inf))
    solver_converged = bool(solution.success and score_norm <= controls.score_tolerance)

    jacobian = np.asarray(solution.jac, dtype=np.float64).reshape(
        free_mask.sum(), free_mask.sum()
    )
    sensitivity = -jacobian
    condition_number = float(np.linalg.cond(sensitivity))
    identified = bool(
        np.linalg.matrix_rank(sensitivity) == free_mask.sum()
        and np.isfinite(condition_number)
        and condition_number <= controls.sensitivity_condition_limit
    )
    theory_scope = _assess_theory_scope(
        sample,
        selected_model,
        controls,
        identified,
        identification_status,
    )

    baseline = (
        _estimate_common_baseline(prepared, estimate)
        if selected_model is ModelKind.COMMON_BASELINE
        else None
    )
    (
        cluster_full,
        subject_full,
        cluster_uncorrected,
        subject_uncorrected,
        cluster_observation_correction,
        subject_observation_correction,
    ) = _influence_contributions(
        prepared, estimate, selected_model, baseline
    )
    cluster_influence = cluster_full[:, free_mask]
    subject_influence = subject_full[:, free_mask]
    uncorrected_cluster_influence = cluster_uncorrected[:, free_mask]
    uncorrected_subject_influence = subject_uncorrected[:, free_mask]
    observation_correction_cluster = cluster_observation_correction[:, free_mask]
    observation_correction_subject = subject_observation_correction[:, free_mask]
    centered_cluster = cluster_influence - cluster_influence.mean(axis=0)
    meat = centered_cluster.T @ centered_cluster / prepared.n_clusters
    centered_uncorrected_cluster = (
        uncorrected_cluster_influence
        - uncorrected_cluster_influence.mean(axis=0)
    )
    omit_observation_correction_meat = (
        centered_uncorrected_cluster.T @ centered_uncorrected_cluster
        / prepared.n_clusters
    )

    covariance = np.zeros((2, 2), dtype=np.float64)
    omit_observation_correction_covariance = np.zeros((2, 2), dtype=np.float64)
    naive_covariance = np.zeros((2, 2), dtype=np.float64)
    variance_available = solver_converged and identified
    if variance_available:
        total_jacobian = jacobian * prepared.n_clusters
        inverse_total_jacobian = np.linalg.inv(total_jacobian)
        covariance_free = (
            inverse_total_jacobian
            @ (centered_cluster.T @ centered_cluster)
            @ inverse_total_jacobian.T
        )
        omit_free = (
            inverse_total_jacobian
            @ (
                centered_uncorrected_cluster.T
                @ centered_uncorrected_cluster
            )
            @ inverse_total_jacobian.T
        )
        centered_subject = subject_influence - subject_influence.mean(axis=0)
        naive_free = (
            inverse_total_jacobian
            @ (centered_subject.T @ centered_subject)
            @ inverse_total_jacobian.T
        )
        covariance[np.ix_(free_mask, free_mask)] = covariance_free
        omit_observation_correction_covariance[
            np.ix_(free_mask, free_mask)
        ] = omit_free
        naive_covariance[np.ix_(free_mask, free_mask)] = naive_free
    else:
        covariance[np.ix_(free_mask, free_mask)] = np.nan
        omit_observation_correction_covariance[
            np.ix_(free_mask, free_mask)
        ] = np.nan
        naive_covariance[np.ix_(free_mask, free_mask)] = np.nan

    standard_error = _standard_errors(covariance)
    omit_observation_correction_standard_error = _standard_errors(
        omit_observation_correction_covariance
    )
    naive_standard_error = _standard_errors(naive_covariance)
    violations, minimum_increment = _mean_validity_diagnostics(
        prepared, estimate, baseline
    )
    zero_denominators = (
        int(np.count_nonzero(baseline.zero_denominator))
        if baseline is not None
        else 0
    )
    messages = [solution.message]
    if not solution.success:
        messages.append("numerical solver did not report convergence")
    if score_norm > controls.score_tolerance:
        messages.append(
            f"normalized score infinity norm {score_norm:.3g} exceeds tolerance"
        )
    if not identified:
        messages.append(
            "sensitivity matrix is singular or ill-conditioned "
            f"({condition_number:.3g})"
        )
    diagnostics = FitDiagnostics(
        solver_converged=solver_converged,
        identified=identified,
        variance_available=variance_available,
        theory_scope=theory_scope,
        message="; ".join(messages),
        function_evaluations=int(solution.nfev),
        jacobian_evaluations=(
            None if solution.njev is None else int(solution.njev)
        ),
        score_infinity_norm=score_norm,
        sensitivity_condition_number=condition_number,
        zero_baseline_denominators=zero_denominators,
        mean_validity_violations=violations,
        minimum_fitted_mean_increment=minimum_increment,
    )
    return EstimationResult(
        model=selected_model,
        parameter_names=_PARAMETER_NAMES,
        estimate=estimate,
        free_parameter_mask=free_mask,
        score=full_score,
        covariance=covariance,
        omit_observation_correction_covariance=(
            omit_observation_correction_covariance
        ),
        naive_covariance=naive_covariance,
        standard_error=standard_error,
        omit_observation_correction_standard_error=(
            omit_observation_correction_standard_error
        ),
        naive_standard_error=naive_standard_error,
        sensitivity=sensitivity,
        meat=meat,
        omit_observation_correction_meat=omit_observation_correction_meat,
        cluster_influence=cluster_influence,
        subject_influence=subject_influence,
        uncorrected_cluster_influence=uncorrected_cluster_influence,
        uncorrected_subject_influence=uncorrected_subject_influence,
        observation_correction_cluster=observation_correction_cluster,
        observation_correction_subject=observation_correction_subject,
        observation_times=prepared.times,
        observation_mean_increments=prepared.observation_mean_increments,
        baseline=baseline,
        identification_preflight=identification_preflight,
        diagnostics=diagnostics,
    )


def _prepare_data(sample: PanelCountSample) -> _PreparedData:
    if sample.n_observations == 0:
        raise ValueError("at least one panel-count observation is required")
    times, inverse = np.unique(sample.visit_time, return_inverse=True)
    position_order = np.argsort(inverse, kind="stable")
    group_sizes = np.bincount(inverse, minlength=times.size)
    split_points = np.cumsum(group_sizes)[:-1]
    observed_positions = tuple(
        group.astype(np.int64, copy=False)
        for group in np.split(position_order, split_points)
    )
    censoring_order = np.argsort(sample.censoring_time, kind="stable").astype(
        np.int64,
        copy=False,
    )
    ordered_censoring = sample.censoring_time[censoring_order]
    risk_starts = np.searchsorted(ordered_censoring, times, side="left").astype(
        np.int64,
        copy=False,
    )
    risk_sizes = sample.n_subjects - risk_starts
    if np.any(risk_sizes == 0):
        raise ValueError("every observed time must have a nonempty risk set")
    cluster_order = np.lexsort((sample.censoring_time, sample.cluster_id))
    cluster_sizes = np.bincount(
        sample.cluster_id,
        minlength=sample.config.n_clusters,
    )
    cluster_split_points = np.cumsum(cluster_sizes)[:-1]
    cluster_censoring_orders = tuple(
        group.astype(np.int64, copy=False)
        for group in np.split(cluster_order, cluster_split_points)
    )
    observation_clusters = sample.cluster_id[sample.observation_subject]
    observation_cluster_order = np.argsort(observation_clusters, kind="stable")
    observation_cluster_sizes = np.bincount(
        observation_clusters,
        minlength=sample.config.n_clusters,
    )
    observation_cluster_split_points = np.cumsum(observation_cluster_sizes)[:-1]
    cluster_observed_positions = tuple(
        group.astype(np.int64, copy=False)
        for group in np.split(
            observation_cluster_order,
            observation_cluster_split_points,
        )
    )
    observation_mean_increments = np.array(
        [
            observed.size / risk_size
            for observed, risk_size in zip(
                observed_positions,
                risk_sizes,
                strict=True,
            )
        ],
        dtype=np.float64,
    )
    additive = np.asarray(sample.additive_covariate, dtype=np.float64)
    multiplicative = np.asarray(sample.multiplicative_covariate, dtype=np.float64)
    return _PreparedData(
        sample=sample,
        times=times,
        time_index_for_observation=inverse.astype(np.int64, copy=False),
        observed_positions=observed_positions,
        censoring_order=censoring_order,
        risk_starts=risk_starts,
        cluster_censoring_orders=cluster_censoring_orders,
        cluster_observed_positions=cluster_observed_positions,
        observation_mean_increments=observation_mean_increments,
        additive_covariate=additive,
        multiplicative_covariate=multiplicative,
        covariates=np.column_stack((additive, multiplicative)),
    )


def _score(
    prepared: _PreparedData,
    theta: FloatArray,
    model: ModelKind,
    *,
    panel_marks: FloatArray | None = None,
) -> FloatArray:
    sample = prepared.sample
    marks = (
        np.asarray(sample.panel_count, dtype=np.float64)
        if panel_marks is None
        else np.asarray(panel_marks, dtype=np.float64)
    )
    if marks.shape != (sample.n_observations,):
        raise ValueError("panel_marks must have one value per observation")

    observed_subjects = sample.observation_subject
    observed_time_index = prepared.time_index_for_observation
    if model is ModelKind.COMMON_BASELINE:
        centers, centered_additive_sums = _risk_set_quantities(
            prepared,
            theta,
            model,
        )
        observed_centers = centers[observed_time_index]
    else:
        observed_centers, centered_additive_sums = _cluster_score_quantities(
            prepared,
            theta,
        )
    score = (
        (prepared.covariates[observed_subjects] - observed_centers)
        * marks[:, np.newaxis]
    ).sum(axis=0)
    drift = (
        prepared.observation_mean_increments[:, np.newaxis]
        * prepared.times[:, np.newaxis]
        * centered_additive_sums
    ).sum(axis=0)
    return score - drift


def _cluster_score_quantities(
    prepared: _PreparedData,
    theta: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return Model II centers without a time-by-cluster risk-set tensor.

    Each cluster's centered additive contribution changes only when one of its
    subjects leaves the risk set.  Recording those changes on the global visit
    grid gives the same quantities as ``_cluster_risk_sums`` with memory linear
    in the number of observations and subjects.
    """

    beta, gamma = theta
    weights = np.exp(gamma * prepared.multiplicative_covariate)
    additive_rate = beta * prepared.additive_covariate
    values = np.column_stack(
        (
            weights,
            weights[:, np.newaxis] * prepared.covariates,
            additive_rate,
            additive_rate[:, np.newaxis] * prepared.covariates,
        )
    )
    sample = prepared.sample
    observation_centers = np.zeros((sample.n_observations, 2), dtype=np.float64)
    centered_additive_at_origin = np.zeros(2, dtype=np.float64)
    centered_additive_changes = np.zeros(
        (prepared.times.size + 1, 2),
        dtype=np.float64,
    )

    cluster_sizes = {order.size for order in prepared.cluster_censoring_orders}
    if len(cluster_sizes) == 1:
        order_matrix = np.stack(prepared.cluster_censoring_orders)
        ordered_values = values[order_matrix]
        cumulative = np.zeros(
            (
                prepared.n_clusters,
                order_matrix.shape[1] + 1,
                values.shape[1],
            ),
            dtype=np.float64,
        )
        cumulative[:, :-1] = np.cumsum(
            ordered_values[:, ::-1],
            axis=1,
        )[:, ::-1]
        denominators = cumulative[:, :, 0]
        centers = np.zeros((*denominators.shape, 2), dtype=np.float64)
        np.divide(
            cumulative[:, :, 1:3],
            denominators[:, :, np.newaxis],
            out=centers,
            where=denominators[:, :, np.newaxis] > np.finfo(np.float64).tiny,
        )
        centered_additive = cumulative[:, :, 4:6] - (
            centers * cumulative[:, :, 3, np.newaxis]
        )
        centered_additive_at_origin = centered_additive[:, 0].sum(axis=0)
        changes = centered_additive[:, 1:] - centered_additive[:, :-1]
        change_indices = np.searchsorted(
            prepared.times,
            sample.censoring_time[order_matrix],
            side="right",
        )
        np.add.at(
            centered_additive_changes,
            change_indices.ravel(),
            changes.reshape(-1, 2),
        )

        observation_clusters = sample.cluster_id[sample.observation_subject]
        observation_order_matrix = order_matrix[observation_clusters]
        starts = np.sum(
            sample.censoring_time[observation_order_matrix]
            < sample.visit_time[:, np.newaxis],
            axis=1,
        )
        observation_centers = centers[observation_clusters, starts]
        centered_additive_sums = centered_additive_at_origin + np.cumsum(
            centered_additive_changes[:-1],
            axis=0,
        )
        return observation_centers, centered_additive_sums

    for order, observed_positions in zip(
        prepared.cluster_censoring_orders,
        prepared.cluster_observed_positions,
        strict=True,
    ):
        ordered_values = values[order]
        cumulative = np.zeros((order.size + 1, values.shape[1]), dtype=np.float64)
        cumulative[:-1] = np.cumsum(ordered_values[::-1], axis=0)[::-1]

        current = _centered_additive_from_statistics(cumulative[0])
        centered_additive_at_origin += current
        for removal_index, subject_index in enumerate(order):
            updated = _centered_additive_from_statistics(
                cumulative[removal_index + 1]
            )
            change_index = np.searchsorted(
                prepared.times,
                sample.censoring_time[subject_index],
                side="right",
            )
            centered_additive_changes[change_index] += updated - current
            current = updated

        if observed_positions.size:
            starts = np.searchsorted(
                sample.censoring_time[order],
                sample.visit_time[observed_positions],
                side="left",
            )
            observation_statistics = cumulative[starts]
            observation_centers[observed_positions] = (
                observation_statistics[:, 1:3]
                / observation_statistics[:, 0, np.newaxis]
            )

    centered_additive_sums = centered_additive_at_origin + np.cumsum(
        centered_additive_changes[:-1],
        axis=0,
    )
    return observation_centers, centered_additive_sums


def _centered_additive_from_statistics(statistics: FloatArray) -> FloatArray:
    if statistics[0] <= np.finfo(np.float64).tiny:
        return np.zeros(2, dtype=np.float64)
    center = statistics[1:3] / statistics[0]
    return statistics[4:6] - center * statistics[3]


def _risk_set_quantities(
    prepared: _PreparedData,
    theta: FloatArray,
    model: ModelKind,
) -> tuple[FloatArray, FloatArray]:
    """Return weighted centers and centered additive sums at all visit times."""

    beta, gamma = theta
    weights = np.exp(gamma * prepared.multiplicative_covariate)
    additive_rate = beta * prepared.additive_covariate
    values = np.column_stack(
        (
            weights,
            weights[:, np.newaxis] * prepared.covariates,
            additive_rate,
            additive_rate[:, np.newaxis] * prepared.covariates,
        )
    )
    if model is ModelKind.COMMON_BASELINE:
        statistics = _global_risk_sums(prepared, values)
        centers = statistics[:, 1:3] / statistics[:, 0, np.newaxis]
        centered_additive = statistics[:, 4:6] - (
            centers * statistics[:, 3, np.newaxis]
        )
        return centers, centered_additive

    statistics = _cluster_risk_sums(prepared, values)
    centers = np.zeros(
        (prepared.times.size, prepared.n_clusters, 2),
        dtype=np.float64,
    )
    nonempty = statistics[:, :, 0] > 0
    centers[nonempty] = (
        statistics[:, :, 1:3][nonempty]
        / statistics[:, :, 0][nonempty, np.newaxis]
    )
    centered_by_cluster = statistics[:, :, 4:6] - (
        centers * statistics[:, :, 3, np.newaxis]
    )
    return centers, centered_by_cluster.sum(axis=1)


def _global_risk_sums(
    prepared: _PreparedData,
    values: FloatArray,
) -> FloatArray:
    ordered = values[prepared.censoring_order]
    cumulative = np.zeros((prepared.n_subjects + 1, values.shape[1]))
    cumulative[:-1] = np.cumsum(ordered[::-1], axis=0)[::-1]
    return cumulative[prepared.risk_starts]


def _cluster_risk_sums(
    prepared: _PreparedData,
    values: FloatArray,
) -> FloatArray:
    result = np.zeros(
        (prepared.times.size, prepared.n_clusters, values.shape[1]),
        dtype=np.float64,
    )
    censoring = prepared.sample.censoring_time
    for cluster_index, order in enumerate(prepared.cluster_censoring_orders):
        starts = np.searchsorted(censoring[order], prepared.times, side="left")
        cumulative = np.zeros((order.size + 1, values.shape[1]))
        cumulative[:-1] = np.cumsum(values[order][::-1], axis=0)[::-1]
        result[:, cluster_index] = cumulative[starts]
    return result


def _estimate_common_baseline(
    prepared: _PreparedData,
    theta: FloatArray,
) -> BaselineEstimate:
    beta, gamma = theta
    multiplicative_weight = np.exp(gamma * prepared.multiplicative_covariate)
    additive_rate = beta * prepared.additive_covariate
    raw = np.zeros(prepared.times.size, dtype=np.float64)
    zero_denominator = np.zeros(prepared.times.size, dtype=np.bool_)
    sample = prepared.sample
    risk_sums = _global_risk_sums(
        prepared,
        np.column_stack((multiplicative_weight, additive_rate)),
    )
    for time_index, time in enumerate(prepared.times):
        observed_positions = prepared.observed_positions[time_index]
        increment = prepared.observation_mean_increments[time_index]
        denominator = increment * risk_sums[time_index, 0]
        if denominator <= np.finfo(np.float64).tiny:
            zero_denominator[time_index] = True
            continue
        numerator = (
            sample.panel_count[observed_positions].sum()
            - increment * risk_sums[time_index, 1] * time
        )
        raw[time_index] = numerator / denominator
    monotone = np.maximum.accumulate(np.maximum(raw, 0.0))
    return BaselineEstimate(
        times=prepared.times.copy(),
        raw_values=raw,
        monotone_values=monotone,
        zero_denominator=zero_denominator,
    )


def _influence_contributions(
    prepared: _PreparedData,
    theta: FloatArray,
    model: ModelKind,
    baseline: BaselineEstimate | None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    beta, gamma = theta
    multiplicative_weight = np.exp(gamma * prepared.multiplicative_covariate)
    additive_rate = beta * prepared.additive_covariate
    sample = prepared.sample
    centers, centered_additive_sums = _risk_set_quantities(
        prepared,
        theta,
        model,
    )
    risk_sizes = prepared.n_subjects - prepared.risk_starts
    rho = (
        centered_additive_sums
        * prepared.times[:, np.newaxis]
        / risk_sizes[:, np.newaxis]
    )
    increment = prepared.observation_mean_increments
    last_risk_time = np.searchsorted(
        prepared.times,
        sample.censoring_time,
        side="right",
    ) - 1

    time_mass = increment * prepared.times
    cumulative_time_mass = np.cumsum(time_mass)
    if model is ModelKind.COMMON_BASELINE:
        cumulative_center_time = np.cumsum(
            centers * time_mass[:, np.newaxis],
            axis=0,
        )
    else:
        cumulative_center_time = np.cumsum(
            centers * time_mass[:, np.newaxis, np.newaxis],
            axis=0,
        )
    subject_time_mass = _prefix_at_subject_times(
        cumulative_time_mass,
        last_risk_time,
    )
    subject_center_time = _subject_center_prefix(
        cumulative_center_time,
        last_risk_time,
        sample.cluster_id,
        model,
    )
    uncorrected_subject_influence = (
        -prepared.covariates
        * (additive_rate * subject_time_mass)[:, np.newaxis]
        + additive_rate[:, np.newaxis] * subject_center_time
    )

    if model is ModelKind.COMMON_BASELINE:
        assert baseline is not None
        baseline_mass = increment * baseline.monotone_values
        cumulative_baseline_mass = np.cumsum(baseline_mass)
        cumulative_center_baseline = np.cumsum(
            centers * baseline_mass[:, np.newaxis],
            axis=0,
        )
        subject_baseline_mass = _prefix_at_subject_times(
            cumulative_baseline_mass,
            last_risk_time,
        )
        subject_center_baseline = _prefix_at_subject_times(
            cumulative_center_baseline,
            last_risk_time,
        )
        uncorrected_subject_influence += (
            -prepared.covariates
            * (multiplicative_weight * subject_baseline_mass)[:, np.newaxis]
            + multiplicative_weight[:, np.newaxis] * subject_center_baseline
        )

    cumulative_rho = np.cumsum(rho * increment[:, np.newaxis], axis=0)
    observation_correction_subject = -_prefix_at_subject_times(
        cumulative_rho, last_risk_time
    )

    observation_subjects = sample.observation_subject
    observation_time_index = prepared.time_index_for_observation
    if model is ModelKind.COMMON_BASELINE:
        observation_centers = centers[observation_time_index]
    else:
        observation_centers = centers[
            observation_time_index,
            sample.cluster_id[observation_subjects],
        ]
    observed_contributions = (
        (prepared.covariates[observation_subjects] - observation_centers)
        * sample.panel_count[:, np.newaxis]
    )
    np.add.at(
        uncorrected_subject_influence,
        observation_subjects,
        observed_contributions,
    )
    np.add.at(
        observation_correction_subject,
        observation_subjects,
        rho[observation_time_index],
    )
    subject_influence = (
        uncorrected_subject_influence - observation_correction_subject
    )

    cluster_influence = np.zeros((prepared.n_clusters, 2), dtype=np.float64)
    np.add.at(cluster_influence, sample.cluster_id, subject_influence)
    uncorrected_cluster_influence = np.zeros_like(cluster_influence)
    np.add.at(
        uncorrected_cluster_influence,
        sample.cluster_id,
        uncorrected_subject_influence,
    )
    observation_correction_cluster = np.zeros_like(cluster_influence)
    np.add.at(
        observation_correction_cluster,
        sample.cluster_id,
        observation_correction_subject,
    )
    return (
        cluster_influence,
        subject_influence,
        uncorrected_cluster_influence,
        uncorrected_subject_influence,
        observation_correction_cluster,
        observation_correction_subject,
    )


def _prefix_at_subject_times(
    cumulative: FloatArray,
    last_time_index: IntArray,
) -> FloatArray:
    result_shape = (last_time_index.size, *cumulative.shape[1:])
    result = np.zeros(result_shape, dtype=np.float64)
    valid = last_time_index >= 0
    result[valid] = cumulative[last_time_index[valid]]
    return result


def _subject_center_prefix(
    cumulative: FloatArray,
    last_time_index: IntArray,
    cluster_id: IntArray,
    model: ModelKind,
) -> FloatArray:
    if model is ModelKind.COMMON_BASELINE:
        return _prefix_at_subject_times(cumulative, last_time_index)
    result = np.zeros((last_time_index.size, 2), dtype=np.float64)
    valid = last_time_index >= 0
    result[valid] = cumulative[
        last_time_index[valid],
        cluster_id[valid],
    ]
    return result


def _standard_errors(covariance: FloatArray) -> FloatArray:
    diagonal = np.diag(covariance)
    result = np.full(diagonal.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(diagonal) & (diagonal >= -1e-12)
    result[valid] = np.sqrt(np.maximum(diagonal[valid], 0.0))
    return result


def _parameter_values_match(left: float, right: float) -> bool:
    """Apply the shared tolerance for DGM restriction compatibility."""

    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


def _optional_parameter_values_match(
    left: float | None,
    right: float | None,
) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return _parameter_values_match(left, right)


def _validated_identification_status(
    sample: PanelCountSample,
    fitted_model: ModelKind,
    options: FitOptions,
    preflight: IdentificationPreflightResult | None,
) -> PopulationIdentificationStatus:
    """Validate that preflight evidence belongs to this exact fitted problem."""

    if preflight is None:
        return PopulationIdentificationStatus.PENDING
    if preflight.scenario_config != sample.config:
        raise ValueError(
            "identification preflight scenario config does not match the sample"
        )
    if preflight.scenario_id != sample.config.scenario_id:
        raise ValueError(
            "identification preflight scenario_id does not match the sample"
        )
    if preflight.fitted_model is not fitted_model:
        raise ValueError(
            "identification preflight fitted model does not match the requested model"
        )
    for name, fitted_value, certified_value in (
        ("beta", options.fixed_beta, preflight.fixed_beta),
        ("gamma", options.fixed_gamma, preflight.fixed_gamma),
    ):
        if not _optional_parameter_values_match(fitted_value, certified_value):
            raise ValueError(
                f"identification preflight fixed {name} does not match FitOptions"
            )
    return PopulationIdentificationStatus(preflight.status)


def _mean_validity_diagnostics(
    prepared: _PreparedData,
    theta: FloatArray,
    baseline: BaselineEstimate | None,
) -> tuple[int | None, float | None]:
    if baseline is None:
        return None, None
    beta, gamma = theta
    additive_rate = beta * prepared.additive_covariate
    interval_endpoints = np.concatenate(
        (
            np.array([0.0], dtype=np.float64),
            prepared.times,
            np.array([prepared.sample.config.tau], dtype=np.float64),
        )
    )
    interval_lengths = np.diff(interval_endpoints)
    positive_intervals = interval_lengths > 0
    between_jump_changes = (
        additive_rate[:, np.newaxis]
        * interval_lengths[positive_intervals][np.newaxis, :]
    )

    multiplicative_weight = np.exp(
        gamma * prepared.multiplicative_covariate
    )
    baseline_jumps = np.diff(
        np.concatenate(
            (np.array([0.0], dtype=np.float64), baseline.monotone_values)
        )
    )
    jump_changes = (
        multiplicative_weight[:, np.newaxis]
        * baseline_jumps[np.newaxis, :]
    )
    all_changes = np.concatenate((between_jump_changes, jump_changes), axis=1)
    return int(np.count_nonzero(all_changes < -1e-10)), float(all_changes.min())


def _assess_theory_scope(
    sample: PanelCountSample,
    fitted_model: ModelKind,
    options: FitOptions,
    identified: bool,
    population_identification_status: PopulationIdentificationStatus,
) -> TheoryScope:
    generated_model = sample.config.model
    baseline_compatible = not (
        fitted_model is ModelKind.COMMON_BASELINE
        and generated_model is ModelKind.CLUSTER_SPECIFIC_BASELINE
    )
    beta_restriction_compatible = bool(
        options.fixed_beta is None
        or _parameter_values_match(options.fixed_beta, sample.config.beta)
    )
    gamma_restriction_compatible = bool(
        options.fixed_gamma is None
        or _parameter_values_match(options.fixed_gamma, sample.config.gamma)
    )
    restriction_compatible = (
        beta_restriction_compatible and gamma_restriction_compatible
    )
    model_compatible = baseline_compatible and restriction_compatible
    bounded_covariates = (
        sample.config.covariates is not CovariateDesign.FOLDED_NORMAL_BINARY
    )
    strict_mean_validity = sample.config.enforce_strict_mean_validity
    population_identification_supported = (
        population_identification_status
        is PopulationIdentificationStatus.NUMERICALLY_SUPPORTED
    )
    regression_scope = (
        model_compatible
        and bounded_covariates
        and strict_mean_validity
        and identified
        and population_identification_supported
    )
    fixed_grid = (
        sample.config.observation_scheme is ObservationScheme.FIXED_GRID
    )
    step_baseline = sample.config.baseline_target_is_step
    baseline_gridpoint_scope = (
        regression_scope and fixed_grid
        if fitted_model is ModelKind.COMMON_BASELINE
        else None
    )
    baseline_uniform_scope = (
        bool(baseline_gridpoint_scope and step_baseline)
        if fitted_model is ModelKind.COMMON_BASELINE
        else None
    )
    sandwich_scope = regression_scope and (
        fitted_model is ModelKind.CLUSTER_SPECIFIC_BASELINE
        or fixed_grid
    )

    notes: list[str] = []
    if not baseline_compatible:
        notes.append(
            "the fitted common-baseline model is deliberately misspecified for "
            "cluster-specific-baseline data"
        )
    if not restriction_compatible:
        notes.append(
            "a fixed regression parameter does not equal its data-generating value"
        )
    if not bounded_covariates:
        notes.append(
            "the folded-normal covariate is outside the paper's uniformly bounded "
            "covariate condition"
        )
    if not strict_mean_validity:
        notes.append(
            "the scenario is a boundary sensitivity outside strict mean validity"
        )
    if population_identification_status is PopulationIdentificationStatus.PENDING:
        notes.append(
            "the DGM-level population identification preflight is pending; "
            "theory-scope labels remain false"
        )
    elif population_identification_status is PopulationIdentificationStatus.FAILED:
        notes.append(
            "the DGM-level population identification preflight failed"
        )
    if (
        fitted_model is ModelKind.COMMON_BASELINE
        and model_compatible
        and fixed_grid
        and not step_baseline
    ):
        notes.append(
            "the continuous baseline supports fixed-grid grid-point recovery and the "
            "feasible sandwich conditionally, but not uniform curve consistency"
        )
    if not identified:
        notes.append("the fitted sensitivity matrix does not establish identification")
    if (
        fitted_model is ModelKind.COMMON_BASELINE
        and sample.config.observation_scheme is ObservationScheme.RANDOM_PANEL
    ):
        notes.append(
            "Model I random-panel baseline and feasible sandwich consistency are "
            "not proved by the paper"
        )
    return TheoryScope(
        baseline_structure_compatible=baseline_compatible,
        parameter_restriction_compatible=restriction_compatible,
        model_specification_compatible=model_compatible,
        bounded_covariate_condition=bounded_covariates,
        strict_mean_validity_condition=strict_mean_validity,
        fixed_grid_condition=fixed_grid,
        step_baseline_condition=step_baseline,
        population_identification_status=population_identification_status,
        regression_asymptotics_within_scope=regression_scope,
        baseline_gridpoint_consistency_within_scope=baseline_gridpoint_scope,
        baseline_uniform_curve_consistency_within_scope=baseline_uniform_scope,
        sandwich_consistency_within_scope=sandwich_scope,
        notes=tuple(notes),
    )
