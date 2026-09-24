"""Fixed-anchor AIPW estimators for informative scheduled attendance.

This module implements the finite-dimensional stacked systems in the paper.  It is
deliberately separate from :mod:`panel_count_sim.estimators.benchmark`: the benchmark
observation-process score and the fixed-anchor AIPW score have different data regimes,
nuisances, Jacobians, and sandwich estimators.

The implementation currently supports the simulation design with one additive and one
multiplicative covariate.  The cluster is always the independent unit.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import expit, logit

from ..config import ModelKind, ObservationScheme
from ..dgm import PanelCountSample, fixed_observation_grid


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
_PARAMETER_NAMES = ("beta", "gamma")


@dataclass(frozen=True, slots=True)
class AIPWOptions:
    """Numerical controls for the low-dimensional stacked estimator."""

    initial_beta: float = 0.0
    initial_gamma: float = 0.0
    beta_bound: float = 5.0
    gamma_bound: float = 3.0
    nuisance_bound: float = 20.0
    propensity_coefficient_bound: float = 8.0
    minimum_working_probability: float = 1e-3
    maximum_covariate_absolute_value: float = 5.0
    max_function_evaluations: int = 2_000
    optimizer_x_tolerance: float = 1e-11
    optimizer_f_tolerance: float = 1e-11
    optimizer_g_tolerance: float = 1e-11
    optimizer_jacobian_scheme: str = "3-point"
    optimizer_parameter_scaling: str = "jac"
    full_jacobian_relative_step: float = 2e-5
    score_tolerance: float = 1e-7
    jacobian_condition_limit: float = 1e10

    def validate(self) -> None:
        finite_values = (
            self.initial_beta,
            self.initial_gamma,
            self.beta_bound,
            self.gamma_bound,
            self.nuisance_bound,
            self.propensity_coefficient_bound,
            self.minimum_working_probability,
            self.maximum_covariate_absolute_value,
            self.optimizer_x_tolerance,
            self.optimizer_f_tolerance,
            self.optimizer_g_tolerance,
            self.full_jacobian_relative_step,
            self.score_tolerance,
            self.jacobian_condition_limit,
        )
        if not all(isfinite(value) for value in finite_values):
            raise ValueError("AIPW options must be finite")
        if min(
            self.beta_bound,
            self.gamma_bound,
            self.nuisance_bound,
            self.propensity_coefficient_bound,
            self.maximum_covariate_absolute_value,
            self.optimizer_x_tolerance,
            self.optimizer_f_tolerance,
            self.optimizer_g_tolerance,
            self.full_jacobian_relative_step,
            self.score_tolerance,
        ) <= 0:
            raise ValueError("AIPW bounds and tolerances must be positive")
        if not 0 < self.minimum_working_probability < 0.5:
            raise ValueError("minimum_working_probability must lie in (0, 0.5)")
        if self.max_function_evaluations <= 0:
            raise ValueError("max_function_evaluations must be positive")
        if self.optimizer_jacobian_scheme not in {"2-point", "3-point"}:
            raise ValueError("unsupported optimizer_jacobian_scheme")
        if self.optimizer_parameter_scaling != "jac":
            raise ValueError("AIPW currently requires Jacobian parameter scaling")
        if self.jacobian_condition_limit <= 1:
            raise ValueError("jacobian_condition_limit must exceed one")
        if abs(self.initial_beta) > self.beta_bound:
            raise ValueError("initial_beta lies outside beta_bound")
        if abs(self.initial_gamma) > self.gamma_bound:
            raise ValueError("initial_gamma lies outside gamma_bound")


@dataclass(frozen=True, slots=True)
class AIPWDiagnostics:
    """Convergence and theorem-facing numerical diagnostics."""

    solver_converged: bool
    identified: bool
    working_positivity_satisfied: bool
    variance_available: bool
    message: str
    function_evaluations: int
    jacobian_evaluations: int | None
    score_infinity_norm: float
    jacobian_condition_number: float
    minimum_working_probability: float
    maximum_working_probability: float

    @property
    def success(self) -> bool:
        return (
            self.solver_converged
            and self.identified
            and self.working_positivity_satisfied
            and self.variance_available
        )


@dataclass(frozen=True, slots=True)
class AIPWResult:
    """AIPW regression fit and the theta-projected full-stack sandwich."""

    model: ModelKind
    method_name: str
    parameter_names: tuple[str, str]
    estimate: FloatArray
    stacked_estimate: FloatArray
    score: FloatArray
    covariance: FloatArray
    standard_error: FloatArray
    jacobian: FloatArray
    raw_meat: FloatArray
    projected_cluster_influence: FloatArray
    unprofiled_theta_covariance: FloatArray
    unprofiled_theta_standard_error: FloatArray
    cluster_stack: FloatArray
    baseline: AIPWBaselineEstimate | None
    diagnostics: AIPWDiagnostics

    @property
    def beta(self) -> float:
        return float(self.estimate[0])

    @property
    def gamma(self) -> float:
        return float(self.estimate[1])


@dataclass(frozen=True, slots=True)
class AIPWBaselineEstimate:
    """Model-I cumulative baseline on the realized common visit grid."""

    times: FloatArray
    raw_values: FloatArray
    monotone_values: FloatArray
    denominators: FloatArray


@dataclass(frozen=True, slots=True)
class _AIPWData:
    sample: PanelCountSample
    grid: FloatArray
    time_deltas: FloatArray
    normalized_time: FloatArray
    attendance: BoolArray
    increments: FloatArray
    anchor_count: FloatArray
    anchor_scaled: FloatArray
    additive_covariate: FloatArray
    multiplicative_covariate: FloatArray
    covariates: FloatArray
    cluster_subjects: tuple[IntArray, ...]
    pair_indices: tuple[tuple[int, int, int], ...]
    pair_left: IntArray
    pair_right: IntArray
    pair_cluster: IntArray
    pair_covariate_difference: FloatArray
    pair_propensity_feature_index: IntArray
    individual_propensity_features: FloatArray

    @property
    def n_clusters(self) -> int:
        return self.sample.config.n_clusters

    @property
    def n_later_visits(self) -> int:
        return self.grid.size - 1


def fit_aipw(
    sample: PanelCountSample,
    model: ModelKind | str | None = None,
    *,
    options: AIPWOptions | None = None,
) -> AIPWResult:
    """Fit AIPW-I or AIPW-II to a theory-conforming fixed-anchor sample."""

    controls = AIPWOptions() if options is None else options
    controls.validate()
    selected_model = sample.config.model if model is None else ModelKind(model)
    data = _prepare_aipw_data(sample, controls)
    return fit_aipw_prepared(data, selected_model, options=controls)


def fit_aipw_prepared(
    data: _AIPWData,
    model: ModelKind | str,
    *,
    options: AIPWOptions,
    initial_override: FloatArray | None = None,
) -> AIPWResult:
    """Fit AIPW to already validated data without repeating preparation."""

    controls = options
    controls.validate()
    selected_model = ModelKind(model)
    initial, lower, upper = _initial_stack(data, selected_model, controls)
    if initial_override is not None:
        candidate = np.asarray(initial_override, dtype=np.float64)
        if candidate.shape != initial.shape:
            raise ValueError("AIPW initial_override has the wrong dimension")
        if np.any(candidate <= lower) or np.any(candidate >= upper):
            raise ValueError("AIPW initial_override must be strictly interior")
        initial = candidate.copy()

    def objective(parameters: FloatArray) -> FloatArray:
        cluster_stack, _, _ = _cluster_stack(data, parameters, selected_model)
        return cluster_stack.sum(axis=0) / data.n_clusters

    solution = least_squares(
        objective,
        initial,
        bounds=(lower, upper),
        jac=controls.optimizer_jacobian_scheme,
        xtol=controls.optimizer_x_tolerance,
        ftol=controls.optimizer_f_tolerance,
        gtol=controls.optimizer_g_tolerance,
        max_nfev=controls.max_function_evaluations,
        x_scale=controls.optimizer_parameter_scaling,
    )
    stacked_estimate = np.asarray(solution.x, dtype=np.float64)
    cluster_stack, minimum_probability, maximum_probability = _cluster_stack(
        data, stacked_estimate, selected_model
    )
    normalized_score = cluster_stack.sum(axis=0) / data.n_clusters
    score_norm = float(np.linalg.norm(normalized_score, ord=np.inf))
    solver_converged = bool(
        solution.success and score_norm <= controls.score_tolerance
    )

    jacobian = np.asarray(solution.jac, dtype=np.float64)
    condition_number = float(np.linalg.cond(jacobian))
    identified = bool(
        np.linalg.matrix_rank(jacobian) == jacobian.shape[0]
        and np.isfinite(condition_number)
        and condition_number <= controls.jacobian_condition_limit
    )
    positivity = bool(
        minimum_probability >= controls.minimum_working_probability
        and maximum_probability <= 1 - controls.minimum_working_probability
    )
    variance_available = solver_converged and identified and positivity

    raw_meat = cluster_stack.T @ cluster_stack / data.n_clusters
    covariance = np.full((2, 2), np.nan, dtype=np.float64)
    projected_influence = np.full(
        (data.n_clusters, 2), np.nan, dtype=np.float64
    )
    unprofiled_covariance = np.full((2, 2), np.nan, dtype=np.float64)
    if variance_available:
        inverse_jacobian = np.linalg.inv(jacobian)
        theta_projection = inverse_jacobian[:2, :]
        covariance = (
            theta_projection @ raw_meat @ theta_projection.T / data.n_clusters
        )
        projected_influence = -cluster_stack @ theta_projection.T
        theta_jacobian = jacobian[:2, :2]
        if np.linalg.matrix_rank(theta_jacobian) == 2:
            theta_inverse = np.linalg.inv(theta_jacobian)
            theta_meat = raw_meat[:2, :2]
            unprofiled_covariance = (
                theta_inverse @ theta_meat @ theta_inverse.T
                / data.n_clusters
            )

    baseline = (
        _model_i_baseline(data, stacked_estimate)
        if selected_model is ModelKind.COMMON_BASELINE and solver_converged
        else None
    )

    messages = [str(solution.message)]
    if score_norm > controls.score_tolerance:
        messages.append(
            f"normalized score infinity norm {score_norm:.3g} exceeds tolerance"
        )
    if not identified:
        messages.append(
            "stacked Jacobian is singular or ill-conditioned "
            f"({condition_number:.3g})"
        )
    if not positivity:
        messages.append(
            "fitted working probabilities leave the frozen positivity interval"
        )
    diagnostics = AIPWDiagnostics(
        solver_converged=solver_converged,
        identified=identified,
        working_positivity_satisfied=positivity,
        variance_available=variance_available,
        message="; ".join(messages),
        function_evaluations=int(solution.nfev),
        jacobian_evaluations=(
            None if solution.njev is None else int(solution.njev)
        ),
        score_infinity_norm=score_norm,
        jacobian_condition_number=condition_number,
        minimum_working_probability=minimum_probability,
        maximum_working_probability=maximum_probability,
    )
    return AIPWResult(
        model=selected_model,
        method_name=(
            "AIPW-I"
            if selected_model is ModelKind.COMMON_BASELINE
            else "AIPW-II"
        ),
        parameter_names=_PARAMETER_NAMES,
        estimate=stacked_estimate[:2].copy(),
        stacked_estimate=stacked_estimate,
        score=cluster_stack.sum(axis=0),
        covariance=covariance,
        standard_error=_standard_errors(covariance),
        jacobian=jacobian,
        raw_meat=raw_meat,
        projected_cluster_influence=projected_influence,
        unprofiled_theta_covariance=unprofiled_covariance,
        unprofiled_theta_standard_error=_standard_errors(unprofiled_covariance),
        cluster_stack=cluster_stack,
        baseline=baseline,
        diagnostics=diagnostics,
    )


def _model_i_baseline(
    data: _AIPWData,
    parameters: FloatArray,
) -> AIPWBaselineEstimate:
    """Recover the common cumulative baseline from AIPW increments.

    The fully observed anchor identifies the first grid value.  Each later outcome
    is the cumulative count increment from that common anchor, exactly as in the
    Model-I regression score.  The running maximum enforces the monotonicity
    restriction on the cumulative baseline.
    """

    n_visits = data.n_later_visits
    center_stop = 2 + 2 * n_visits
    alpha_stop = center_stop + 2 * n_visits
    beta, gamma = parameters[:2]
    alpha = parameters[center_stop:alpha_stop].reshape(n_visits, 2)
    zeta = parameters[alpha_stop:]
    h = np.exp(gamma * data.multiplicative_covariate)
    probabilities = expit(data.individual_propensity_features @ zeta)

    raw = np.empty(data.grid.size, dtype=np.float64)
    denominator = float(np.sum(h))
    denominators = np.full(data.grid.size, denominator, dtype=np.float64)
    raw[0] = np.sum(
        data.anchor_count - beta * data.additive_covariate * data.grid[0]
    ) / denominator
    for visit, d_r in enumerate(data.time_deltas):
        basis = np.column_stack(
            (np.ones(data.anchor_scaled.size), data.anchor_scaled)
        )
        q = (
            beta * data.additive_covariate * d_r
            + h * (basis @ alpha[visit])
        )
        attended = data.attendance[:, visit].astype(np.float64)
        augmented = q + attended / probabilities[:, visit] * (
            data.increments[:, visit] - q
        )
        baseline_increment = np.sum(
            augmented - beta * data.additive_covariate * d_r
        ) / denominator
        raw[visit + 1] = raw[0] + baseline_increment

    monotone = np.maximum.accumulate(np.maximum(raw, 0.0))
    return AIPWBaselineEstimate(
        times=data.grid.copy(),
        raw_values=raw,
        monotone_values=monotone,
        denominators=denominators,
    )


def _prepare_aipw_data(
    sample: PanelCountSample,
    options: AIPWOptions,
) -> _AIPWData:
    sample.validate()
    if sample.config.observation_scheme is not ObservationScheme.FIXED_GRID:
        raise ValueError("AIPW requires a common fixed candidate grid")
    if not np.allclose(sample.censoring_time, sample.config.tau):
        raise ValueError("AIPW v1 requires full eligibility and no dropout")
    if max(
        float(np.max(np.abs(sample.additive_covariate))),
        float(np.max(np.abs(sample.multiplicative_covariate))),
    ) > options.maximum_covariate_absolute_value:
        raise ValueError("AIPW covariates exceed the prespecified bounded support")

    grid = fixed_observation_grid(sample.config)
    n_subjects = sample.n_subjects
    n_grid = grid.size
    observed = np.zeros((n_subjects, n_grid), dtype=np.bool_)
    counts = np.full((n_subjects, n_grid), np.nan, dtype=np.float64)
    for subject in range(n_subjects):
        subject_slice = sample.subject_slice(subject)
        for time, count in zip(
            sample.visit_time[subject_slice],
            sample.panel_count[subject_slice],
            strict=True,
        ):
            matches = np.flatnonzero(np.isclose(grid, time, rtol=0.0, atol=1e-10))
            if matches.size != 1:
                raise ValueError("every AIPW observation must match one grid point")
            position = int(matches[0])
            observed[subject, position] = True
            counts[subject, position] = float(count)
    if not np.all(observed[:, 0]):
        raise ValueError("AIPW requires a fully observed first-visit anchor")

    anchor = counts[:, 0].copy()
    attendance = observed[:, 1:].copy()
    increments = np.zeros(attendance.shape, dtype=np.float64)
    increments[attendance] = (
        counts[:, 1:] - anchor[:, np.newaxis]
    )[attendance]
    if np.any(increments[attendance] < 0):
        raise ValueError("observed cumulative counts cannot fall below the anchor")

    cluster_subjects = tuple(
        np.flatnonzero(sample.cluster_id == cluster).astype(np.int64)
        for cluster in range(sample.config.n_clusters)
    )
    if any(subjects.size == 0 for subjects in cluster_subjects):
        raise ValueError("every configured center must contain a subject")
    pairs: list[tuple[int, int, int]] = []
    for cluster, subjects in enumerate(cluster_subjects):
        for left_position in range(subjects.size):
            for right_position in range(left_position + 1, subjects.size):
                pairs.append(
                    (
                        int(subjects[left_position]),
                        int(subjects[right_position]),
                        cluster,
                    )
                )

    pair_left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
    pair_right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
    pair_cluster = np.asarray([pair[2] for pair in pairs], dtype=np.int64)

    additive = np.asarray(sample.additive_covariate, dtype=np.float64)
    multiplicative = np.asarray(
        sample.multiplicative_covariate, dtype=np.float64
    )
    anchor_scaled = anchor / (1.0 + anchor)
    time_deltas = grid[1:] - grid[0]
    normalized_time = time_deltas / sample.config.tau
    # A saturated visit-by-anchor-state basis keeps the working propensity
    # finite-dimensional and makes the constructive informative-attendance DGM
    # exactly representable without embedding unknown true coefficients in a
    # design offset.  There is no additional intercept, so the columns are not
    # linearly dependent.
    anchor_positive = anchor > 0
    individual_features = np.zeros(
        (n_subjects, n_grid - 1, 2 * (n_grid - 1)), dtype=np.float64
    )
    for visit in range(n_grid - 1):
        state = anchor_positive.astype(np.int64)
        individual_features[
            np.arange(n_subjects), visit, 2 * visit + state
        ] = 1.0
    pair_anchor_state = (
        anchor_positive[pair_left].astype(np.int64)
        + anchor_positive[pair_right].astype(np.int64)
    )
    pair_feature_index = (
        3 * np.arange(n_grid - 1, dtype=np.int64)[None, :]
        + pair_anchor_state[:, None]
    )
    return _AIPWData(
        sample=sample,
        grid=grid,
        time_deltas=time_deltas,
        normalized_time=normalized_time,
        attendance=attendance,
        increments=increments,
        anchor_count=anchor,
        anchor_scaled=anchor_scaled,
        additive_covariate=additive,
        multiplicative_covariate=multiplicative,
        covariates=np.column_stack((additive, multiplicative)),
        cluster_subjects=cluster_subjects,
        pair_indices=tuple(pairs),
        pair_left=pair_left,
        pair_right=pair_right,
        pair_cluster=pair_cluster,
        pair_covariate_difference=(
            np.column_stack((additive, multiplicative))[pair_left]
            - np.column_stack((additive, multiplicative))[pair_right]
        ),
        pair_propensity_feature_index=pair_feature_index,
        individual_propensity_features=individual_features,
    )


def _initial_stack(
    data: _AIPWData,
    model: ModelKind,
    options: AIPWOptions,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    theta = np.array(
        [options.initial_beta, options.initial_gamma], dtype=np.float64
    )
    n_visits = data.n_later_visits
    alpha = np.zeros(2 * n_visits, dtype=np.float64)
    if model is ModelKind.COMMON_BASELINE:
        h = np.exp(theta[1] * data.multiplicative_covariate)
        center = np.sum(h[:, None] * data.covariates, axis=0) / np.sum(h)
        centers = np.tile(center, (n_visits, 1)).ravel()
        zeta = _initial_binary_regression(
            data.individual_propensity_features.reshape(
                -1, data.individual_propensity_features.shape[-1]
            ),
            data.attendance.ravel().astype(np.float64),
        )
        initial = np.concatenate((theta, centers, alpha, zeta))
        lower = np.concatenate(
            (
                [-options.beta_bound, -options.gamma_bound],
                np.full(2 * n_visits, -options.nuisance_bound),
                np.full(2 * n_visits, -options.nuisance_bound),
                np.full(zeta.size, -options.propensity_coefficient_bound),
            )
        )
        upper = -lower
        return initial, lower, upper

    joint_values = (
        data.attendance[data.pair_left]
        & data.attendance[data.pair_right]
    ).astype(np.float64)
    feature_index = data.pair_propensity_feature_index.ravel()
    pair_features = np.eye(3 * n_visits, dtype=np.float64)[feature_index]
    zeta = _initial_binary_regression(
        pair_features, joint_values.ravel()
    )
    initial = np.concatenate((theta, alpha, zeta))
    lower = np.concatenate(
        (
            [-options.beta_bound, -options.gamma_bound],
            np.full(2 * n_visits, -options.nuisance_bound),
            np.full(zeta.size, -options.propensity_coefficient_bound),
        )
    )
    upper = -lower
    return initial, lower, upper


def _cluster_stack(
    data: _AIPWData,
    parameters: FloatArray,
    model: ModelKind,
) -> tuple[FloatArray, float, float]:
    if model is ModelKind.COMMON_BASELINE:
        return _model_i_stack(data, parameters)
    return _model_ii_stack(data, parameters)


def _model_i_stack(
    data: _AIPWData,
    parameters: FloatArray,
) -> tuple[FloatArray, float, float]:
    """Return the Model-I stack using subject/visit array operations.

    This is algebraically identical to the original cluster--visit--subject loop.
    The optimizer evaluates this function hundreds of times for its numerical
    Jacobian, so keeping those operations in NumPy is an exact computational
    acceleration rather than a change of estimator or numerical tolerance.
    """

    n_visits = data.n_later_visits
    center_stop = 2 + 2 * n_visits
    alpha_stop = center_stop + 2 * n_visits
    beta, gamma = parameters[:2]
    centers = parameters[2:center_stop].reshape(n_visits, 2)
    alpha = parameters[center_stop:alpha_stop].reshape(n_visits, 2)
    zeta = parameters[alpha_stop:]
    dimension = parameters.size
    result = np.zeros((data.n_clusters, dimension), dtype=np.float64)

    h = np.exp(gamma * data.multiplicative_covariate)
    probabilities = expit(data.individual_propensity_features @ zeta)
    centered = data.covariates[:, None, :] - centers[None, :, :]
    basis = np.column_stack(
        (np.ones(data.anchor_scaled.size), data.anchor_scaled)
    )
    r_q = h[:, None] * basis
    q = (
        beta
        * data.additive_covariate[:, None]
        * data.time_deltas[None, :]
        + np.einsum("nd,vd->nv", r_q, alpha, optimize=True)
    )
    attended = data.attendance.astype(np.float64)
    augmented = q + attended / probabilities * (data.increments - q)
    additive_component = (
        beta
        * data.additive_covariate[:, None]
        * data.time_deltas[None, :]
    )
    main_by_subject = np.sum(
        centered * (augmented - additive_component)[:, :, None], axis=1
    )
    center_by_subject = h[:, None, None] * centered
    outcome_by_subject = (
        attended[:, :, None]
        * r_q[:, None, :]
        * (data.increments - q)[:, :, None]
    )
    propensity_by_subject = np.sum(
        data.individual_propensity_features
        * (attended - probabilities)[:, :, None],
        axis=1,
    )
    cluster = data.sample.cluster_id
    np.add.at(result[:, :2], cluster, main_by_subject)
    np.add.at(
        result[:, 2:center_stop],
        cluster,
        center_by_subject.reshape(center_by_subject.shape[0], -1),
    )
    np.add.at(
        result[:, center_stop:alpha_stop],
        cluster,
        outcome_by_subject.reshape(outcome_by_subject.shape[0], -1),
    )
    np.add.at(result[:, alpha_stop:], cluster, propensity_by_subject)
    return result, float(probabilities.min()), float(probabilities.max())


def _model_ii_stack(
    data: _AIPWData,
    parameters: FloatArray,
) -> tuple[FloatArray, float, float]:
    n_visits = data.n_later_visits
    alpha_stop = 2 + 2 * n_visits
    beta, gamma = parameters[:2]
    alpha = parameters[2:alpha_stop]
    zeta = parameters[alpha_stop:]
    result = np.zeros((data.n_clusters, parameters.size), dtype=np.float64)
    a_pair, anchor_contrast, phi, joint_attendance = _model_ii_pair_arrays(
        data, beta, gamma
    )
    alpha_by_visit = alpha.reshape(n_visits, 2)
    regression_scalar = (
        alpha_by_visit[None, :, 0]
        + anchor_contrast[:, None] * alpha_by_visit[None, :, 1]
    )
    regression = a_pair[:, None, :] * regression_scalar[:, :, None]
    probability = expit(zeta[data.pair_propensity_feature_index])
    augmented = regression + joint_attendance[:, :, None] / probability[:, :, None] * (
        phi - regression
    )
    np.add.at(result[:, :2], data.pair_cluster, augmented.sum(axis=1))

    residual_dot = np.einsum(
        "pvd,pd->pv", phi - regression, a_pair, optimize=True
    )
    observed_residual_dot = joint_attendance * residual_dot
    for visit in range(n_visits):
        np.add.at(
            result[:, 2 + 2 * visit],
            data.pair_cluster,
            observed_residual_dot[:, visit],
        )
        np.add.at(
            result[:, 3 + 2 * visit],
            data.pair_cluster,
            observed_residual_dot[:, visit] * anchor_contrast,
        )
    np.add.at(
        result,
        (
            data.pair_cluster[:, None],
            alpha_stop + data.pair_propensity_feature_index,
        ),
        joint_attendance - probability,
    )
    return result, float(probability.min()), float(probability.max())


def _model_ii_pair_arrays(
    data: _AIPWData,
    beta: float,
    gamma: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return vectorized pair coefficients, contrasts, scores, and attendance."""

    h = np.exp(gamma * data.multiplicative_covariate)
    cluster_h = np.bincount(
        data.sample.cluster_id,
        weights=h,
        minlength=data.n_clusters,
    )
    a_pair = (
        h[data.pair_left]
        * h[data.pair_right]
        / cluster_h[data.pair_cluster]
    )[:, None] * data.pair_covariate_difference
    anchor_residual = (
        data.anchor_count - beta * data.additive_covariate * data.grid[0]
    ) / h
    anchor_contrast = (
        anchor_residual[data.pair_left] - anchor_residual[data.pair_right]
    )
    scaled_increment_residual = (
        data.increments
        - beta * data.additive_covariate[:, None] * data.time_deltas[None, :]
    ) / h[:, None]
    increment_contrast = (
        scaled_increment_residual[data.pair_left]
        - scaled_increment_residual[data.pair_right]
    )
    phi = a_pair[:, None, :] * increment_contrast[:, :, None]
    joint_attendance = (
        data.attendance[data.pair_left]
        & data.attendance[data.pair_right]
    ).astype(np.float64)
    return a_pair, anchor_contrast, phi, joint_attendance


def _model_ii_theta_by_visit(
    data: _AIPWData,
    parameters: FloatArray,
) -> FloatArray:
    """Return cluster-by-visit AIPW-II theta-score contributions."""

    n_visits = data.n_later_visits
    alpha_stop = 2 + 2 * n_visits
    beta, gamma = parameters[:2]
    alpha = parameters[2:alpha_stop].reshape(n_visits, 2)
    zeta = parameters[alpha_stop:]
    a_pair, anchor_contrast, phi, joint = _model_ii_pair_arrays(
        data, float(beta), float(gamma)
    )
    regression_scalar = (
        alpha[None, :, 0] + anchor_contrast[:, None] * alpha[None, :, 1]
    )
    regression = a_pair[:, None, :] * regression_scalar[:, :, None]
    probability = expit(zeta[data.pair_propensity_feature_index])
    augmented = regression + joint[:, :, None] / probability[:, :, None] * (
        phi - regression
    )
    result = np.zeros((data.n_clusters, n_visits, 2), dtype=np.float64)
    for visit in range(n_visits):
        np.add.at(
            result[:, visit, :], data.pair_cluster, augmented[:, visit, :]
        )
    return result


def _pair_propensity_features(
    data: _AIPWData,
    left: int,
    right: int,
    visit: int,
) -> FloatArray:
    features = np.zeros(3 * data.n_later_visits, dtype=np.float64)
    anchor_state = int(data.anchor_count[left] > 0) + int(
        data.anchor_count[right] > 0
    )
    features[3 * visit + anchor_state] = 1.0
    return features


def _initial_binary_regression(
    features: FloatArray,
    response: FloatArray,
) -> FloatArray:
    """Return smoothed logits for a one-hot working propensity basis."""

    if features.ndim != 2 or response.shape != (features.shape[0],):
        raise ValueError("binary-regression initialization has incompatible shapes")
    if not np.allclose(features.sum(axis=1), 1.0):
        raise ValueError("working propensity features must be one-hot")
    successes = features.T @ response
    totals = features.sum(axis=0)
    probability = (successes + 0.5) / (totals + 1.0)
    return np.asarray(logit(probability), dtype=np.float64)


def model_ii_full_pair_score(
    sample: PanelCountSample,
    theta: FloatArray,
) -> FloatArray:
    """Return the full-data pair score for algebraic unit tests.

    The sample must contain every grid visit.  This helper is not an estimator.
    """

    options = AIPWOptions(minimum_working_probability=1e-6)
    data = _prepare_aipw_data(sample, options)
    if not np.all(data.attendance):
        raise ValueError("full pair-score identity requires complete later visits")
    beta, gamma = np.asarray(theta, dtype=np.float64)
    h = np.exp(gamma * data.multiplicative_covariate)
    score = np.zeros(2, dtype=np.float64)
    cluster_h = np.array(
        [float(np.sum(h[subjects])) for subjects in data.cluster_subjects]
    )
    for left, right, cluster in data.pair_indices:
        pair_z = data.covariates[left] - data.covariates[right]
        a_pair = h[left] * h[right] / cluster_h[cluster] * pair_z
        for visit, d_r in enumerate(data.time_deltas):
            e_left = (
                data.increments[left, visit]
                - beta * data.additive_covariate[left] * d_r
            )
            e_right = (
                data.increments[right, visit]
                - beta * data.additive_covariate[right] * d_r
            )
            score += a_pair * (e_left / h[left] - e_right / h[right])
    return score


def model_ii_full_centered_score(
    sample: PanelCountSample,
    theta: FloatArray,
) -> FloatArray:
    """Return the equivalent full-data within-center centered score."""

    options = AIPWOptions(minimum_working_probability=1e-6)
    data = _prepare_aipw_data(sample, options)
    if not np.all(data.attendance):
        raise ValueError("full centered-score identity requires complete later visits")
    beta, gamma = np.asarray(theta, dtype=np.float64)
    h = np.exp(gamma * data.multiplicative_covariate)
    score = np.zeros(2, dtype=np.float64)
    for subjects in data.cluster_subjects:
        center = np.sum(
            h[subjects, None] * data.covariates[subjects], axis=0
        ) / np.sum(h[subjects])
        for subject in subjects:
            subject_index = int(subject)
            for visit, d_r in enumerate(data.time_deltas):
                e = (
                    data.increments[subject_index, visit]
                    - beta * data.additive_covariate[subject_index] * d_r
                )
                score += (data.covariates[subject_index] - center) * e
    return score


def _standard_errors(covariance: FloatArray) -> FloatArray:
    diagonal = np.diag(covariance)
    result = np.full(diagonal.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(diagonal) & (diagonal >= 0)
    result[valid] = np.sqrt(diagonal[valid])
    return result
