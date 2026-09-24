"""Model-II comparison estimators for the double-robustness experiment."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.special import expit

from ..config import ModelKind
from ..dgm import PanelCountSample
from .aipw import (
    _AIPWData,
    AIPWOptions,
    _initial_stack,
    _model_ii_pair_arrays,
    _prepare_aipw_data,
    fit_aipw_prepared,
)


FloatArray = NDArray[np.float64]


class ModelIIComparisonMethod(StrEnum):
    AIPW = "AIPW-II"
    IPW = "IPW-only"
    OUTCOME_REGRESSION = "outcome-regression-only"
    COMPLETE_PAIR = "complete-pair"
    FULL_DATA_ORACLE = "full-data-oracle"


@dataclass(frozen=True, slots=True)
class ModelIIComparisonResult:
    method: ModelIIComparisonMethod
    estimate: FloatArray
    standard_error: FloatArray
    covariance: FloatArray
    stacked_estimate: FloatArray
    cluster_stack: FloatArray
    jacobian: FloatArray
    score_infinity_norm: float
    jacobian_condition_number: float
    function_evaluations: int
    jacobian_evaluations: int | None
    success: bool


def comparison_initial_from_aipw(
    aipw_stack: FloatArray | None,
    data: _AIPWData,
    method: ModelIIComparisonMethod | str,
) -> FloatArray | None:
    """Map a converged AIPW stack to a comparator starting vector."""

    selected = ModelIIComparisonMethod(method)
    if aipw_stack is None or selected is ModelIIComparisonMethod.AIPW:
        return None
    alpha_stop = 2 + 2 * data.n_later_visits
    if selected is ModelIIComparisonMethod.IPW:
        return np.concatenate((aipw_stack[:2], aipw_stack[alpha_stop:]))
    if selected is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        # The profiled OR objective can have a nonzero local minimum near AIPW theta.
        # It therefore retains the protocol's fixed theta start and never borrows a
        # data-dependent AIPW root.
        return None
    return aipw_stack[:2].copy()


def fit_model_ii_comparator(
    sample: PanelCountSample,
    method: ModelIIComparisonMethod | str,
    *,
    options: AIPWOptions | None = None,
) -> ModelIIComparisonResult:
    """Fit one prespecified Model-II comparison with cluster sandwich SEs."""

    selected = ModelIIComparisonMethod(method)
    controls = AIPWOptions() if options is None else options
    controls.validate()
    data = _prepare_aipw_data(sample, controls)
    return fit_model_ii_comparator_prepared(data, selected, options=controls)


def fit_model_ii_comparator_prepared(
    data: _AIPWData,
    method: ModelIIComparisonMethod | str,
    *,
    options: AIPWOptions,
    initial_override: FloatArray | None = None,
) -> ModelIIComparisonResult:
    """Fit a comparator to a shared prepared-data object."""

    selected = ModelIIComparisonMethod(method)
    controls = options
    controls.validate()
    if selected is ModelIIComparisonMethod.AIPW:
        fit = fit_aipw_prepared(
            data,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
            options=controls,
            initial_override=initial_override,
        )
        return ModelIIComparisonResult(
            method=selected,
            estimate=fit.estimate,
            standard_error=fit.standard_error,
            covariance=fit.covariance,
            stacked_estimate=fit.stacked_estimate,
            cluster_stack=fit.cluster_stack,
            jacobian=fit.jacobian,
            score_infinity_norm=fit.diagnostics.score_infinity_norm,
            jacobian_condition_number=fit.diagnostics.jacobian_condition_number,
            function_evaluations=fit.diagnostics.function_evaluations,
            jacobian_evaluations=fit.diagnostics.jacobian_evaluations,
            success=fit.diagnostics.success,
        )

    if selected is ModelIIComparisonMethod.FULL_DATA_ORACLE and not np.all(
        data.attendance
    ):
        raise ValueError("full-data oracle requires all post-anchor counts")
    initial_full, lower_full, upper_full = _initial_stack(
        data, ModelKind.CLUSTER_SPECIFIC_BASELINE, controls
    )
    alpha_stop = 2 + 2 * data.n_later_visits
    if selected is ModelIIComparisonMethod.IPW:
        initial = np.concatenate((initial_full[:2], initial_full[alpha_stop:]))
        lower = np.concatenate((lower_full[:2], lower_full[alpha_stop:]))
        upper = np.concatenate((upper_full[:2], upper_full[alpha_stop:]))
    elif selected is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        initial = initial_full[:alpha_stop]
        lower = lower_full[:alpha_stop]
        upper = upper_full[:alpha_stop]
    else:
        initial = initial_full[:2]
        lower = lower_full[:2]
        upper = upper_full[:2]
    if initial_override is not None:
        candidate = np.asarray(initial_override, dtype=np.float64)
        if candidate.shape != initial.shape:
            raise ValueError("comparator initial_override has the wrong dimension")
        if np.any(candidate <= lower) or np.any(candidate >= upper):
            raise ValueError("comparator initial_override must be strictly interior")
        initial = candidate.copy()

    if selected is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        return _fit_profiled_outcome_regression(
            data,
            initial,
            lower,
            upper,
            controls,
        )

    def objective(parameters: FloatArray) -> FloatArray:
        stack, _, _ = _comparison_stack(data, parameters, selected)
        return stack.mean(axis=0)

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
    root = np.asarray(solution.x, dtype=np.float64)
    cluster_stack, minimum_probability, maximum_probability = _comparison_stack(
        data, root, selected
    )
    score_norm = float(np.linalg.norm(cluster_stack.mean(axis=0), ord=np.inf))
    jacobian = np.asarray(solution.jac, dtype=np.float64)
    condition = float(np.linalg.cond(jacobian))
    positivity = (
        selected is not ModelIIComparisonMethod.IPW
        or (
            minimum_probability >= controls.minimum_working_probability
            and maximum_probability <= 1 - controls.minimum_working_probability
        )
    )
    success = bool(
        solution.success
        and score_norm <= controls.score_tolerance
        and np.linalg.matrix_rank(jacobian) == jacobian.shape[0]
        and np.isfinite(condition)
        and condition <= controls.jacobian_condition_limit
        and positivity
    )
    covariance = np.full((2, 2), np.nan)
    if success:
        projection = np.linalg.inv(jacobian)[:2, :]
        meat = cluster_stack.T @ cluster_stack / data.n_clusters
        covariance = projection @ meat @ projection.T / data.n_clusters
    standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return ModelIIComparisonResult(
        method=selected,
        estimate=root[:2].copy(),
        standard_error=standard_error,
        covariance=covariance,
        stacked_estimate=root,
        cluster_stack=cluster_stack,
        jacobian=jacobian,
        score_infinity_norm=score_norm,
        jacobian_condition_number=condition,
        function_evaluations=int(solution.nfev),
        jacobian_evaluations=(
            None if solution.njev is None else int(solution.njev)
        ),
        success=success,
    )


def _fit_profiled_outcome_regression(
    data: _AIPWData,
    initial: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    controls: AIPWOptions,
) -> ModelIIComparisonResult:
    """Solve the descriptive OR equations by profiling their linear nuisance block.

    Truth-point outcome correctness makes this stack unbiased but does not inherit
    the AIPW profiled-Jacobian or projected-sandwich theorem.  Its separate local-rank
    condition failed in the frozen v11 calibration, so it is not a formal comparator.
    """

    def profiled_objective(theta: FloatArray) -> FloatArray:
        alpha = _profile_outcome_alpha(data, theta)
        stack, _, _ = _comparison_stack(
            data,
            np.concatenate((theta, alpha)),
            ModelIIComparisonMethod.OUTCOME_REGRESSION,
        )
        return stack[:, :2].mean(axis=0)

    solution = least_squares(
        profiled_objective,
        initial[:2],
        bounds=(lower[:2], upper[:2]),
        jac=controls.optimizer_jacobian_scheme,
        xtol=controls.optimizer_x_tolerance,
        ftol=controls.optimizer_f_tolerance,
        gtol=controls.optimizer_g_tolerance,
        max_nfev=controls.max_function_evaluations,
        x_scale=controls.optimizer_parameter_scaling,
    )
    theta = np.asarray(solution.x, dtype=np.float64)
    root = np.concatenate((theta, _profile_outcome_alpha(data, theta)))
    cluster_stack, _, _ = _comparison_stack(
        data, root, ModelIIComparisonMethod.OUTCOME_REGRESSION
    )
    normalized_score = cluster_stack.mean(axis=0)
    score_norm = float(np.linalg.norm(normalized_score, ord=np.inf))
    jacobian = _full_stack_jacobian(
        data,
        root,
        ModelIIComparisonMethod.OUTCOME_REGRESSION,
        controls.full_jacobian_relative_step,
    )
    condition = float(np.linalg.cond(jacobian))
    success = bool(
        solution.success
        and score_norm <= controls.score_tolerance
        and np.linalg.matrix_rank(jacobian) == jacobian.shape[0]
        and np.isfinite(condition)
        and condition <= controls.jacobian_condition_limit
    )
    covariance = np.full((2, 2), np.nan)
    if success:
        projection = np.linalg.inv(jacobian)[:2, :]
        meat = cluster_stack.T @ cluster_stack / data.n_clusters
        covariance = projection @ meat @ projection.T / data.n_clusters
    return ModelIIComparisonResult(
        method=ModelIIComparisonMethod.OUTCOME_REGRESSION,
        estimate=theta.copy(),
        standard_error=np.sqrt(np.maximum(np.diag(covariance), 0.0)),
        covariance=covariance,
        stacked_estimate=root,
        cluster_stack=cluster_stack,
        jacobian=jacobian,
        score_infinity_norm=score_norm,
        jacobian_condition_number=condition,
        function_evaluations=int(solution.nfev),
        jacobian_evaluations=(
            None if solution.njev is None else int(solution.njev)
        ),
        success=success,
    )


def _profile_outcome_alpha(data: _AIPWData, theta: FloatArray) -> FloatArray:
    """Solve the visit-specific 2x2 linear OR nuisance equations."""

    a_pair, anchor_contrast, phi, joint = _model_ii_pair_arrays(
        data, float(theta[0]), float(theta[1])
    )
    a_norm_squared = np.einsum("pd,pd->p", a_pair, a_pair)
    phi_dot = np.einsum("pvd,pd->pv", phi, a_pair, optimize=True)
    regressors = np.column_stack(
        (np.ones(anchor_contrast.size), anchor_contrast)
    )
    alpha = np.empty(2 * data.n_later_visits, dtype=np.float64)
    for visit in range(data.n_later_visits):
        observed = joint[:, visit]
        information = regressors.T @ (
            regressors * (observed * a_norm_squared)[:, None]
        )
        target = regressors.T @ (observed * phi_dot[:, visit])
        alpha[2 * visit : 2 * visit + 2] = np.linalg.solve(
            information, target
        )
    return alpha


def _full_stack_jacobian(
    data: _AIPWData,
    root: FloatArray,
    method: ModelIIComparisonMethod,
    relative_step: float,
) -> FloatArray:
    """Central finite-difference Jacobian of the complete cluster-mean stack."""

    dimension = root.size
    jacobian = np.empty((dimension, dimension), dtype=np.float64)
    for parameter in range(dimension):
        step = relative_step * max(1.0, abs(float(root[parameter])))
        upper = root.copy()
        lower = root.copy()
        upper[parameter] += step
        lower[parameter] -= step
        upper_stack, _, _ = _comparison_stack(data, upper, method)
        lower_stack, _, _ = _comparison_stack(data, lower, method)
        jacobian[:, parameter] = (
            upper_stack.mean(axis=0) - lower_stack.mean(axis=0)
        ) / (2.0 * step)
    return jacobian


def _comparison_stack(
    data: _AIPWData,
    parameters: FloatArray,
    method: ModelIIComparisonMethod,
) -> tuple[FloatArray, float, float]:
    beta, gamma = parameters[:2]
    n_visits = data.n_later_visits
    if method is ModelIIComparisonMethod.IPW:
        alpha = None
        zeta = parameters[2:]
        dimension = 2 + zeta.size
    elif method is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        alpha = parameters[2:]
        zeta = None
        dimension = 2 + alpha.size
    else:
        alpha = zeta = None
        dimension = 2
    result = np.zeros((data.n_clusters, dimension))
    a_pair, anchor_contrast, phi, joint = _model_ii_pair_arrays(data, beta, gamma)
    if method is ModelIIComparisonMethod.IPW:
        probability = expit(zeta[data.pair_propensity_feature_index])
        pair_theta = (joint[:, :, None] / probability[:, :, None] * phi).sum(
            axis=1
        )
        np.add.at(result[:, :2], data.pair_cluster, pair_theta)
        np.add.at(
            result,
            (
                data.pair_cluster[:, None],
                2 + data.pair_propensity_feature_index,
            ),
            joint - probability,
        )
        return result, float(probability.min()), float(probability.max())

    if method is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        alpha_by_visit = alpha.reshape(n_visits, 2)
        regression_scalar = (
            alpha_by_visit[None, :, 0]
            + anchor_contrast[:, None] * alpha_by_visit[None, :, 1]
        )
        regression = a_pair[:, None, :] * regression_scalar[:, :, None]
        np.add.at(result[:, :2], data.pair_cluster, regression.sum(axis=1))
        residual_dot = np.einsum(
            "pvd,pd->pv", phi - regression, a_pair, optimize=True
        )
        observed_residual_dot = joint * residual_dot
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
        return result, np.nan, np.nan

    pair_theta = (
        (joint[:, :, None] * phi).sum(axis=1)
        if method is ModelIIComparisonMethod.COMPLETE_PAIR
        else phi.sum(axis=1)
    )
    np.add.at(result[:, :2], data.pair_cluster, pair_theta)
    return result, np.nan, np.nan
