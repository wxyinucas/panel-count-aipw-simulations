"""Independent DGM-level population-identification diagnostics.

The preflight uses expected panel-count marks under the configured marginal mean,
not simulated event counts.  Randomness therefore approximates only the population
distribution of clusters, covariates, censoring, and observation schedules.  Its RNG
namespace is disjoint from production replications.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ..estimators.benchmark import (
    FitOptions,
    _parameter_values_match,
    _prepare_data,
    _score,
)
from ..dgm import generate_dataset
from ..rng import replication_rng
from ..config import (
    ModelKind,
    PopulationIdentificationStatus,
    ScenarioConfig,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class IdentificationPreflightControls:
    """Numerical controls fixed before a population-identification preflight."""

    clusters_per_batch: int = 2_000
    n_batches: int = 4
    beta_bounds: tuple[float, float] = (-0.5, 1.5)
    gamma_bounds: tuple[float, float] = (-1.0, 1.5)
    grid_points_per_parameter: int = 5
    finite_difference_step: float = 1e-4
    root_score_tolerance: float = 1e-7
    truth_neighborhood_radius: float = 0.05
    truth_score_mc_standard_error_multiplier: float = 3.0
    minimum_singular_value_tolerance: float = 1e-3
    root_deduplication_tolerance: float = 1e-4
    max_function_evaluations: int = 500

    def validate(self) -> None:
        if self.clusters_per_batch <= 0 or self.n_batches < 2:
            raise ValueError("preflight requires positive clusters and at least two batches")
        for name, bounds in (
            ("beta_bounds", self.beta_bounds),
            ("gamma_bounds", self.gamma_bounds),
        ):
            if len(bounds) != 2 or not all(isfinite(value) for value in bounds):
                raise ValueError(f"{name} must contain two finite values")
            if bounds[0] >= bounds[1]:
                raise ValueError(f"{name} must be strictly increasing")
        if self.grid_points_per_parameter < 2:
            raise ValueError("grid_points_per_parameter must be at least two")
        positive = (
            self.finite_difference_step,
            self.root_score_tolerance,
            self.truth_neighborhood_radius,
            self.truth_score_mc_standard_error_multiplier,
            self.minimum_singular_value_tolerance,
            self.root_deduplication_tolerance,
        )
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError("preflight tolerances must be finite and positive")
        if self.max_function_evaluations <= 0:
            raise ValueError("max_function_evaluations must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> IdentificationPreflightControls:
        """Reconstruct controls stored in a run manifest."""

        converted = dict(values)
        converted["beta_bounds"] = tuple(converted["beta_bounds"])
        converted["gamma_bounds"] = tuple(converted["gamma_bounds"])
        return cls(**converted)


@dataclass(frozen=True, slots=True)
class CoreIdentificationPreflightControls(IdentificationPreflightControls):
    """Versioned controls for the Model-II-centered core study only."""

    minimum_singular_value_mc_standard_error_multiplier: float = 2.0

    def validate(self) -> None:
        super().validate()
        value = self.minimum_singular_value_mc_standard_error_multiplier
        if not isfinite(value) or value <= 0:
            raise ValueError(
                "minimum singular-value MCSE multiplier must be finite and positive"
            )


@dataclass(frozen=True, slots=True)
class IdentificationPreflightResult:
    """Machine-readable numerical support for assumptions (A6)--(A7)."""

    scenario_id: str
    scenario_config: ScenarioConfig
    fitted_model: ModelKind
    fixed_beta: float | None
    fixed_gamma: float | None
    status: PopulationIdentificationStatus
    free_parameter_names: tuple[str, ...]
    true_free_parameter: FloatArray
    population_score_at_truth: FloatArray
    population_score_mc_standard_error: FloatArray
    truth_score_compatible_with_zero: bool
    sensitivity: FloatArray
    sensitivity_mc_standard_error: FloatArray
    minimum_singular_value: float
    minimum_singular_value_mc_standard_error: float
    candidate_roots: tuple[tuple[float, ...], ...]
    competing_roots: tuple[tuple[float, ...], ...]
    minimum_grid_score_norm_outside_truth_neighborhood: float
    failed_start_count: int
    total_start_count: int
    master_seed: int
    controls: IdentificationPreflightControls
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable diagnostic record."""

        return {
            "scenario_id": self.scenario_id,
            "scenario_config": self.scenario_config.to_dict(),
            "fitted_model": self.fitted_model.value,
            "fixed_beta": self.fixed_beta,
            "fixed_gamma": self.fixed_gamma,
            "status": self.status.value,
            "free_parameter_names": list(self.free_parameter_names),
            "true_free_parameter": self.true_free_parameter.tolist(),
            "population_score_at_truth": self.population_score_at_truth.tolist(),
            "population_score_mc_standard_error": (
                self.population_score_mc_standard_error.tolist()
            ),
            "truth_score_compatible_with_zero": (
                self.truth_score_compatible_with_zero
            ),
            "sensitivity": self.sensitivity.tolist(),
            "sensitivity_mc_standard_error": (
                self.sensitivity_mc_standard_error.tolist()
            ),
            "minimum_singular_value": self.minimum_singular_value,
            "minimum_singular_value_mc_standard_error": (
                self.minimum_singular_value_mc_standard_error
            ),
            "candidate_roots": [list(root) for root in self.candidate_roots],
            "competing_roots": [list(root) for root in self.competing_roots],
            "minimum_grid_score_norm_outside_truth_neighborhood": (
                self.minimum_grid_score_norm_outside_truth_neighborhood
            ),
            "failed_start_count": self.failed_start_count,
            "total_start_count": self.total_start_count,
            "master_seed": self.master_seed,
            "controls_type": type(self.controls).__name__,
            "controls": asdict(self.controls),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> IdentificationPreflightResult:
        """Reconstruct archived evidence for a resumed simulation run."""

        return cls(
            scenario_id=str(values["scenario_id"]),
            scenario_config=ScenarioConfig.from_dict(values["scenario_config"]),
            fitted_model=ModelKind(values["fitted_model"]),
            fixed_beta=values["fixed_beta"],
            fixed_gamma=values["fixed_gamma"],
            status=PopulationIdentificationStatus(values["status"]),
            free_parameter_names=tuple(values["free_parameter_names"]),
            true_free_parameter=np.asarray(
                values["true_free_parameter"], dtype=np.float64
            ),
            population_score_at_truth=np.asarray(
                values["population_score_at_truth"], dtype=np.float64
            ),
            population_score_mc_standard_error=np.asarray(
                values["population_score_mc_standard_error"], dtype=np.float64
            ),
            truth_score_compatible_with_zero=bool(
                values["truth_score_compatible_with_zero"]
            ),
            sensitivity=np.asarray(values["sensitivity"], dtype=np.float64),
            sensitivity_mc_standard_error=np.asarray(
                values["sensitivity_mc_standard_error"], dtype=np.float64
            ),
            minimum_singular_value=float(values["minimum_singular_value"]),
            minimum_singular_value_mc_standard_error=float(
                values["minimum_singular_value_mc_standard_error"]
            ),
            candidate_roots=tuple(
                tuple(float(value) for value in root)
                for root in values["candidate_roots"]
            ),
            competing_roots=tuple(
                tuple(float(value) for value in root)
                for root in values["competing_roots"]
            ),
            minimum_grid_score_norm_outside_truth_neighborhood=float(
                values["minimum_grid_score_norm_outside_truth_neighborhood"]
            ),
            failed_start_count=int(values["failed_start_count"]),
            total_start_count=int(values["total_start_count"]),
            master_seed=int(values["master_seed"]),
            controls=_controls_from_result_dict(values),
            notes=tuple(values["notes"]),
        )


def _controls_from_result_dict(
    values: dict[str, Any],
) -> IdentificationPreflightControls:
    """Restore base or core controls, including legacy records without a tag."""

    controls = values["controls"]
    if not isinstance(controls, dict):
        raise ValueError("preflight result controls must be a JSON object")
    controls_type = values.get("controls_type")
    has_core_field = "minimum_singular_value_mc_standard_error_multiplier" in controls
    if controls_type == "CoreIdentificationPreflightControls" or (
        controls_type is None and has_core_field
    ):
        return CoreIdentificationPreflightControls.from_dict(controls)
    if controls_type not in {None, "IdentificationPreflightControls"}:
        raise ValueError(f"unknown preflight controls type: {controls_type}")
    if has_core_field:
        raise ValueError("base preflight controls contain a core-only field")
    return IdentificationPreflightControls.from_dict(controls)


def run_identification_preflight(
    config: ScenarioConfig,
    model: ModelKind | str | None = None,
    *,
    fit_options: FitOptions | None = None,
    controls: IdentificationPreflightControls | None = None,
    master_seed: int = 910_247,
) -> IdentificationPreflightResult:
    """Approximate the population score and sensitivity independently of production.

    Passing this diagnostic is numerical support only.  It is not a proof of global
    identification on the continuum.
    """

    selected_model = config.model if model is None else ModelKind(model)
    options = FitOptions() if fit_options is None else fit_options
    options.validate()
    settings = IdentificationPreflightControls() if controls is None else controls
    settings.validate()
    _validate_specification_compatibility(config, selected_model, options)

    fixed = np.array(
        [
            np.nan if options.fixed_beta is None else options.fixed_beta,
            np.nan if options.fixed_gamma is None else options.fixed_gamma,
        ],
        dtype=np.float64,
    )
    free_mask = np.isnan(fixed)
    true_full = np.array([config.beta, config.gamma], dtype=np.float64)
    true_free = true_full[free_mask]
    lower_full = np.array(
        [settings.beta_bounds[0], settings.gamma_bounds[0]], dtype=np.float64
    )
    upper_full = np.array(
        [settings.beta_bounds[1], settings.gamma_bounds[1]], dtype=np.float64
    )
    lower = lower_full[free_mask]
    upper = upper_full[free_mask]
    if np.any(true_free <= lower) or np.any(true_free >= upper):
        raise ValueError("the true free parameter must be interior to preflight bounds")

    prepared_batches = []
    expected_mark_batches: list[FloatArray] = []
    for batch_id in range(settings.n_batches):
        batch_config = config.with_updates(n_clusters=settings.clusters_per_batch)
        rng = replication_rng(
            master_seed,
            f"{config.scenario_id}::population_identification_preflight",
            batch_id,
        )
        dataset = generate_dataset(batch_config, rng)
        prepared_batches.append(_prepare_data(dataset.observed))
        expected_mark_batches.append(dataset.truth.marginal_mean_at_visits)

    def expand(free_parameter: FloatArray) -> FloatArray:
        full = fixed.copy()
        full[free_mask] = free_parameter
        return full

    def single_batch_score(
        free_parameter: FloatArray,
        batch_index: int,
    ) -> FloatArray:
        theta = expand(np.asarray(free_parameter, dtype=np.float64))
        prepared = prepared_batches[batch_index]
        return (
            _score(
                prepared,
                theta,
                selected_model,
                panel_marks=expected_mark_batches[batch_index],
            )[free_mask]
            / prepared.n_clusters
        )

    def batch_scores(free_parameter: FloatArray) -> FloatArray:
        return np.stack(
            [
                single_batch_score(free_parameter, batch_index)
                for batch_index in range(settings.n_batches)
            ]
        )

    def population_score(free_parameter: FloatArray) -> FloatArray:
        return batch_scores(free_parameter).mean(axis=0)

    score_batches_at_truth = batch_scores(true_free)
    score_at_truth = score_batches_at_truth.mean(axis=0)
    score_mc_se = _standard_error(score_batches_at_truth)
    sensitivity_batches = np.stack(
        [
            -_finite_difference_jacobian(
                lambda value, batch_index=batch_index: single_batch_score(
                    value,
                    batch_index,
                ),
                true_free,
                settings.finite_difference_step,
            )
            for batch_index in range(settings.n_batches)
        ]
    )
    sensitivity = sensitivity_batches.mean(axis=0)
    sensitivity_mc_se = _standard_error(sensitivity_batches)
    batch_minimum_singular_values = np.array(
        [
            np.linalg.svd(matrix, compute_uv=False).min()
            for matrix in sensitivity_batches
        ],
        dtype=np.float64,
    )
    minimum_singular_value = float(
        np.linalg.svd(sensitivity, compute_uv=False).min()
    )
    minimum_singular_value_mc_se = float(
        _standard_error(batch_minimum_singular_values)
    )

    axes = [
        np.linspace(lo, hi, settings.grid_points_per_parameter)
        for lo, hi in zip(lower, upper, strict=True)
    ]
    starts = [np.asarray(values, dtype=np.float64) for values in product(*axes)]
    grid_norms_outside = [
        float(np.linalg.norm(population_score(start)))
        for start in starts
        if np.linalg.norm(start - true_free) >= settings.truth_neighborhood_radius
    ]
    minimum_grid_score_norm = (
        min(grid_norms_outside) if grid_norms_outside else float("nan")
    )

    roots: list[FloatArray] = []
    failed_start_count = 0
    for start in starts:
        solution = least_squares(
            population_score,
            start,
            bounds=(lower, upper),
            jac="3-point",
            xtol=1e-11,
            ftol=1e-11,
            gtol=1e-11,
            max_nfev=settings.max_function_evaluations,
            x_scale="jac",
        )
        score_norm = float(np.linalg.norm(population_score(solution.x), ord=np.inf))
        if not solution.success or score_norm > settings.root_score_tolerance:
            failed_start_count += 1
            continue
        if not any(
            np.linalg.norm(solution.x - root)
            <= settings.root_deduplication_tolerance
            for root in roots
        ):
            roots.append(np.asarray(solution.x, dtype=np.float64))

    truth_roots = [
        root
        for root in roots
        if np.linalg.norm(root - true_free) < settings.truth_neighborhood_radius
    ]
    competing_roots = [
        root
        for root in roots
        if np.linalg.norm(root - true_free) >= settings.truth_neighborhood_radius
    ]
    singular_value_separated = minimum_singular_value > (
        settings.minimum_singular_value_tolerance
        + getattr(
            settings,
            "minimum_singular_value_mc_standard_error_multiplier",
            2.0,
        )
        * minimum_singular_value_mc_se
    )
    truth_score_compatible = bool(
        np.all(
            np.abs(score_at_truth)
            <= settings.truth_score_mc_standard_error_multiplier * score_mc_se
            + settings.root_score_tolerance
        )
    )
    supported = (
        bool(truth_roots)
        and not competing_roots
        and failed_start_count == 0
        and singular_value_separated
        and truth_score_compatible
    )
    status = (
        PopulationIdentificationStatus.NUMERICALLY_SUPPORTED
        if supported
        else PopulationIdentificationStatus.FAILED
    )
    notes = [
        "uses expected panel-count marks and an RNG namespace independent of production",
        "numerical support does not prove global identification on the continuum",
    ]
    if not singular_value_separated:
        notes.append(
            "the minimum singular value is not separated from zero at the stated accuracy"
        )
    if not truth_score_compatible:
        notes.append(
            "the population score at truth is not compatible with zero within "
            "the prespecified Monte Carlo error threshold"
        )
    if competing_roots:
        notes.append("at least one candidate root lies outside the truth neighborhood")
    if not truth_roots:
        notes.append("no candidate root was found inside the truth neighborhood")
    if failed_start_count:
        notes.append("one or more prespecified multistart searches failed")

    names = np.array(["beta", "gamma"], dtype=object)[free_mask]
    return IdentificationPreflightResult(
        scenario_id=config.scenario_id,
        scenario_config=config,
        fitted_model=selected_model,
        fixed_beta=options.fixed_beta,
        fixed_gamma=options.fixed_gamma,
        status=status,
        free_parameter_names=tuple(str(name) for name in names),
        true_free_parameter=true_free,
        population_score_at_truth=score_at_truth,
        population_score_mc_standard_error=score_mc_se,
        truth_score_compatible_with_zero=truth_score_compatible,
        sensitivity=sensitivity,
        sensitivity_mc_standard_error=sensitivity_mc_se,
        minimum_singular_value=minimum_singular_value,
        minimum_singular_value_mc_standard_error=minimum_singular_value_mc_se,
        candidate_roots=tuple(tuple(float(value) for value in root) for root in roots),
        competing_roots=tuple(
            tuple(float(value) for value in root) for root in competing_roots
        ),
        minimum_grid_score_norm_outside_truth_neighborhood=(
            minimum_grid_score_norm
        ),
        failed_start_count=failed_start_count,
        total_start_count=len(starts),
        master_seed=master_seed,
        controls=settings,
        notes=tuple(notes),
    )


def _finite_difference_jacobian(
    function,
    point: FloatArray,
    step: float,
) -> FloatArray:
    columns = []
    for index in range(point.size):
        increment = np.zeros(point.size, dtype=np.float64)
        increment[index] = step
        columns.append(
            (function(point + increment) - function(point - increment)) / (2 * step)
        )
    return np.column_stack(columns)


def _standard_error(values: FloatArray) -> FloatArray:
    return np.asarray(values, dtype=np.float64).std(axis=0, ddof=1) / np.sqrt(
        values.shape[0]
    )


def _validate_specification_compatibility(
    config: ScenarioConfig,
    fitted_model: ModelKind,
    options: FitOptions,
) -> None:
    if (
        fitted_model is ModelKind.COMMON_BASELINE
        and config.model is ModelKind.CLUSTER_SPECIFIC_BASELINE
    ):
        raise ValueError(
            "population identification preflight is only defined here for "
            "specification-compatible fitted models"
        )
    for name, fixed_value, true_value in (
        ("beta", options.fixed_beta, config.beta),
        ("gamma", options.fixed_gamma, config.gamma),
    ):
        if fixed_value is not None and not _parameter_values_match(
            fixed_value,
            true_value,
        ):
            raise ValueError(
                f"fixed {name} must equal its DGM value for a population preflight"
            )
