"""Typed and validated scenario configuration for the simulation study."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from math import exp, isfinite, log, sqrt
from pathlib import Path
from typing import Any


class ModelKind(StrEnum):
    """Marginal mean model used to generate the event process."""

    COMMON_BASELINE = "common_baseline"
    CLUSTER_SPECIFIC_BASELINE = "cluster_specific_baseline"


class ObservationScheme(StrEnum):
    """How panel-count observation times are generated."""

    FIXED_GRID = "fixed_grid"
    RANDOM_PANEL = "random_panel"


class BaselineKind(StrEnum):
    """Shape of the cumulative baseline mean."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    SQUARE_ROOT = "square_root"


class CovariateDesign(StrEnum):
    """Joint design for the additive and multiplicative covariates."""

    BINARY = "binary"
    CLUSTER_SPECIFIC_BINARY = "cluster_specific_binary"
    FOLDED_NORMAL_BINARY = "folded_normal_binary"


class PopulationIdentificationStatus(StrEnum):
    """Outcome of the independent DGM-level identification preflight."""

    PENDING = "pending"
    NUMERICALLY_SUPPORTED = "numerically_supported"
    FAILED = "failed"


class AIPWCorrectness(StrEnum):
    """Correctness cell in the doubly robust experiment matrix."""

    BOTH_CORRECT = "BC"
    PROPENSITY_CORRECT = "P"
    OUTCOME_CORRECT = "Q"
    BOTH_WRONG = "BW"

    @property
    def outcome_correct(self) -> bool:
        return self in {self.BOTH_CORRECT, self.OUTCOME_CORRECT}

    @property
    def propensity_correct(self) -> bool:
        return self in {self.BOTH_CORRECT, self.PROPENSITY_CORRECT}


@dataclass(frozen=True, slots=True)
class AIPWScenarioConfig:
    """Authoritative metadata for fixed-anchor informative-attendance data.

    This schema is deliberately separate from :class:`ScenarioConfig`: its
    attendance law is history-dependent and therefore cannot be represented by
    the benchmark field ``fixed_grid_attendance_probability``.
    """

    scenario_id: str
    model: ModelKind
    correctness: AIPWCorrectness
    n_clusters: int
    cluster_size: int
    fixed_grid_times: tuple[float, ...]
    beta: float
    gamma: float
    baseline_rate: float
    cluster_heterogeneity: float
    subject_frailty_variance: float
    outcome_mechanism: str
    attendance_mechanism: str
    center_frailty_variance: float = 0.0
    full_anchor_observed: bool = True
    full_later_eligibility: bool = True
    observation_scheme: ObservationScheme = ObservationScheme.FIXED_GRID
    baseline_shape: str = "linear"
    baseline_quadratic_coefficient: float = 0.0
    center_covariate_mechanism: str = "iid Bernoulli(0.5)"

    @property
    def n_subjects(self) -> int:
        return self.n_clusters * self.cluster_size

    @property
    def tau(self) -> float:
        return self.fixed_grid_times[-1]

    @property
    def n_grid_points(self) -> int:
        return len(self.fixed_grid_times)

    def validate(self) -> None:
        if not self.scenario_id.strip():
            raise ValueError("scenario_id must be nonempty")
        if self.n_clusters <= 0 or self.cluster_size < 2:
            raise ValueError("AIPW scenarios need positive centers and pairs")
        if len(self.fixed_grid_times) < 3 or self.fixed_grid_times[0] <= 0:
            raise ValueError("AIPW scenarios need an anchor and two follow-ups")
        if any(
            right <= left
            for left, right in zip(
                self.fixed_grid_times, self.fixed_grid_times[1:]
            )
        ):
            raise ValueError("AIPW fixed-grid times must be strictly increasing")
        numeric = (
            self.beta,
            self.gamma,
            self.baseline_rate,
            self.baseline_quadratic_coefficient,
            self.cluster_heterogeneity,
            self.center_frailty_variance,
            self.subject_frailty_variance,
        )
        if not all(isfinite(value) for value in numeric):
            raise ValueError("AIPW scenario parameters must be finite")
        if self.baseline_rate <= 0:
            raise ValueError("AIPW baseline_rate must be positive")
        if self.baseline_shape not in {"linear", "linear_quadratic"}:
            raise ValueError("unsupported AIPW cumulative-baseline shape")
        if self.baseline_quadratic_coefficient < 0:
            raise ValueError("AIPW quadratic baseline coefficient cannot be negative")
        if self.baseline_shape == "linear" and self.baseline_quadratic_coefficient != 0:
            raise ValueError("linear AIPW baseline cannot have a quadratic coefficient")
        if (
            self.baseline_shape == "linear_quadratic"
            and self.baseline_quadratic_coefficient <= 0
        ):
            raise ValueError("linear-quadratic AIPW baseline needs a positive quadratic term")
        if not 0 <= self.cluster_heterogeneity < 1:
            raise ValueError("AIPW cluster heterogeneity must lie in [0, 1)")
        if self.subject_frailty_variance < 0:
            raise ValueError("AIPW frailty variance cannot be negative")
        if not self.full_anchor_observed or not self.full_later_eligibility:
            raise ValueError("AIPW v1 requires a full anchor and full eligibility")
        if self.observation_scheme is not ObservationScheme.FIXED_GRID:
            raise ValueError("AIPW v1 requires a common fixed grid")
        if not self.attendance_mechanism.strip():
            raise ValueError("attendance_mechanism must be explicit")
        if not self.outcome_mechanism.strip():
            raise ValueError("outcome_mechanism must be explicit")
        if not self.center_covariate_mechanism.strip():
            raise ValueError("center_covariate_mechanism must be explicit")


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Complete data-generating configuration for one Monte Carlo scenario.

    Gamma distributions use the NumPy ``shape, scale`` parameterization.  A
    positive variance ``v`` therefore corresponds to shape ``1 / v`` and
    scale ``v``, which gives mean one and variance ``v``.
    """

    scenario_id: str
    model: ModelKind = ModelKind.COMMON_BASELINE
    observation_scheme: ObservationScheme = ObservationScheme.FIXED_GRID
    baseline: BaselineKind = BaselineKind.LINEAR
    covariates: CovariateDesign = CovariateDesign.BINARY
    n_clusters: int = 100
    cluster_size: int = 5
    tau: float = 5.0
    beta: float = 0.5
    gamma: float = log(1.5)
    cluster_frailty_variance: float = 0.25
    subject_frailty_variance: float = 0.0
    dropout_lower_fraction: float = 0.5
    dropout_upper_fraction: float = 1.5
    fixed_grid_attendance_probability: float = 0.8
    observation_rate: float = 1.0
    n_grid_points: int = 10
    fixed_grid_times: tuple[float, ...] | None = None
    baseline_scale: float = 1.0
    baseline_linear_floor: float = 0.0
    normalize_baseline_endpoint: bool = False
    baseline_target_is_step: bool = False
    enforce_strict_mean_validity: bool = True
    cluster_baseline_heterogeneity_delta: float | None = None
    cluster_covariate_logit_slope: float | None = None

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_subjects(self) -> int:
        return self.n_clusters * self.cluster_size

    @property
    def administrative_survival_probability(self) -> float:
        """Probability that dropout occurs after the administrative endpoint."""

        return (self.dropout_upper_fraction - 1.0) / (
            self.dropout_upper_fraction - self.dropout_lower_fraction
        )

    def validate(self) -> None:
        """Raise ``ValueError`` if the scenario is internally inconsistent."""

        if not self.scenario_id.strip():
            raise ValueError("scenario_id must be non-empty")
        if self.n_clusters <= 0 or self.cluster_size <= 0:
            raise ValueError("n_clusters and cluster_size must be positive")
        if not isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        if not 0 <= self.dropout_lower_fraction < 1:
            raise ValueError("dropout_lower_fraction must lie in [0, 1)")
        if not isfinite(self.dropout_upper_fraction) or self.dropout_upper_fraction <= 1:
            raise ValueError("dropout_upper_fraction must be finite and exceed one")
        if self.dropout_lower_fraction >= self.dropout_upper_fraction:
            raise ValueError("dropout fractions must define a nonempty interval")
        if not 0 < self.fixed_grid_attendance_probability <= 1:
            raise ValueError(
                "fixed_grid_attendance_probability must lie in (0, 1]"
            )
        if not isfinite(self.observation_rate) or self.observation_rate <= 0:
            raise ValueError("observation_rate must be finite and positive")
        if self.n_grid_points < 2:
            raise ValueError("n_grid_points must be at least two")
        if self.fixed_grid_times is not None:
            if self.observation_scheme is not ObservationScheme.FIXED_GRID:
                raise ValueError(
                    "fixed_grid_times can only be used with fixed-grid observations"
                )
            if len(self.fixed_grid_times) != self.n_grid_points:
                raise ValueError(
                    "fixed_grid_times must contain exactly n_grid_points values"
                )
            if not all(isfinite(value) for value in self.fixed_grid_times):
                raise ValueError("fixed_grid_times must be finite")
            if self.fixed_grid_times[0] <= 0 or self.fixed_grid_times[-1] > self.tau:
                raise ValueError("fixed_grid_times must lie in (0, tau]")
            if any(
                right <= left
                for left, right in zip(
                    self.fixed_grid_times,
                    self.fixed_grid_times[1:],
                )
            ):
                raise ValueError("fixed_grid_times must be strictly increasing")
        if self.cluster_frailty_variance < 0:
            raise ValueError("cluster_frailty_variance cannot be negative")
        if self.subject_frailty_variance < 0:
            raise ValueError("subject_frailty_variance cannot be negative")
        if self.cluster_baseline_heterogeneity_delta is not None:
            delta = self.cluster_baseline_heterogeneity_delta
            if not isfinite(delta) or not 0 <= delta < 1:
                raise ValueError(
                    "cluster_baseline_heterogeneity_delta must lie in [0, 1)"
                )
            if self.model is not ModelKind.CLUSTER_SPECIFIC_BASELINE:
                raise ValueError(
                    "cluster baseline heterogeneity requires the cluster-specific model"
                )
        if self.cluster_covariate_logit_slope is not None:
            if not isfinite(self.cluster_covariate_logit_slope):
                raise ValueError("cluster_covariate_logit_slope must be finite")
            if self.covariates is not CovariateDesign.CLUSTER_SPECIFIC_BINARY:
                raise ValueError(
                    "cluster_covariate_logit_slope requires cluster-specific binary "
                    "covariates"
                )
        if not isfinite(self.baseline_scale) or self.baseline_scale <= 0:
            raise ValueError("baseline_scale must be finite and positive")
        if not isfinite(self.baseline_linear_floor) or self.baseline_linear_floor < 0:
            raise ValueError("baseline_linear_floor cannot be negative")
        if not all(isfinite(value) for value in (self.beta, self.gamma)):
            raise ValueError("beta and gamma must be finite")
        if (
            self.baseline_target_is_step
            and self.observation_scheme is not ObservationScheme.FIXED_GRID
        ):
            raise ValueError("a grid-step baseline target requires fixed-grid visits")
        if (
            self.covariates is CovariateDesign.FOLDED_NORMAL_BINARY
            and self.beta < 0
        ):
            raise ValueError(
                "a negative beta is incompatible with the unbounded folded-normal "
                "additive covariate"
            )
        if self.enforce_strict_mean_validity and self.minimum_marginal_rate() <= 0:
            raise ValueError(
                "scenario violates strict mean-validity; add a positive baseline "
                "linear floor or mark it explicitly as a boundary sensitivity"
            )

    def minimum_marginal_rate(self) -> float:
        """Analytic lower bound for the derivative of the marginal mean."""

        if self.covariates is CovariateDesign.FOLDED_NORMAL_BINARY:
            additive_minimum = 0.0
        else:
            additive_minimum = min(0.0, self.beta)

        multiplicative_minimum = min(1.0, exp(self.gamma))
        cluster_baseline_minimum = 1.0
        if self.model is ModelKind.CLUSTER_SPECIFIC_BASELINE:
            if self.cluster_baseline_heterogeneity_delta is None:
                cluster_baseline_minimum = (
                    1 + (5 - self.n_clusters / 2) / self.n_clusters
                )
            else:
                cluster_baseline_minimum = (
                    1 - self.cluster_baseline_heterogeneity_delta
                )

        baseline_rate_minimum = 0.0
        if not self.baseline_target_is_step:
            baseline_rate_minimum = self.baseline_scale * (
                self._unscaled_baseline_rate_minimum()
            )
        return additive_minimum + (
            multiplicative_minimum
            * cluster_baseline_minimum
            * baseline_rate_minimum
        )

    def _unscaled_baseline_rate_minimum(self) -> float:
        if self.baseline is BaselineKind.LINEAR:
            minimum = 1.0 + self.baseline_linear_floor
            endpoint = self.tau * (1.0 + self.baseline_linear_floor)
        elif self.baseline is BaselineKind.QUADRATIC:
            minimum = self.baseline_linear_floor
            endpoint = self.tau**2 + self.baseline_linear_floor * self.tau
        else:
            minimum = 1 / (2 * sqrt(self.tau)) + self.baseline_linear_floor
            endpoint = sqrt(self.tau) + self.baseline_linear_floor * self.tau

        if self.normalize_baseline_endpoint:
            minimum *= self.tau / endpoint
        return minimum

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        result = asdict(self)
        result["model"] = self.model.value
        result["observation_scheme"] = self.observation_scheme.value
        result["baseline"] = self.baseline.value
        result["covariates"] = self.covariates.value
        # Optional version-2 design fields are omitted for legacy scenarios so
        # historical frozen fingerprints remain byte-for-byte reproducible.
        for name in (
            "fixed_grid_times",
            "cluster_baseline_heterogeneity_delta",
            "cluster_covariate_logit_slope",
        ):
            if result[name] is None:
                del result[name]
        return result

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> ScenarioConfig:
        """Construct and validate a scenario from serialized values."""

        converted = dict(values)
        converted["model"] = ModelKind(converted.get("model", ModelKind.COMMON_BASELINE))
        converted["observation_scheme"] = ObservationScheme(
            converted.get("observation_scheme", ObservationScheme.FIXED_GRID)
        )
        converted["baseline"] = BaselineKind(
            converted.get("baseline", BaselineKind.LINEAR)
        )
        converted["covariates"] = CovariateDesign(
            converted.get("covariates", CovariateDesign.BINARY)
        )
        fixed_grid_times = converted.get("fixed_grid_times")
        if fixed_grid_times is not None:
            if not isinstance(fixed_grid_times, (list, tuple)):
                raise ValueError("fixed_grid_times must be a JSON array")
            converted["fixed_grid_times"] = tuple(
                float(value) for value in fixed_grid_times
            )
        return cls(**converted)

    def with_updates(self, **changes: Any) -> ScenarioConfig:
        """Create a validated copy with selected fields changed."""

        return replace(self, **changes)


def preset_scenarios() -> dict[str, ScenarioConfig]:
    """Return theory-aligned representative scenarios from the README design."""

    common = ScenarioConfig(scenario_id="s1_fixed_common")
    common_n100_m10 = common.with_updates(
        scenario_id="s1_fixed_common_n100_m10",
        cluster_size=10,
    )
    common_n200_m5 = common.with_updates(
        scenario_id="s1_fixed_common_n200_m5",
        n_clusters=200,
    )
    common_n200_m10 = common.with_updates(
        scenario_id="s1_fixed_common_n200_m10",
        n_clusters=200,
        cluster_size=10,
    )
    additive_only = common.with_updates(
        scenario_id="s1_fixed_common_additive_only",
        gamma=0.0,
    )
    multiplicative_only = common.with_updates(
        scenario_id="s1_fixed_common_multiplicative_only",
        beta=0.0,
    )
    negative_additive = common.with_updates(
        scenario_id="s1_fixed_common_negative_additive",
        beta=-0.25,
    )
    deterministic_attendance = common.with_updates(
        scenario_id="s1_fixed_common_deterministic_attendance",
        fixed_grid_attendance_probability=1.0,
    )
    cluster_specific = common.with_updates(
        scenario_id="s2_fixed_cluster_specific",
        model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
    )
    confounded = cluster_specific.with_updates(
        scenario_id="s3_fixed_cluster_confounding",
        covariates=CovariateDesign.CLUSTER_SPECIFIC_BINARY,
    )
    mixed_poisson = common.with_updates(
        scenario_id="s4_fixed_mixed_poisson",
        subject_frailty_variance=0.5,
    )
    random_panel = common.with_updates(
        scenario_id="s5_random_panel_sensitivity",
        observation_scheme=ObservationScheme.RANDOM_PANEL,
    )
    random_panel_cluster_specific = cluster_specific.with_updates(
        scenario_id="s5_random_panel_cluster_specific",
        observation_scheme=ObservationScheme.RANDOM_PANEL,
    )
    random_panel_n200_m10 = random_panel.with_updates(
        scenario_id="s5_random_panel_sensitivity_n200_m10",
        n_clusters=200,
        cluster_size=10,
    )
    random_panel_cluster_specific_n200_m10 = (
        random_panel_cluster_specific.with_updates(
            scenario_id="s5_random_panel_cluster_specific_n200_m10",
            n_clusters=200,
            cluster_size=10,
        )
    )
    literature_low = common.with_updates(
        scenario_id="s6_fixed_literature_low_burden",
        covariates=CovariateDesign.FOLDED_NORMAL_BINARY,
        baseline_scale=0.25,
    )
    literature_moderate = literature_low.with_updates(
        scenario_id="s6_fixed_literature_moderate_burden",
        n_clusters=200,
        cluster_size=10,
        cluster_frailty_variance=0.5,
        baseline_scale=1.0,
    )
    quadratic = common.with_updates(
        scenario_id="s1_fixed_common_quadratic",
        baseline=BaselineKind.QUADRATIC,
        baseline_linear_floor=0.2,
        normalize_baseline_endpoint=True,
    )
    square_root = common.with_updates(
        scenario_id="s1_fixed_common_square_root",
        baseline=BaselineKind.SQUARE_ROOT,
        normalize_baseline_endpoint=True,
    )
    return {
        config.scenario_id: config
        for config in (
            common,
            common_n100_m10,
            common_n200_m5,
            common_n200_m10,
            additive_only,
            multiplicative_only,
            negative_additive,
            deterministic_attendance,
            quadratic,
            square_root,
            cluster_specific,
            confounded,
            mixed_poisson,
            random_panel,
            random_panel_cluster_specific,
            random_panel_n200_m10,
            random_panel_cluster_specific_n200_m10,
            literature_low,
            literature_moderate,
        )
    }


def load_scenario_file(path: str | Path) -> dict[str, ScenarioConfig]:
    """Load a JSON scenario file with optional shared defaults.

    The file must contain a ``scenarios`` list.  Values in the optional
    ``defaults`` object are merged into every scenario before validation.
    """

    config_path = Path(path)
    document = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("scenario file must contain a JSON object")
    unknown_keys = set(document) - {"defaults", "scenarios"}
    if unknown_keys:
        raise ValueError(f"unknown top-level scenario-file keys: {sorted(unknown_keys)}")

    defaults = document.get("defaults", {})
    scenarios = document.get("scenarios")
    if not isinstance(defaults, dict):
        raise ValueError("scenario-file defaults must be an object")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenario-file scenarios must be a non-empty list")

    result: dict[str, ScenarioConfig] = {}
    for raw_scenario in scenarios:
        if not isinstance(raw_scenario, dict):
            raise ValueError("every scenario entry must be an object")
        config = ScenarioConfig.from_dict(defaults | raw_scenario)
        if config.scenario_id in result:
            raise ValueError(f"duplicate scenario_id: {config.scenario_id}")
        result[config.scenario_id] = config
    return result
