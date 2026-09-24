"""Typed data and design objects for the Wang et al. (2024) benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from ...dgm import PanelCountSample


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class WangBaselineModel(StrEnum):
    """Baseline structure in Wang et al. (2024)."""

    COMMON = "common"
    CLUSTER_SPECIFIC = "cluster_specific"


class WangBaselineShape(StrEnum):
    """Cumulative baseline shapes used in the original simulation."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    SQUARE_ROOT = "square_root"


class WangCovariateDesign(StrEnum):
    """Bernoulli covariate design in the original simulation."""

    IID = "iid"
    CLUSTER_SPECIFIC = "cluster_specific"


@dataclass(frozen=True, slots=True)
class WangSimulationDesign:
    """One exact-design cell from Section 5 of Wang et al. (2024).

    The original paper uses ``tau=5``, ``C~Uniform(tau/2,tau)``,
    ``L|C~Poisson(C)``, and ordered Uniform visit times.  The fields remain
    explicit so a future comparison cannot change a default without changing the
    serialized design hash.
    """

    scenario_id: str
    model: WangBaselineModel
    baseline_shape: WangBaselineShape
    n_clusters: int
    cluster_size: int
    beta: tuple[float, ...]
    cluster_effect_variance: float
    covariate_design: WangCovariateDesign = WangCovariateDesign.IID
    tau: float = 5.0
    censoring_lower_fraction: float = 0.5
    censoring_upper_fraction: float = 1.0
    observation_rate: float = 1.0

    @property
    def n_subjects(self) -> int:
        return self.n_clusters * self.cluster_size

    @property
    def covariate_dimension(self) -> int:
        return len(self.beta)

    def validate(self) -> None:
        if not self.scenario_id.strip():
            raise ValueError("scenario_id must be nonempty")
        if self.n_clusters <= 0 or self.cluster_size <= 0:
            raise ValueError("cluster counts and sizes must be positive")
        if not self.beta or not all(isfinite(value) for value in self.beta):
            raise ValueError("beta must be a nonempty finite vector")
        if not isfinite(self.cluster_effect_variance):
            raise ValueError("cluster_effect_variance must be finite")
        if self.cluster_effect_variance < 0:
            raise ValueError("cluster_effect_variance cannot be negative")
        if not isfinite(self.tau) or self.tau <= 0:
            raise ValueError("tau must be finite and positive")
        if not (
            0 <= self.censoring_lower_fraction
            < self.censoring_upper_fraction
            <= 1
        ):
            raise ValueError("censoring fractions must lie in [0,1]")
        if not isfinite(self.observation_rate) or self.observation_rate <= 0:
            raise ValueError("observation_rate must be finite and positive")


@dataclass(frozen=True, slots=True)
class WangPanelCountData:
    """Estimator-facing clustered panel-count data with a general covariate matrix."""

    scenario_id: str
    n_clusters: int
    cluster_id: IntArray
    covariates: FloatArray
    censoring_time: FloatArray
    visit_offsets: IntArray
    observation_subject: IntArray
    visit_time: FloatArray
    panel_count: IntArray

    @property
    def n_subjects(self) -> int:
        return self.cluster_id.size

    @property
    def n_observations(self) -> int:
        return self.visit_time.size

    @property
    def covariate_dimension(self) -> int:
        return self.covariates.shape[1]

    def subject_slice(self, subject_index: int) -> slice:
        if not 0 <= subject_index < self.n_subjects:
            raise IndexError("subject_index is out of range")
        return slice(
            int(self.visit_offsets[subject_index]),
            int(self.visit_offsets[subject_index + 1]),
        )

    def validate(self) -> None:
        if not self.scenario_id.strip():
            raise ValueError("scenario_id must be nonempty")
        if self.n_clusters <= 0:
            raise ValueError("n_clusters must be positive")
        if self.cluster_id.ndim != 1:
            raise ValueError("cluster_id must be one-dimensional")
        if self.covariates.ndim != 2 or self.covariates.shape[0] != self.n_subjects:
            raise ValueError("covariates must have one row per subject")
        if self.covariate_dimension == 0:
            raise ValueError("at least one covariate is required")
        if self.censoring_time.shape != (self.n_subjects,):
            raise ValueError("censoring_time must have one value per subject")
        if self.visit_offsets.shape != (self.n_subjects + 1,):
            raise ValueError("visit_offsets must have length n_subjects + 1")
        if self.visit_offsets[0] != 0 or self.visit_offsets[-1] != self.n_observations:
            raise ValueError("visit_offsets do not span the observation arrays")
        if np.any(np.diff(self.visit_offsets) < 0):
            raise ValueError("visit_offsets must be nondecreasing")
        observation_shapes = (
            self.observation_subject.shape,
            self.visit_time.shape,
            self.panel_count.shape,
        )
        if any(shape != (self.n_observations,) for shape in observation_shapes):
            raise ValueError("observation arrays must have equal length")
        if self.n_observations == 0:
            raise ValueError("at least one observation is required")
        if np.any(self.cluster_id < 0) or np.any(
            self.cluster_id >= self.n_clusters
        ):
            raise ValueError("cluster_id is outside [0,n_clusters)")
        if not np.all(np.isfinite(self.covariates)):
            raise ValueError("covariates must be finite")
        if np.any(self.censoring_time <= 0) or not np.all(
            np.isfinite(self.censoring_time)
        ):
            raise ValueError("censoring times must be finite and positive")
        if np.any(self.observation_subject < 0) or np.any(
            self.observation_subject >= self.n_subjects
        ):
            raise ValueError("observation_subject is out of range")
        observation_subject_difference = np.diff(self.observation_subject)
        if np.any(observation_subject_difference < 0):
            raise ValueError("observations must be grouped by subject")
        expected_observation_subject = np.repeat(
            np.arange(self.n_subjects, dtype=np.int64),
            np.diff(self.visit_offsets),
        )
        if not np.array_equal(
            self.observation_subject,
            expected_observation_subject,
        ):
            raise ValueError("visit_offsets and observation_subject disagree")
        if np.any(self.visit_time <= 0) or not np.all(np.isfinite(self.visit_time)):
            raise ValueError("visit times must be finite and positive")
        if np.any(self.panel_count < 0):
            raise ValueError("panel counts cannot be negative")
        same_subject = observation_subject_difference == 0
        if np.any(np.diff(self.visit_time)[same_subject] <= 0):
            raise ValueError("visit times must increase within subject")
        if np.any(np.diff(self.panel_count)[same_subject] < 0):
            raise ValueError("panel counts must be nondecreasing")
        if np.any(
            self.visit_time
            > self.censoring_time[self.observation_subject] + 1e-12
        ):
            raise ValueError("an observation occurs after censoring")

    @classmethod
    def from_panel_count_sample(
        cls,
        sample: PanelCountSample,
        *,
        covariates: FloatArray | None = None,
        scenario_id: str | None = None,
    ) -> WangPanelCountData:
        """Adapt an existing project sample without sharing estimator code.

        By default only the additive covariate is used.  This makes the estimand
        directly comparable to the additive coefficient in the proposed model.
        Callers may supply an explicit ``(n_subjects,p)`` matrix for another
        prespecified comparison.
        """

        sample.validate()
        matrix = (
            np.asarray(sample.additive_covariate, dtype=np.float64)[:, None]
            if covariates is None
            else np.asarray(covariates, dtype=np.float64)
        )
        data = cls(
            scenario_id=(
                f"{sample.config.scenario_id}__wang2024"
                if scenario_id is None
                else scenario_id
            ),
            n_clusters=sample.config.n_clusters,
            cluster_id=np.asarray(sample.cluster_id, dtype=np.int64).copy(),
            covariates=matrix.copy(),
            censoring_time=np.asarray(
                sample.censoring_time, dtype=np.float64
            ).copy(),
            visit_offsets=np.asarray(sample.visit_offsets, dtype=np.int64).copy(),
            observation_subject=np.asarray(
                sample.observation_subject, dtype=np.int64
            ).copy(),
            visit_time=np.asarray(sample.visit_time, dtype=np.float64).copy(),
            panel_count=np.asarray(sample.panel_count, dtype=np.int64).copy(),
        )
        data.validate()
        return data
