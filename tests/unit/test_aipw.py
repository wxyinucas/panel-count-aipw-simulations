"""Theory-facing unit tests for the fixed-anchor AIPW estimators."""

from __future__ import annotations

import unittest

import numpy as np

from panel_count_sim.config import ModelKind, ScenarioConfig
from panel_count_sim.dgm import PanelCountSample
from panel_count_sim.estimators.aipw import (
    fit_aipw,
    model_ii_full_centered_score,
    model_ii_full_pair_score,
)


def _theory_conforming_sample(
    model: ModelKind,
    *,
    seed: int,
    n_clusters: int = 80,
    attendance_probability: float = 0.8,
) -> PanelCountSample:
    """Generate a small fixed-anchor sample outside the legacy benchmark DGM."""

    rng = np.random.default_rng(seed)
    cluster_size = 4
    grid = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    beta = 0.35
    gamma = np.log(1.4)
    config = ScenarioConfig(
        scenario_id=f"aipw_unit_{model.value}",
        model=model,
        n_clusters=n_clusters,
        cluster_size=cluster_size,
        tau=3.0,
        beta=beta,
        gamma=gamma,
        cluster_frailty_variance=0.0,
        subject_frailty_variance=0.0,
        fixed_grid_times=tuple(grid),
        n_grid_points=grid.size,
        fixed_grid_attendance_probability=attendance_probability,
    )
    n_subjects = config.n_subjects
    cluster_id = np.repeat(np.arange(n_clusters), cluster_size).astype(np.int64)
    subject_id = np.tile(np.arange(cluster_size), n_clusters).astype(np.int64)
    additive = rng.binomial(1, 0.5, n_subjects).astype(np.float64)
    multiplicative = rng.binomial(1, 0.5, n_subjects).astype(np.float64)
    h = np.exp(gamma * multiplicative)
    if model is ModelKind.COMMON_BASELINE:
        center_multiplier = np.ones(n_clusters, dtype=np.float64)
    else:
        center_multiplier = np.linspace(0.75, 1.25, n_clusters)

    latent = np.zeros((n_subjects, grid.size), dtype=np.int64)
    for subject in range(n_subjects):
        baseline_rate = h[subject] * center_multiplier[cluster_id[subject]]
        mean_increment = beta * additive[subject] + baseline_rate
        latent[subject] = np.cumsum(
            rng.poisson(mean_increment, size=grid.size)
        )

    attendance = np.ones((n_subjects, grid.size), dtype=bool)
    attendance[:, 1:] = rng.binomial(
        1, attendance_probability, size=(n_subjects, grid.size - 1)
    ).astype(bool)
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

    sample = PanelCountSample(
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
    sample.validate()
    return sample


class AIPWEstimatorTests(unittest.TestCase):
    def test_model_ii_pair_identity(self) -> None:
        sample = _theory_conforming_sample(
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
            seed=10,
            n_clusters=12,
            attendance_probability=1.0,
        )
        theta = np.array([sample.config.beta, sample.config.gamma])
        np.testing.assert_allclose(
            model_ii_full_pair_score(sample, theta),
            model_ii_full_centered_score(sample, theta),
            rtol=1e-11,
            atol=1e-11,
        )

    def test_aipw_i_full_stack_and_projected_sandwich(self) -> None:
        sample = _theory_conforming_sample(
            ModelKind.COMMON_BASELINE, seed=11
        )
        result = fit_aipw(sample)
        self.assertEqual(result.method_name, "AIPW-I")
        self._assert_valid_fit(result, sample.config.n_clusters)
        np.testing.assert_allclose(
            result.estimate,
            [sample.config.beta, sample.config.gamma],
            atol=0.25,
        )
        self.assertIsNotNone(result.baseline)
        assert result.baseline is not None
        np.testing.assert_allclose(result.baseline.times, [1.0, 2.0, 3.0])
        self.assertTrue(np.all(np.isfinite(result.baseline.denominators)))
        self.assertTrue(np.all(result.baseline.denominators > 0.0))
        self.assertTrue(np.all(np.diff(result.baseline.monotone_values) >= 0))
        np.testing.assert_allclose(
            result.baseline.monotone_values,
            result.baseline.times,
            atol=0.35,
        )

    def test_aipw_ii_full_stack_and_projected_sandwich(self) -> None:
        sample = _theory_conforming_sample(
            ModelKind.CLUSTER_SPECIFIC_BASELINE, seed=12
        )
        result = fit_aipw(sample)
        self.assertEqual(result.method_name, "AIPW-II")
        self._assert_valid_fit(result, sample.config.n_clusters)
        np.testing.assert_allclose(
            result.estimate,
            [sample.config.beta, sample.config.gamma],
            atol=0.3,
        )

    def test_missing_anchor_is_rejected(self) -> None:
        sample = _theory_conforming_sample(
            ModelKind.COMMON_BASELINE, seed=13, n_clusters=8
        )
        first_subject_slice = sample.subject_slice(0)
        keep = np.ones(sample.n_observations, dtype=bool)
        keep[first_subject_slice.start] = False
        offsets = sample.visit_offsets.copy()
        offsets[1:] -= 1
        orders = sample.visit_order[keep].copy()
        orders[: first_subject_slice.stop - first_subject_slice.start - 1] -= 1
        with self.assertRaisesRegex(ValueError, "fully observed first-visit anchor"):
            fit_aipw(
                PanelCountSample(
                    config=sample.config,
                    cluster_id=sample.cluster_id,
                    subject_id=sample.subject_id,
                    additive_covariate=sample.additive_covariate,
                    multiplicative_covariate=sample.multiplicative_covariate,
                    censoring_time=sample.censoring_time,
                    visit_offsets=offsets,
                    observation_subject=sample.observation_subject[keep],
                    visit_order=orders,
                    visit_time=sample.visit_time[keep],
                    panel_count=sample.panel_count[keep],
                )
            )

    def _assert_valid_fit(self, result: object, n_clusters: int) -> None:
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertLess(result.diagnostics.score_infinity_norm, 1e-7)
        self.assertTrue(np.all(np.isfinite(result.covariance)))
        np.testing.assert_allclose(result.covariance, result.covariance.T)
        np.testing.assert_allclose(
            result.raw_meat,
            result.cluster_stack.T @ result.cluster_stack / n_clusters,
        )
        expected_covariance = (
            result.projected_cluster_influence.T
            @ result.projected_cluster_influence
            / n_clusters**2
        )
        np.testing.assert_allclose(result.covariance, expected_covariance)
        theta_jacobian = result.jacobian[:2, :2]
        theta_inverse = np.linalg.inv(theta_jacobian)
        expected_unprofiled = (
            theta_inverse
            @ result.raw_meat[:2, :2]
            @ theta_inverse.T
            / n_clusters
        )
        np.testing.assert_allclose(
            result.unprofiled_theta_covariance, expected_unprofiled
        )


if __name__ == "__main__":
    unittest.main()
