from __future__ import annotations

import unittest

import numpy as np

from panel_count_sim.config import (
    CovariateDesign,
    ModelKind,
    ObservationScheme,
    ScenarioConfig,
    preset_scenarios,
)
from panel_count_sim.dgm import (
    baseline_mean,
    cluster_baseline_multipliers,
    cluster_covariate_probabilities,
    fixed_observation_grid,
    simulate_replication,
)


class DataGeneratingProcessTest(unittest.TestCase):
    def test_fixed_grid_sample_is_valid_and_reproducible(self) -> None:
        config = preset_scenarios()["s1_fixed_common"]
        first = simulate_replication(config, master_seed=20260720, replication_id=3)
        second = simulate_replication(config, master_seed=20260720, replication_id=3)

        first.observed.validate()
        for name in (
            "cluster_id",
            "subject_id",
            "additive_covariate",
            "multiplicative_covariate",
            "censoring_time",
            "visit_offsets",
            "observation_subject",
            "visit_order",
            "visit_time",
            "panel_count",
        ):
            np.testing.assert_array_equal(
                getattr(first.observed, name), getattr(second.observed, name)
            )
        np.testing.assert_array_equal(
            first.truth.cluster_frailty, second.truth.cluster_frailty
        )
        np.testing.assert_array_equal(first.truth.dropout_time, second.truth.dropout_time)

        changed = simulate_replication(config, master_seed=20260720, replication_id=4)
        self.assertFalse(
            np.array_equal(first.observed.panel_count, changed.observed.panel_count)
        )

    def test_fixed_visits_are_on_the_common_grid(self) -> None:
        config = preset_scenarios()["s2_fixed_cluster_specific"]
        dataset = simulate_replication(config, master_seed=19, replication_id=0)
        grid = fixed_observation_grid(config)
        self.assertTrue(
            all(np.any(np.isclose(time, grid)) for time in dataset.observed.visit_time)
        )
        self.assertLessEqual(np.unique(dataset.observed.visit_time).size, grid.size)

    def test_randomized_once_grid_is_loaded_as_frozen_design_data(self) -> None:
        realized = (0.54, 1.07, 1.39, 2.03, 2.45, 3.01, 3.41, 3.97, 4.59, 5.0)
        config = ScenarioConfig(
            scenario_id="frozen_common_grid",
            fixed_grid_times=realized,
        )
        np.testing.assert_allclose(fixed_observation_grid(config), realized)

    def test_centered_model_ii_design_preserves_mean_burden(self) -> None:
        config = ScenarioConfig(
            scenario_id="centered_model_ii",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            n_clusters=100,
            cluster_baseline_heterogeneity_delta=0.5,
        )
        multipliers = cluster_baseline_multipliers(config)
        self.assertAlmostEqual(float(multipliers.mean()), 1.0)
        self.assertAlmostEqual(float(multipliers.min()), 0.5)
        self.assertAlmostEqual(float(multipliers.max()), 1.5)

    def test_logit_center_confounding_has_prespecified_endpoint_probabilities(
        self,
    ) -> None:
        config = ScenarioConfig(
            scenario_id="center_confounding",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            covariates=CovariateDesign.CLUSTER_SPECIFIC_BINARY,
            n_clusters=100,
            cluster_baseline_heterogeneity_delta=0.5,
            cluster_covariate_logit_slope=np.log(3.0),
        )
        probabilities = cluster_covariate_probabilities(config)
        self.assertAlmostEqual(float(probabilities[0]), 0.25)
        self.assertAlmostEqual(float(probabilities[-1]), 0.75)
        self.assertAlmostEqual(float(probabilities.mean()), 0.5)

    def test_dropout_preserves_terminal_risk_and_attendance_is_bernoulli(self) -> None:
        config = preset_scenarios()["s1_fixed_common"].with_updates(
            n_clusters=4_000,
            cluster_size=1,
        )
        dataset = simulate_replication(config, master_seed=1701, replication_id=0)
        observed = dataset.observed
        terminal_survival = np.mean(observed.censoring_time == config.tau)
        self.assertLess(abs(terminal_survival - 0.5), 0.03)

        grid = fixed_observation_grid(config)
        for time in grid:
            at_risk = np.count_nonzero(observed.censoring_time >= time)
            attended = np.count_nonzero(np.isclose(observed.visit_time, time))
            self.assertGreater(at_risk, 0)
            self.assertLess(
                abs(attended / at_risk - config.fixed_grid_attendance_probability),
                0.04,
            )

    def test_deterministic_attendance_keeps_every_eligible_grid_visit(self) -> None:
        config = preset_scenarios()[
            "s1_fixed_common_deterministic_attendance"
        ]
        dataset = simulate_replication(config, master_seed=81, replication_id=0)
        grid = fixed_observation_grid(config)
        for subject_index, censoring_time in enumerate(
            dataset.observed.censoring_time
        ):
            expected = grid[grid <= censoring_time]
            observed = dataset.observed.visit_time[
                dataset.observed.subject_slice(subject_index)
            ]
            np.testing.assert_array_equal(observed, expected)

    def test_random_panel_is_not_restricted_to_fixed_grid(self) -> None:
        presets = preset_scenarios()
        for scenario_id in (
            "s5_random_panel_sensitivity",
            "s5_random_panel_cluster_specific",
        ):
            with self.subTest(scenario_id=scenario_id):
                config = presets[scenario_id]
                dataset = simulate_replication(config, master_seed=91, replication_id=1)
                dataset.observed.validate()
                grid = fixed_observation_grid(config)
                off_grid = [
                    time
                    for time in dataset.observed.visit_time
                    if not np.any(np.isclose(time, grid))
                ]
                self.assertGreater(len(off_grid), 0)

    def test_normalized_baseline_has_requested_endpoint(self) -> None:
        config = preset_scenarios()["s1_fixed_common_quadratic"]
        value = baseline_mean(np.array([config.tau]), config)[0]
        self.assertAlmostEqual(value, config.baseline_scale * config.tau)

    def test_grid_step_baseline_uses_right_continuous_interpolation(self) -> None:
        config = ScenarioConfig(
            scenario_id="grid_step_baseline",
            baseline_target_is_step=True,
            enforce_strict_mean_validity=False,
        )
        values = baseline_mean(
            np.array([0.0, 0.49, 0.5, 0.75, 1.0]),
            config,
        )
        np.testing.assert_allclose(values, [0.0, 0.0, 0.5, 0.5, 1.0])

    def test_empirical_marginal_mean_matches_model(self) -> None:
        config = ScenarioConfig(
            scenario_id="mean_check",
            n_clusters=8_000,
            cluster_size=1,
            n_grid_points=2,
            beta=0.0,
            gamma=0.0,
            cluster_frailty_variance=0.5,
        )
        dataset = simulate_replication(config, master_seed=41, replication_id=0)
        target_time = config.tau / 2
        positions = np.flatnonzero(np.isclose(dataset.observed.visit_time, target_time))
        observed_mean = dataset.observed.panel_count[positions].mean()
        target = baseline_mean(np.array([target_time]), config)[0]
        self.assertLess(abs(observed_mean - target), 0.08)

    def test_shared_frailty_induces_within_cluster_dependence(self) -> None:
        config = ScenarioConfig(
            scenario_id="correlation_check",
            n_clusters=2_000,
            cluster_size=2,
            n_grid_points=2,
            beta=0.0,
            gamma=0.0,
            cluster_frailty_variance=1.0,
            fixed_grid_attendance_probability=1.0,
        )
        dataset = simulate_replication(config, master_seed=52, replication_id=0)
        first_visit_positions = dataset.observed.visit_offsets[:-1]
        counts = dataset.observed.panel_count[first_visit_positions].reshape(-1, 2)
        correlation = np.corrcoef(counts[:, 0], counts[:, 1])[0, 1]
        self.assertGreater(correlation, 0.25)

    def test_cluster_specific_covariates_and_baseline_increase_with_cluster(self) -> None:
        config = ScenarioConfig(
            scenario_id="cluster_gradient_check",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            covariates=CovariateDesign.CLUSTER_SPECIFIC_BINARY,
            observation_scheme=ObservationScheme.FIXED_GRID,
            n_clusters=400,
            cluster_size=10,
        )
        dataset = simulate_replication(config, master_seed=63, replication_id=0)
        additive = dataset.observed.additive_covariate.reshape(config.n_clusters, -1)
        first_quarter = additive[:100].mean()
        last_quarter = additive[-100:].mean()
        self.assertGreater(last_quarter - first_quarter, 0.2)
        self.assertGreater(
            dataset.truth.cluster_baseline_multiplier[-1],
            dataset.truth.cluster_baseline_multiplier[0],
        )

    def test_literature_calibration_event_burdens_hit_target_ranges(self) -> None:
        presets = preset_scenarios()
        low = simulate_replication(
            presets["s6_fixed_literature_low_burden"],
            master_seed=20260720,
            replication_id=0,
        )
        moderate = simulate_replication(
            presets["s6_fixed_literature_moderate_burden"],
            master_seed=20260720,
            replication_id=0,
        )

        def average_last_marginal_mean(dataset):
            has_visit = np.diff(dataset.observed.visit_offsets) > 0
            positions = dataset.observed.visit_offsets[1:][has_visit] - 1
            return dataset.truth.marginal_mean_at_visits[positions].mean()

        self.assertTrue(1 <= average_last_marginal_mean(low) <= 3)
        self.assertTrue(3 <= average_last_marginal_mean(moderate) <= 8)


if __name__ == "__main__":
    unittest.main()
