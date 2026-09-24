from __future__ import annotations

import unittest

from panel_count_sim.config import (
    BaselineKind,
    CovariateDesign,
    ModelKind,
    ObservationScheme,
    ScenarioConfig,
    preset_scenarios,
)


class ScenarioConfigTest(unittest.TestCase):
    def test_all_presets_validate_and_have_unique_keys(self) -> None:
        presets = preset_scenarios()
        self.assertGreaterEqual(len(presets), 11)
        self.assertEqual(set(presets), {item.scenario_id for item in presets.values()})
        for config in presets.values():
            config.validate()
            self.assertGreater(config.minimum_marginal_rate(), 0)
            self.assertGreater(config.administrative_survival_probability, 0)

    def test_dropout_and_attendance_defaults_match_the_design(self) -> None:
        presets = preset_scenarios()
        common = presets["s1_fixed_common"]
        deterministic = presets["s1_fixed_common_deterministic_attendance"]
        self.assertEqual(common.dropout_lower_fraction, 0.5)
        self.assertEqual(common.dropout_upper_fraction, 1.5)
        self.assertEqual(common.administrative_survival_probability, 0.5)
        self.assertEqual(common.fixed_grid_attendance_probability, 0.8)
        self.assertEqual(deterministic.fixed_grid_attendance_probability, 1.0)

    def test_round_trip_serialization(self) -> None:
        original = preset_scenarios()["s3_fixed_cluster_confounding"]
        restored = ScenarioConfig.from_dict(original.to_dict())
        self.assertEqual(original, restored)

    def test_legacy_serialization_omits_version_two_design_fields(self) -> None:
        serialized = preset_scenarios()["s1_fixed_common"].to_dict()
        self.assertNotIn("fixed_grid_times", serialized)
        self.assertNotIn("cluster_baseline_heterogeneity_delta", serialized)
        self.assertNotIn("cluster_covariate_logit_slope", serialized)

    def test_version_two_design_fields_round_trip(self) -> None:
        original = ScenarioConfig(
            scenario_id="model_ii_core",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            covariates=CovariateDesign.CLUSTER_SPECIFIC_BINARY,
            n_grid_points=3,
            fixed_grid_times=(0.6, 1.8, 5.0),
            cluster_baseline_heterogeneity_delta=0.5,
            cluster_covariate_logit_slope=1.2,
        )
        restored = ScenarioConfig.from_dict(original.to_dict())
        self.assertEqual(original, restored)

    def test_explicit_fixed_grid_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            ScenarioConfig(
                scenario_id="unordered_grid",
                n_grid_points=3,
                fixed_grid_times=(0.5, 0.5, 5.0),
            )
        with self.assertRaisesRegex(ValueError, "exactly n_grid_points"):
            ScenarioConfig(
                scenario_id="wrong_grid_length",
                fixed_grid_times=(0.5, 5.0),
            )

    def test_centered_heterogeneity_requires_model_ii(self) -> None:
        with self.assertRaisesRegex(ValueError, "cluster-specific model"):
            ScenarioConfig(
                scenario_id="invalid_common_heterogeneity",
                cluster_baseline_heterogeneity_delta=0.25,
            )

    def test_exact_quadratic_is_explicit_boundary_sensitivity(self) -> None:
        with self.assertRaisesRegex(ValueError, "strict mean-validity"):
            ScenarioConfig(
                scenario_id="invalid_quadratic",
                baseline=BaselineKind.QUADRATIC,
            )

        boundary = ScenarioConfig(
            scenario_id="boundary_quadratic",
            baseline=BaselineKind.QUADRATIC,
            enforce_strict_mean_validity=False,
        )
        self.assertEqual(boundary.minimum_marginal_rate(), 0)

    def test_negative_beta_rejected_for_unbounded_additive_covariate(self) -> None:
        with self.assertRaisesRegex(ValueError, "folded-normal"):
            ScenarioConfig(
                scenario_id="invalid_negative_beta",
                beta=-0.25,
                covariates=CovariateDesign.FOLDED_NORMAL_BINARY,
            )

    def test_grid_step_target_requires_fixed_grid(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires fixed-grid"):
            ScenarioConfig(
                scenario_id="invalid_random_step_target",
                observation_scheme=ObservationScheme.RANDOM_PANEL,
                baseline_target_is_step=True,
                enforce_strict_mean_validity=False,
            )

    def test_dropout_must_leave_positive_terminal_risk(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceed one"):
            ScenarioConfig(
                scenario_id="terminal_risk_degenerates",
                dropout_upper_fraction=1.0,
            )

    def test_fixed_grid_attendance_probability_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "attendance_probability"):
            ScenarioConfig(
                scenario_id="invalid_attendance",
                fixed_grid_attendance_probability=0.0,
            )


if __name__ == "__main__":
    unittest.main()
