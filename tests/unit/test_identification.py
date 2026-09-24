from __future__ import annotations

import json
from dataclasses import asdict, replace
import unittest

import numpy as np

from panel_count_sim.estimators.benchmark import FitOptions
from panel_count_sim.validation.identification import (
    CoreIdentificationPreflightControls,
    IdentificationPreflightControls,
    IdentificationPreflightResult,
    run_identification_preflight,
)
from panel_count_sim.config import (
    ModelKind,
    PopulationIdentificationStatus,
    preset_scenarios,
)


class PopulationIdentificationPreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.controls = IdentificationPreflightControls(
            clusters_per_batch=300,
            n_batches=3,
            grid_points_per_parameter=3,
            minimum_singular_value_tolerance=1e-4,
        )

    def test_common_dgm_reports_reproducible_population_diagnostics(self) -> None:
        config = preset_scenarios()["s1_fixed_common"]
        first = run_identification_preflight(
            config,
            controls=self.controls,
            master_seed=7,
        )
        second = run_identification_preflight(
            config,
            controls=self.controls,
            master_seed=7,
        )

        self.assertEqual(
            first.status,
            PopulationIdentificationStatus.NUMERICALLY_SUPPORTED,
        )
        self.assertEqual(first.candidate_roots, second.candidate_roots)
        self.assertFalse(first.competing_roots)
        self.assertTrue(first.truth_score_compatible_with_zero)
        self.assertEqual(first.failed_start_count, 0)
        self.assertEqual(first.total_start_count, 9)
        self.assertGreater(first.minimum_singular_value, 0)
        self.assertGreater(
            first.minimum_grid_score_norm_outside_truth_neighborhood,
            0,
        )
        self.assertEqual(first.scenario_config, config)
        self.assertIsNone(first.fixed_beta)
        self.assertIsNone(first.fixed_gamma)
        np.testing.assert_allclose(first.sensitivity, second.sensitivity)
        serialized = first.to_dict()
        self.assertEqual(serialized["scenario_config"], config.to_dict())
        json.dumps(serialized)
        restored = IdentificationPreflightResult.from_dict(serialized)
        self.assertEqual(restored.controls, first.controls)

        core_controls = CoreIdentificationPreflightControls(
            **{
                **asdict(self.controls),
                "minimum_singular_value_mc_standard_error_multiplier": 4.0,
            }
        )
        core_result = replace(first, controls=core_controls)
        core_serialized = core_result.to_dict()
        core_restored = IdentificationPreflightResult.from_dict(core_serialized)
        self.assertIsInstance(
            core_restored.controls,
            CoreIdentificationPreflightControls,
        )
        self.assertEqual(core_restored.controls, core_controls)

    def test_restricted_preflight_uses_projected_dimension(self) -> None:
        config = preset_scenarios()["s1_fixed_common"].with_updates(gamma=0.0)
        result = run_identification_preflight(
            config,
            fit_options=FitOptions(fixed_gamma=0.0),
            controls=self.controls,
            master_seed=11,
        )
        self.assertEqual(result.free_parameter_names, ("beta",))
        self.assertEqual(result.sensitivity.shape, (1, 1))
        self.assertEqual(result.total_start_count, 3)

    def test_preflight_rejects_misspecified_model_or_restriction(self) -> None:
        config = preset_scenarios()["s2_fixed_cluster_specific"]
        with self.assertRaisesRegex(ValueError, "specification-compatible"):
            run_identification_preflight(
                config,
                ModelKind.COMMON_BASELINE,
                controls=self.controls,
            )

        common = preset_scenarios()["s1_fixed_common"]
        with self.assertRaisesRegex(ValueError, "fixed gamma"):
            run_identification_preflight(
                common,
                fit_options=FitOptions(fixed_gamma=0.0),
                controls=self.controls,
            )


if __name__ == "__main__":
    unittest.main()
