from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

from panel_count_sim.cli import main


class CommandLineInterfaceTest(unittest.TestCase):
    def test_misspecified_restriction_has_json_serializable_theory_scope(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "--scenario",
                    "s1_fixed_common",
                    "--replication",
                    "0",
                    "--fit",
                    "--fixed-gamma",
                    "0",
                ]
            )

        self.assertEqual(exit_code, 0)
        document = json.loads(output.getvalue())
        scope = document["fits"]["common_baseline"]["theory_scope"]
        self.assertTrue(scope["baseline_structure_compatible"])
        self.assertFalse(scope["parameter_restriction_compatible"])
        self.assertFalse(scope["model_specification_compatible"])
        self.assertFalse(scope["regression_asymptotics_within_scope"])
        self.assertTrue(scope["fixed_grid_condition"])
        self.assertFalse(scope["step_baseline_condition"])
        self.assertEqual(scope["population_identification_status"], "pending")
        self.assertFalse(scope["baseline_gridpoint_consistency_within_scope"])
        self.assertFalse(scope["baseline_uniform_curve_consistency_within_scope"])
        self.assertFalse(scope["sandwich_consistency_within_scope"])

    def test_preflight_is_machine_readable_and_updates_theory_scope(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "--scenario",
                    "s1_fixed_common",
                    "--preflight",
                    "--preflight-seed",
                    "7",
                    "--preflight-clusters-per-batch",
                    "300",
                    "--preflight-batches",
                    "3",
                    "--preflight-grid-points",
                    "3",
                    "--fit",
                ]
            )

        self.assertEqual(exit_code, 0)
        document = json.loads(output.getvalue())
        preflight = document["population_identification_preflight"][
            "common_baseline"
        ]
        self.assertEqual(preflight["status"], "numerically_supported")
        self.assertGreater(preflight["minimum_singular_value"], 0)
        scope = document["fits"]["common_baseline"]["theory_scope"]
        self.assertEqual(
            scope["population_identification_status"],
            "numerically_supported",
        )
        self.assertTrue(scope["regression_asymptotics_within_scope"])
        self.assertTrue(scope["baseline_gridpoint_consistency_within_scope"])
        self.assertFalse(scope["baseline_uniform_curve_consistency_within_scope"])
        self.assertTrue(scope["sandwich_consistency_within_scope"])


if __name__ == "__main__":
    unittest.main()
