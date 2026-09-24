from __future__ import annotations

import unittest

import numpy as np

from panel_count_sim.benchmarks.wang_2024 import (
    WangBaselineModel,
    WangBaselineShape,
    WangCovariateDesign,
    WangPanelCountData,
    WangSimulationDesign,
    fit_wang_2024,
    fit_wang_2024_project_sample,
    simulate_wang_2024_replication,
)
from panel_count_sim.config import (
    AIPWCorrectness,
    BaselineKind,
    ModelKind,
    ObservationScheme,
    ScenarioConfig,
)
from panel_count_sim.dgm import simulate_replication
from panel_count_sim.estimators.benchmark import FitOptions, fit_panel_count_model
from panel_count_sim.reporting.wang_2024_tables import (
    _main_table,
    _supplement_table,
)
from panel_count_sim.simulation.aipw_dgm import (
    AIPWDesign,
    generate_aipw_dataset,
)


class Wang2024BenchmarkTest(unittest.TestCase):
    def test_original_dgm_is_reproducible_and_structurally_valid(self) -> None:
        design = WangSimulationDesign(
            scenario_id="wang24_m2_linear_n40_m5",
            model=WangBaselineModel.CLUSTER_SPECIFIC,
            baseline_shape=WangBaselineShape.LINEAR,
            n_clusters=40,
            cluster_size=5,
            beta=(1.0,),
            cluster_effect_variance=0.25,
            covariate_design=WangCovariateDesign.CLUSTER_SPECIFIC,
        )
        first = simulate_wang_2024_replication(
            design,
            master_seed=90210,
            replication_id=3,
        )
        second = simulate_wang_2024_replication(
            design,
            master_seed=90210,
            replication_id=3,
        )

        np.testing.assert_array_equal(
            first.observed.panel_count,
            second.observed.panel_count,
        )
        np.testing.assert_allclose(
            first.observed.visit_time,
            second.observed.visit_time,
        )
        np.testing.assert_allclose(
            first.truth.cluster_baseline_multiplier[[0, -1]],
            np.array([0.625, 5.5]),
        )
        self.assertTrue(
            np.all(
                first.observed.visit_time
                <= first.observed.censoring_time[
                    first.observed.observation_subject
                ]
            )
        )

    def test_common_and_cluster_specific_estimators_recover_beta(self) -> None:
        cases = (
            WangBaselineModel.COMMON,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )
        for model in cases:
            with self.subTest(model=model):
                design = WangSimulationDesign(
                    scenario_id=f"wang24_{model.value}_recovery",
                    model=model,
                    baseline_shape=WangBaselineShape.LINEAR,
                    n_clusters=500,
                    cluster_size=8,
                    beta=(1.0,),
                    cluster_effect_variance=0.25,
                )
                dataset = simulate_wang_2024_replication(
                    design,
                    master_seed=551,
                    replication_id=0,
                )
                result = fit_wang_2024(dataset.observed, model)

                self.assertTrue(
                    result.diagnostics.success,
                    result.diagnostics.message,
                )
                self.assertGreater(result.standard_error[0], 0)
                self.assertLess(
                    abs(result.estimate[0] - 1.0),
                    2.5 * result.standard_error[0],
                )
                self.assertLess(
                    result.diagnostics.score_infinity_norm,
                    1e-10,
                )
                inverse = np.linalg.inv(result.sensitivity)
                expected_covariance = (
                    inverse
                    @ (result.cluster_influence.T @ result.cluster_influence)
                    @ inverse.T
                    / design.n_clusters**2
                )
                np.testing.assert_allclose(
                    result.covariance,
                    expected_covariance,
                    rtol=1e-12,
                    atol=1e-12,
                )
                if model is WangBaselineModel.COMMON:
                    self.assertIsNotNone(result.baseline)
                    assert result.baseline is not None
                    self.assertTrue(
                        np.all(np.diff(result.baseline.monotone_values) >= 0)
                    )
                    self.assertTrue(
                        np.all(result.baseline.monotone_values >= 0)
                    )
                else:
                    self.assertIsNone(result.baseline)

    def test_independent_point_estimate_matches_nested_project_estimator(self) -> None:
        config = ScenarioConfig(
            scenario_id="wang_adapter_cross_check",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            observation_scheme=ObservationScheme.RANDOM_PANEL,
            baseline=BaselineKind.LINEAR,
            n_clusters=120,
            cluster_size=5,
            beta=0.6,
            gamma=0.0,
            cluster_frailty_variance=0.25,
            observation_rate=1.0,
        )
        sample = simulate_replication(
            config,
            master_seed=1103,
            replication_id=0,
        ).observed
        project_fit = fit_panel_count_model(
            sample,
            config.model,
            options=FitOptions(fixed_gamma=0.0),
        )
        wang_data = WangPanelCountData.from_panel_count_sample(sample)
        wang_fit = fit_wang_2024(
            wang_data,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )

        self.assertTrue(project_fit.diagnostics.solver_converged)
        self.assertTrue(wang_fit.diagnostics.success)
        np.testing.assert_allclose(
            wang_fit.estimate,
            np.array([project_fit.beta]),
            rtol=1e-8,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            wang_fit.covariance,
            project_fit.covariance[:1, :1],
            rtol=1e-8,
            atol=1e-8,
        )

    def test_model_ii_detects_missing_within_cluster_rank(self) -> None:
        data = WangPanelCountData(
            scenario_id="rank_failure",
            n_clusters=3,
            cluster_id=np.array([0, 1, 2], dtype=np.int64),
            covariates=np.array([[0.0], [1.0], [0.0]]),
            censoring_time=np.ones(3),
            visit_offsets=np.array([0, 1, 2, 3], dtype=np.int64),
            observation_subject=np.array([0, 1, 2], dtype=np.int64),
            visit_time=np.array([1.0, 1.0, 1.0]),
            panel_count=np.array([0, 1, 0], dtype=np.int64),
        )
        result = fit_wang_2024(
            data,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )

        self.assertFalse(result.diagnostics.identified)
        self.assertFalse(result.diagnostics.success)
        self.assertTrue(np.all(np.isnan(result.covariance)))

    def test_project_adapter_runs_on_fixed_grid_informative_attendance(self) -> None:
        design = AIPWDesign(
            design_version="wang_same_data_adapter_test",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.PROPENSITY_CORRECT,
            n_clusters=80,
            cluster_size=5,
            grid=(0.8, 1.7, 2.9, 4.0, 5.1, 6.0),
        )
        generated = generate_aipw_dataset(
            design,
            np.random.default_rng(661),
        )
        result = fit_wang_2024_project_sample(
            generated.observed,
            WangBaselineModel.CLUSTER_SPECIFIC,
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertEqual(result.estimate.shape, (1,))
        self.assertTrue(np.all(np.isfinite(result.standard_error)))

    def test_publication_tables_keep_methods_as_adjacent_column_groups(self) -> None:
        rows = []
        for cell in (
            "W24-CAL-NONINFORMATIVE",
            "W24-P-INFORMATIVE",
            "W24-Q-INFORMATIVE",
        ):
            for method, parameter in (
                ("AIPW-II", "beta"),
                ("AIPW-II", "gamma"),
                ("Wang-II", "beta"),
            ):
                rows.append(
                    {
                        "cell": cell,
                        "method": method,
                        "parameter": parameter,
                        "truth": "0.35" if parameter == "beta" else "0.336",
                        "Bias": "0.001",
                        "MCSD": "0.05",
                        "AvgSE": "0.05",
                        "CP": "0.95",
                    }
                )

        main = _main_table(rows)
        supplement = _supplement_table(rows)
        for rendered in (main, supplement):
            self.assertIn(
                r"\multicolumn{3}{c}{AIPW-II}",
                rendered,
            )
            self.assertIn(
                r"\multicolumn{3}{c}{Wang-II}",
                rendered,
            )
        self.assertIn("Attendance & Branch & Par.", main)
        self.assertIn("Panel A. Formal common-scope calibration", main)
        self.assertIn(
            "Panel B. Descriptive informative-attendance stress tests",
            main,
        )
        self.assertIn(
            r"Panel A. Directly comparable additive coefficient $\beta$",
            supplement,
        )
        self.assertIn(
            r"Panel B. AIPW-II multiplicative coefficient $\gamma$",
            supplement,
        )
        self.assertIn(r"$\gamma$", supplement)
        self.assertNotIn("-- & -- & --", supplement)


if __name__ == "__main__":
    unittest.main()
