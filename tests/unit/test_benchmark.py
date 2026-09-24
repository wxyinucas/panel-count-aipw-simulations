from __future__ import annotations

from math import log
import unittest

import numpy as np

from panel_count_sim.estimators.benchmark import (
    FitOptions,
    _cluster_score_quantities,
    _prepare_data,
    _risk_set_quantities,
    _score,
    fit_panel_count_model,
)
from panel_count_sim.dgm import baseline_mean, simulate_replication
from panel_count_sim.validation.identification import (
    IdentificationPreflightControls,
    run_identification_preflight,
)
from panel_count_sim.config import (
    ModelKind,
    ScenarioConfig,
    preset_scenarios,
)


class EstimationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        presets = preset_scenarios()
        cls.common_config = presets["s1_fixed_common"].with_updates(
            n_clusters=400,
            cluster_size=6,
        )
        cls.common_sample = simulate_replication(
            cls.common_config,
            master_seed=771,
            replication_id=0,
        ).observed
        cls.cluster_config = presets["s2_fixed_cluster_specific"].with_updates(
            n_clusters=400,
            cluster_size=6,
        )
        cls.cluster_sample = simulate_replication(
            cls.cluster_config,
            master_seed=771,
            replication_id=0,
        ).observed
        cls.preflight_controls = IdentificationPreflightControls(
            clusters_per_batch=300,
            n_batches=3,
            grid_points_per_parameter=3,
            minimum_singular_value_tolerance=1e-4,
        )
        cls.common_preflight = run_identification_preflight(
            cls.common_config,
            controls=cls.preflight_controls,
            master_seed=71,
        )
        cls.cluster_preflight = run_identification_preflight(
            cls.cluster_config,
            controls=cls.preflight_controls,
            master_seed=72,
        )

    def test_common_model_recovers_parameters_and_reports_theory_scope(self) -> None:
        result = fit_panel_count_model(
            self.common_sample,
            identification_preflight=self.common_preflight,
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        self.assertIs(result.identification_preflight, self.common_preflight)
        scope = result.diagnostics.theory_scope
        self.assertTrue(scope.model_specification_compatible)
        self.assertTrue(scope.regression_asymptotics_within_scope)
        self.assertTrue(scope.fixed_grid_condition)
        self.assertFalse(scope.step_baseline_condition)
        self.assertTrue(scope.baseline_gridpoint_consistency_within_scope)
        self.assertFalse(scope.baseline_uniform_curve_consistency_within_scope)
        self.assertTrue(scope.sandwich_consistency_within_scope)
        self.assertLess(abs(result.beta - self.common_config.beta), 0.08)
        self.assertLess(abs(result.gamma - self.common_config.gamma), 0.06)
        self.assertLess(result.diagnostics.score_infinity_norm, 1e-8)
        self.assertTrue(np.all(np.isfinite(result.standard_error)))
        self.assertTrue(np.all(result.standard_error > 0))
        np.testing.assert_allclose(result.covariance, result.covariance.T)
        self.assertEqual(
            result.cluster_influence.shape,
            (self.common_config.n_clusters, 2),
        )

        baseline = result.baseline
        self.assertIsNotNone(baseline)
        assert baseline is not None
        self.assertTrue(np.all(np.diff(baseline.monotone_values) >= 0))
        self.assertTrue(np.all(baseline.monotone_values >= 0))
        truth = baseline_mean(baseline.times, self.common_config)
        root_mean_squared_error = np.sqrt(
            np.mean(np.square(baseline.monotone_values - truth))
        )
        self.assertLess(root_mean_squared_error, 0.35)
        self.assertEqual(result.diagnostics.zero_baseline_denominators, 0)
        self.assertEqual(result.diagnostics.mean_validity_violations, 0)

    def test_cluster_specific_model_recovers_parameters_without_baseline(self) -> None:
        result = fit_panel_count_model(
            self.cluster_sample,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
            identification_preflight=self.cluster_preflight,
        )

        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        scope = result.diagnostics.theory_scope
        self.assertTrue(scope.model_specification_compatible)
        self.assertTrue(scope.regression_asymptotics_within_scope)
        self.assertIsNone(scope.baseline_gridpoint_consistency_within_scope)
        self.assertIsNone(scope.baseline_uniform_curve_consistency_within_scope)
        self.assertTrue(scope.sandwich_consistency_within_scope)
        self.assertLess(abs(result.beta - self.cluster_config.beta), 0.08)
        self.assertLess(abs(result.gamma - self.cluster_config.gamma), 0.04)
        self.assertIsNone(result.baseline)
        self.assertLess(result.diagnostics.score_infinity_norm, 1e-8)
        self.assertTrue(np.all(result.standard_error > 0))
        self.assertTrue(np.all(np.isfinite(result.naive_standard_error)))

    def test_preflight_evidence_must_match_the_fitted_problem(self) -> None:
        with self.assertRaisesRegex(ValueError, "scenario config"):
            fit_panel_count_model(
                self.common_sample,
                identification_preflight=self.cluster_preflight,
            )
        with self.assertRaisesRegex(ValueError, "fitted model"):
            fit_panel_count_model(
                self.common_sample,
                ModelKind.CLUSTER_SPECIFIC_BASELINE,
                identification_preflight=self.common_preflight,
            )
        with self.assertRaisesRegex(ValueError, "fixed gamma"):
            fit_panel_count_model(
                self.common_sample,
                options=FitOptions(fixed_gamma=0.0),
                identification_preflight=self.common_preflight,
            )

    def test_rounded_restriction_uses_the_preflight_comparison_rule(self) -> None:
        rounded_gamma = round(self.common_config.gamma, 12)
        options = FitOptions(fixed_gamma=rounded_gamma)
        preflight = run_identification_preflight(
            self.common_config,
            fit_options=options,
            controls=self.preflight_controls,
            master_seed=75,
        )
        result = fit_panel_count_model(
            self.common_sample,
            options=options,
            identification_preflight=preflight,
        )

        self.assertTrue(
            result.diagnostics.theory_scope.parameter_restriction_compatible
        )
        self.assertTrue(
            result.diagnostics.theory_scope.regression_asymptotics_within_scope
        )

    def test_additive_and_multiplicative_restricted_fits(self) -> None:
        base = preset_scenarios()["s1_fixed_common"].with_updates(
            n_clusters=300,
            cluster_size=6,
        )
        additive_config = base.with_updates(scenario_id="additive_only", gamma=0.0)
        additive_sample = simulate_replication(
            additive_config,
            master_seed=912,
            replication_id=0,
        ).observed
        additive = fit_panel_count_model(
            additive_sample,
            ModelKind.COMMON_BASELINE,
            options=FitOptions(fixed_gamma=0.0),
        )
        self.assertTrue(additive.diagnostics.success)
        self.assertLess(abs(additive.beta - additive_config.beta), 0.08)
        self.assertEqual(additive.gamma, 0.0)
        self.assertEqual(additive.standard_error[1], 0.0)
        self.assertTrue(
            additive.diagnostics.theory_scope.parameter_restriction_compatible
        )

        multiplicative_config = base.with_updates(
            scenario_id="multiplicative_only",
            beta=0.0,
        )
        multiplicative_sample = simulate_replication(
            multiplicative_config,
            master_seed=912,
            replication_id=0,
        ).observed
        multiplicative = fit_panel_count_model(
            multiplicative_sample,
            ModelKind.COMMON_BASELINE,
            options=FitOptions(fixed_beta=0.0),
        )
        self.assertTrue(multiplicative.diagnostics.success)
        self.assertEqual(multiplicative.beta, 0.0)
        self.assertLess(abs(multiplicative.gamma - log(1.5)), 0.06)
        self.assertEqual(multiplicative.standard_error[0], 0.0)
        self.assertTrue(
            multiplicative.diagnostics.theory_scope.parameter_restriction_compatible
        )

        wrong_restriction = fit_panel_count_model(
            self.common_sample,
            options=FitOptions(fixed_gamma=0.0),
        )
        wrong_scope = wrong_restriction.diagnostics.theory_scope
        self.assertTrue(wrong_scope.baseline_structure_compatible)
        self.assertFalse(wrong_scope.parameter_restriction_compatible)
        self.assertFalse(wrong_scope.model_specification_compatible)
        self.assertFalse(wrong_scope.regression_asymptotics_within_scope)

        near_zero_config = base.with_updates(
            scenario_id="near_zero_nonzero_gamma",
            gamma=1e-9,
        )
        near_zero_sample = simulate_replication(
            near_zero_config,
            master_seed=912,
            replication_id=1,
        ).observed
        near_zero_restriction = fit_panel_count_model(
            near_zero_sample,
            options=FitOptions(fixed_gamma=0.0),
        )
        self.assertFalse(
            near_zero_restriction.diagnostics.theory_scope
            .parameter_restriction_compatible
        )

    def test_model_ii_reports_nonidentification_with_one_subject_per_cluster(
        self,
    ) -> None:
        config = ScenarioConfig(
            scenario_id="unidentified",
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            n_clusters=30,
            cluster_size=1,
        )
        sample = simulate_replication(
            config,
            master_seed=42,
            replication_id=0,
        ).observed
        result = fit_panel_count_model(sample, config.model)

        self.assertTrue(result.diagnostics.solver_converged)
        self.assertFalse(result.diagnostics.identified)
        self.assertFalse(result.diagnostics.success)
        self.assertTrue(np.all(np.isnan(result.covariance)))

    def test_random_panel_observation_mean_and_fit_are_supported(self) -> None:
        cases = (
            ("s5_random_panel_sensitivity", False, False),
            ("s5_random_panel_cluster_specific", True, None),
        )
        for scenario_id, sandwich_scope, baseline_scope in cases:
            with self.subTest(scenario_id=scenario_id):
                config = preset_scenarios()[scenario_id]
                sample = simulate_replication(
                    config,
                    master_seed=8,
                    replication_id=0,
                ).observed
                preflight_controls = self.preflight_controls
                preflight_seed = 73
                if scenario_id == "s5_random_panel_cluster_specific":
                    preflight_controls = IdentificationPreflightControls(
                        clusters_per_batch=2_000,
                        n_batches=4,
                        grid_points_per_parameter=3,
                    )
                    preflight_seed = 910_247
                result = fit_panel_count_model(
                    sample,
                    config.model,
                    identification_preflight=run_identification_preflight(
                        config,
                        controls=preflight_controls,
                        master_seed=preflight_seed,
                    ),
                )

                self.assertTrue(
                    result.diagnostics.success,
                    result.diagnostics.message,
                )
                scope = result.diagnostics.theory_scope
                self.assertTrue(scope.model_specification_compatible)
                self.assertTrue(scope.regression_asymptotics_within_scope)
                self.assertEqual(
                    scope.sandwich_consistency_within_scope,
                    sandwich_scope,
                )
                self.assertEqual(
                    scope.baseline_gridpoint_consistency_within_scope,
                    baseline_scope,
                )
                self.assertTrue(np.all(result.observation_mean_increments > 0))
                self.assertTrue(np.all(result.observation_mean_increments <= 1))
                self.assertEqual(
                    result.observation_times.size,
                    np.unique(sample.visit_time).size,
                )

    def test_cluster_score_scan_matches_full_risk_set_tensor(self) -> None:
        config = preset_scenarios()[
            "s5_random_panel_cluster_specific"
        ].with_updates(n_clusters=20)
        sample = simulate_replication(
            config,
            master_seed=77,
            replication_id=0,
        ).observed
        prepared = _prepare_data(sample)
        theta = np.array([config.beta, config.gamma])

        full_centers, full_drift = _risk_set_quantities(
            prepared,
            theta,
            config.model,
        )
        observed_centers, scanned_drift = _cluster_score_quantities(
            prepared,
            theta,
        )
        observed_subjects = sample.observation_subject
        tensor_observed_centers = full_centers[
            prepared.time_index_for_observation,
            sample.cluster_id[observed_subjects],
        ]

        np.testing.assert_allclose(observed_centers, tensor_observed_centers)
        np.testing.assert_allclose(scanned_drift, full_drift, atol=2e-14)

    def test_theory_scope_rejects_deliberately_misspecified_common_model(self) -> None:
        config = preset_scenarios()["s3_fixed_cluster_confounding"]
        sample = simulate_replication(
            config,
            master_seed=20260720,
            replication_id=0,
        ).observed

        common = fit_panel_count_model(
            sample,
            ModelKind.COMMON_BASELINE,
        )
        common_scope = common.diagnostics.theory_scope
        self.assertTrue(common.diagnostics.success)
        self.assertFalse(common_scope.model_specification_compatible)
        self.assertFalse(common_scope.regression_asymptotics_within_scope)
        self.assertFalse(common_scope.baseline_gridpoint_consistency_within_scope)
        self.assertFalse(common_scope.baseline_uniform_curve_consistency_within_scope)
        self.assertFalse(common_scope.sandwich_consistency_within_scope)
        self.assertTrue(any("misspecified" in note for note in common_scope.notes))

        cluster_specific = fit_panel_count_model(
            sample,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
            identification_preflight=run_identification_preflight(
                config,
                controls=self.preflight_controls,
                master_seed=74,
            ),
        )
        cluster_scope = cluster_specific.diagnostics.theory_scope
        self.assertTrue(cluster_specific.diagnostics.success)
        self.assertTrue(cluster_scope.model_specification_compatible)
        self.assertTrue(cluster_scope.regression_asymptotics_within_scope)
        self.assertTrue(cluster_scope.sandwich_consistency_within_scope)

        calibration_config = preset_scenarios()[
            "s6_fixed_literature_low_burden"
        ]
        calibration_sample = simulate_replication(
            calibration_config,
            master_seed=20260720,
            replication_id=0,
        ).observed
        calibration = fit_panel_count_model(
            calibration_sample,
        )
        calibration_scope = calibration.diagnostics.theory_scope
        self.assertTrue(calibration.diagnostics.success)
        self.assertFalse(calibration_scope.bounded_covariate_condition)
        self.assertFalse(calibration_scope.regression_asymptotics_within_scope)
        self.assertFalse(calibration_scope.sandwich_consistency_within_scope)

    def test_mean_validity_checks_between_step_baseline_jumps(self) -> None:
        config = preset_scenarios()["s1_fixed_common"].with_updates(
            scenario_id="negative_additive_effect",
            n_clusters=300,
            cluster_size=6,
            beta=-0.25,
        )
        sample = simulate_replication(
            config,
            master_seed=1905,
            replication_id=0,
        ).observed
        result = fit_panel_count_model(sample)

        self.assertTrue(result.diagnostics.success)
        self.assertLess(result.beta, 0)
        self.assertGreater(result.diagnostics.mean_validity_violations, 0)
        self.assertLess(result.diagnostics.minimum_fitted_mean_increment, 0)

    def test_cumulative_risk_set_influence_matches_direct_definition(self) -> None:
        for sample, model in (
            (self.common_sample, ModelKind.COMMON_BASELINE),
            (self.cluster_sample, ModelKind.CLUSTER_SPECIFIC_BASELINE),
        ):
            with self.subTest(model=model):
                result = fit_panel_count_model(sample, model)
                direct = _direct_subject_influence(sample, result)
                np.testing.assert_allclose(
                    result.subject_influence,
                    direct,
                    rtol=1e-11,
                    atol=1e-11,
                )

    def test_model_ii_naive_subject_sandwich_uses_total_score_scaling(self) -> None:
        """Lock the deliberately wrong subject-unit meat to the fitted score.

        Model II centers its instruments within cluster.  The resulting subject
        contributions can therefore have large negative within-cluster cross
        products, so deleting those products need not make a sandwich variance
        smaller.  This test independently checks that both covariance estimators
        use the derivative of the same *total* score and differ only in their
        working-independent meat.
        """

        config = preset_scenarios()["s2_fixed_cluster_specific"].with_updates(
            n_clusters=40,
            cluster_size=5,
        )
        sample = simulate_replication(
            config,
            master_seed=9917,
            replication_id=0,
        ).observed
        result = fit_panel_count_model(
            sample,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
        )
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)

        cluster_from_subjects = np.zeros_like(result.cluster_influence)
        np.add.at(
            cluster_from_subjects,
            sample.cluster_id,
            result.subject_influence,
        )
        np.testing.assert_allclose(
            cluster_from_subjects,
            result.cluster_influence,
            rtol=1e-12,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            result.subject_influence.sum(axis=0),
            result.score,
            rtol=0.0,
            atol=2e-10,
        )

        prepared = _prepare_data(sample)
        step = 1e-5
        basis = np.eye(2, dtype=np.float64)
        total_score_jacobian = np.column_stack(
            [
                (
                    _score(
                        prepared,
                        result.estimate + step * direction,
                        result.model,
                    )
                    - _score(
                        prepared,
                        result.estimate - step * direction,
                        result.model,
                    )
                )
                / (2 * step)
                for direction in basis
            ]
        )
        np.testing.assert_allclose(
            total_score_jacobian,
            -config.n_clusters * result.sensitivity,
            rtol=2e-8,
            atol=2e-7,
        )

        inverse_total_jacobian = np.linalg.inv(total_score_jacobian)
        centered_cluster = (
            result.cluster_influence - result.cluster_influence.mean(axis=0)
        )
        centered_subject = (
            result.subject_influence - result.subject_influence.mean(axis=0)
        )
        manual_cluster = (
            inverse_total_jacobian
            @ (centered_cluster.T @ centered_cluster)
            @ inverse_total_jacobian.T
        )
        manual_naive = (
            inverse_total_jacobian
            @ (centered_subject.T @ centered_subject)
            @ inverse_total_jacobian.T
        )
        np.testing.assert_allclose(result.covariance, manual_cluster, rtol=2e-8)
        np.testing.assert_allclose(
            result.naive_covariance,
            manual_naive,
            rtol=2e-8,
        )

        # For this frozen test design, omitted within-cluster cross products are
        # strongly negative.  Hence the descriptive subject-unit variance is
        # genuinely larger; this is not a missing K or cluster-size factor.
        within_cluster_cross_products = (
            centered_cluster.T @ centered_cluster
            - centered_subject.T @ centered_subject
        )
        self.assertTrue(np.all(np.diag(within_cluster_cross_products) < 0))
        self.assertTrue(
            np.all(result.naive_standard_error > 2 * result.standard_error)
        )

    def test_observation_correction_is_a_variance_only_decomposition(self) -> None:
        config = preset_scenarios()["s2_fixed_cluster_specific"].with_updates(
            n_clusters=80,
            cluster_size=5,
            fixed_grid_attendance_probability=0.5,
        )
        sample = simulate_replication(
            config,
            master_seed=8173,
            replication_id=0,
        ).observed
        result = fit_panel_count_model(
            sample,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
        )
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)

        np.testing.assert_allclose(
            result.subject_influence,
            result.uncorrected_subject_influence
            - result.observation_correction_subject,
            rtol=0.0,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            result.cluster_influence,
            result.uncorrected_cluster_influence
            - result.observation_correction_cluster,
            rtol=0.0,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            result.observation_correction_cluster.sum(axis=0),
            np.zeros(2),
            rtol=0.0,
            atol=2e-12,
        )
        self.assertGreater(
            float(np.mean(np.sum(result.observation_correction_cluster**2, axis=1))),
            0.0,
        )

        prepared = _prepare_data(sample)
        step = 1e-5
        basis = np.eye(2, dtype=np.float64)
        total_score_jacobian = np.column_stack(
            [
                (
                    _score(
                        prepared,
                        result.estimate + step * direction,
                        result.model,
                    )
                    - _score(
                        prepared,
                        result.estimate - step * direction,
                        result.model,
                    )
                )
                / (2 * step)
                for direction in basis
            ]
        )
        centered = (
            result.uncorrected_cluster_influence
            - result.uncorrected_cluster_influence.mean(axis=0)
        )
        inverse = np.linalg.inv(total_score_jacobian)
        manual_omit = inverse @ (centered.T @ centered) @ inverse.T
        np.testing.assert_allclose(
            result.omit_observation_correction_covariance,
            manual_omit,
            rtol=2e-8,
            atol=2e-10,
        )

    def test_deterministic_attendance_nulls_observation_correction(self) -> None:
        config = preset_scenarios()["s2_fixed_cluster_specific"].with_updates(
            n_clusters=60,
            cluster_size=5,
            fixed_grid_attendance_probability=1.0,
        )
        sample = simulate_replication(
            config,
            master_seed=8174,
            replication_id=0,
        ).observed
        result = fit_panel_count_model(
            sample,
            ModelKind.CLUSTER_SPECIFIC_BASELINE,
        )
        self.assertTrue(result.diagnostics.success, result.diagnostics.message)
        np.testing.assert_allclose(
            result.observation_correction_subject,
            np.zeros_like(result.observation_correction_subject),
            rtol=0.0,
            atol=2e-12,
        )
        np.testing.assert_allclose(
            result.covariance,
            result.omit_observation_correction_covariance,
            rtol=0.0,
            atol=2e-12,
        )


def _direct_subject_influence(sample, result) -> np.ndarray:
    covariates = np.column_stack(
        (sample.additive_covariate, sample.multiplicative_covariate)
    )
    additive_rate = result.beta * sample.additive_covariate
    weights = np.exp(result.gamma * sample.multiplicative_covariate)
    influence = np.zeros((sample.n_subjects, 2), dtype=np.float64)

    for time_index, time in enumerate(result.observation_times):
        risk = np.flatnonzero(sample.censoring_time >= time)
        positions = np.flatnonzero(sample.visit_time == time)
        observed_subjects = sample.observation_subject[positions]
        if result.model is ModelKind.COMMON_BASELINE:
            center = np.average(covariates[risk], axis=0, weights=weights[risk])
            centered_risk = covariates[risk] - center
        else:
            centers = np.zeros((sample.config.n_clusters, 2), dtype=np.float64)
            for cluster_index in range(sample.config.n_clusters):
                cluster_risk = risk[sample.cluster_id[risk] == cluster_index]
                if cluster_risk.size:
                    centers[cluster_index] = np.average(
                        covariates[cluster_risk],
                        axis=0,
                        weights=weights[cluster_risk],
                    )
            centered_risk = covariates[risk] - centers[sample.cluster_id[risk]]

        increment = result.observation_mean_increments[time_index]
        rho = (
            centered_risk
            * (additive_rate[risk] * time)[:, np.newaxis]
        ).sum(axis=0) / risk.size
        event_residual = np.zeros(sample.n_subjects, dtype=np.float64)
        if result.model is ModelKind.COMMON_BASELINE:
            baseline = result.baseline
            assert baseline is not None
            fitted_mean = (
                additive_rate[risk] * time
                + weights[risk] * baseline.monotone_values[time_index]
            )
            event_residual[risk] = -fitted_mean * increment
        else:
            event_residual[risk] = -additive_rate[risk] * time * increment
        np.add.at(event_residual, observed_subjects, sample.panel_count[positions])

        observation_residual = np.zeros(sample.n_subjects, dtype=np.float64)
        observation_residual[risk] = -increment
        np.add.at(observation_residual, observed_subjects, 1.0)
        influence[risk] += (
            centered_risk * event_residual[risk, np.newaxis]
            - rho * observation_residual[risk, np.newaxis]
        )
    return influence


if __name__ == "__main__":
    unittest.main()
