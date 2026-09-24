"""Tests for the dedicated AIPW DGM and Jacobian preflight algebra."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.special import expit

from panel_count_sim.config import AIPWCorrectness, AIPWScenarioConfig, ModelKind
from panel_count_sim.simulation.aipw_dgm import (
    AIPWBranch,
    AIPWDesign,
    frozen_aipw_designs,
    generate_aipw_dataset,
    history_dependent_sensitivity_design,
)
from panel_count_sim.validation.aipw_preflight import (
    AIPWPreflightControls,
    _batch_means,
    _nuisance_misspecification_diagnostics,
    _partition_jacobian,
)
from panel_count_sim.estimators.aipw_comparators import (
    ModelIIComparisonMethod,
    _comparison_stack,
    fit_model_ii_comparator,
)
from panel_count_sim.estimators.aipw import (
    AIPWOptions,
    _initial_stack,
    _model_ii_theta_by_visit,
    _model_ii_stack,
    _pair_propensity_features,
    _prepare_aipw_data,
)


class AIPWPreflightDesignTests(unittest.TestCase):
    def test_center_frailty_is_mean_one_model_ii_baseline_multiplier(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=400,
            center_frailty_variance=0.4,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(20260723))
        self.assertAlmostEqual(
            float(np.mean(generated.cluster_baseline_multiplier)), 1.0, delta=0.08
        )
        self.assertGreater(
            float(np.var(generated.cluster_baseline_multiplier)), 0.2
        )
        self.assertAlmostEqual(
            generated.observed.config.center_frailty_variance, 0.4
        )

    def test_center_frailty_is_rejected_for_model_i(self) -> None:
        with self.assertRaisesRegex(ValueError, "Model-II sensitivity"):
            AIPWDesign(
                model=ModelKind.COMMON_BASELINE,
                center_frailty_variance=0.2,
            ).validate()
    def test_structural_suite_contains_model_ii_correctness_matrix(self) -> None:
        designs = frozen_aipw_designs(n_clusters=25)
        self.assertEqual(len(designs), 6)
        model_ii = {
            design.correctness
            for design in designs
            if design.model is ModelKind.CLUSTER_SPECIFIC_BASELINE
        }
        self.assertEqual(model_ii, set(AIPWCorrectness))

    def test_dgm_has_full_anchor_no_dropout_and_return(self) -> None:
        design = AIPWDesign(n_clusters=80)
        generated = generate_aipw_dataset(design, np.random.default_rng(91))
        sample = generated.observed
        self.assertIsInstance(sample.config, AIPWScenarioConfig)
        self.assertTrue(np.all(sample.censoring_time == sample.config.tau))
        anchor_time = design.grid[0]
        anchor_observed = np.array(
            [
                np.any(np.isclose(sample.visit_time[sample.subject_slice(i)], anchor_time))
                for i in range(sample.n_subjects)
            ]
        )
        self.assertTrue(np.all(anchor_observed))
        later_attendance = np.zeros((sample.n_subjects, len(design.grid) - 1))
        for subject in range(sample.n_subjects):
            times = sample.visit_time[sample.subject_slice(subject)]
            later_attendance[subject] = [
                np.any(np.isclose(times, time)) for time in design.grid[1:]
            ]
        self.assertTrue(np.any(~later_attendance.astype(bool)))
        self.assertTrue(
            np.any(
                (~later_attendance[:, :-1].astype(bool))
                & later_attendance[:, 1:].astype(bool)
            )
        )

    def test_P_propensity_is_saturated_by_visit_and_anchor_state(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWBranch.PROPENSITY_CORRECT,
            n_clusters=50,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(92))
        sample = generated.observed
        anchor_count = np.array(
            [sample.panel_count[sample.subject_slice(i).start] for i in range(sample.n_subjects)]
        )
        for visit in range(len(design.grid) - 1):
            for state in (0, 1):
                selected = (anchor_count > 0) == state
                values = generated.individual_attendance_probability[selected, visit]
                self.assertGreater(values.size, 0)
                np.testing.assert_allclose(values, values[0])

    def test_Q_propensity_omits_previsible_covariates(self) -> None:
        design = AIPWDesign(
            correctness=AIPWBranch.OUTCOME_CORRECT,
            n_clusters=80,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(93))
        sample = generated.observed
        anchor_count = np.array(
            [sample.panel_count[sample.subject_slice(i).start] for i in range(sample.n_subjects)]
        )
        selected = anchor_count > 0
        probabilities = generated.individual_attendance_probability[selected, 0]
        self.assertGreater(np.unique(np.round(probabilities, 10)).size, 1)

    def test_history_sensitivity_is_outcome_correct_and_allows_return(self) -> None:
        design = history_dependent_sensitivity_design(n_clusters=80)
        self.assertTrue(design.correctness.outcome_correct)
        self.assertFalse(design.correctness.propensity_correct)
        generated = generate_aipw_dataset(design, np.random.default_rng(105))
        self.assertIn(
            "previous attendance", generated.observed.config.attendance_mechanism
        )
        sample = generated.observed
        attendance = np.zeros((sample.n_subjects, len(design.grid)), dtype=bool)
        for subject in range(sample.n_subjects):
            times = sample.visit_time[sample.subject_slice(subject)]
            attendance[subject] = [
                np.any(np.isclose(times, time)) for time in design.grid
            ]
        self.assertTrue(
            np.any((~attendance[:, 1:-1]) & attendance[:, 2:])
        )

    def test_metadata_matches_actual_correctness_mechanisms(self) -> None:
        for correctness in AIPWCorrectness:
            design = AIPWDesign(correctness=correctness, n_clusters=10)
            generated = generate_aipw_dataset(design, np.random.default_rng(100))
            config = generated.observed.config
            self.assertEqual(config.correctness, correctness)
            self.assertEqual(config.subject_frailty_variance, 0.0)
            if correctness.outcome_correct:
                self.assertIn("independent", config.outcome_mechanism)
            else:
                self.assertIn("anchor count", config.outcome_mechanism)
            if correctness.propensity_correct:
                self.assertIn("correct", config.attendance_mechanism)
            else:
                self.assertIn("omitted", config.attendance_mechanism)

    def test_linear_quadratic_baseline_matches_frozen_cumulative_mean(self) -> None:
        design = AIPWDesign(
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=400,
            grid=(0.599986, 1.233708, 2.433133, 3.411990, 4.573851, 6.0),
            baseline_shape="linear_quadratic",
            baseline_rate=0.4,
            baseline_quadratic_coefficient=1.0 / 15.0,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(111))
        self.assertEqual(generated.observed.config.baseline_shape, "linear_quadratic")
        self.assertAlmostEqual(
            design.baseline_rate * design.grid[-1]
            + design.baseline_quadratic_coefficient * design.grid[-1] ** 2,
            4.8,
        )
        empirical = generated.full_data.panel_count.reshape(
            generated.full_data.n_subjects, len(design.grid)
        )[:, -1].mean()
        additive = generated.full_data.additive_covariate
        multiplicative = generated.full_data.multiplicative_covariate
        multiplier = generated.cluster_baseline_multiplier[
            generated.full_data.cluster_id
        ]
        target = np.mean(
            design.beta * additive * design.grid[-1]
            + np.exp(design.gamma * multiplicative) * multiplier * 4.8
        )
        self.assertLess(abs(empirical - target), 0.12)

    def test_linear_center_scores_implement_center_dependent_covariates(self) -> None:
        design = AIPWDesign(
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=101,
            center_score_mode="linear_centers",
            center_covariate_logit_slope=np.log(3.0),
            n_center_strata=5,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(112))
        self.assertAlmostEqual(generated.center_score[0], -1.0)
        self.assertAlmostEqual(generated.center_score[-1], 1.0)
        self.assertAlmostEqual(generated.covariate_probability[0], 0.25)
        self.assertAlmostEqual(generated.covariate_probability[-1], 0.75)
        self.assertEqual(set(generated.center_stratum.tolist()), set(range(5)))

    def test_profiled_jacobian_is_the_schur_complement(self) -> None:
        a_theta = np.array([[3.0, 0.2], [0.1, 2.0]])
        a_eta = np.array([[0.4, 0.1], [0.2, -0.3]])
        k_theta = np.array([[0.5, 0.1], [-0.2, 0.4]])
        k_eta = np.array([[2.0, 0.2], [0.1, 1.5]])
        jacobian = np.block([[a_theta, a_eta], [k_theta, k_eta]])
        nuisance, profiled = _partition_jacobian(jacobian)
        np.testing.assert_allclose(nuisance, k_eta)
        np.testing.assert_allclose(
            profiled,
            a_theta - a_eta @ np.linalg.solve(k_eta, k_theta),
        )

    def test_round_robin_batches_interleave_deterministic_centers(self) -> None:
        controls = AIPWPreflightControls(
            clusters_per_batch=2,
            n_batches=4,
            batch_assignment="round_robin",
        )
        values = np.arange(8, dtype=np.float64)[:, None]
        np.testing.assert_allclose(
            _batch_means(values, controls).ravel(),
            np.array([2.0, 3.0, 4.0, 5.0]),
        )

    def test_visit_diagnostics_partition_model_ii_theta_score(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_WRONG,
            n_clusters=12,
            grid=(0.6, 1.2, 2.4, 3.4, 4.6, 6.0),
            omitted_anchor_excess_log_odds=-0.35,
            omitted_high_anchor_log_odds=1.25,
        )
        sample = generate_aipw_dataset(design, np.random.default_rng(108)).observed
        options = AIPWOptions(initial_beta=0.2, initial_gamma=0.1)
        data = _prepare_aipw_data(sample, options)
        parameters, _, _ = _initial_stack(
            data, ModelKind.CLUSTER_SPECIFIC_BASELINE, options
        )
        total = _model_ii_stack(data, parameters)[0][:, :2]
        by_visit = _model_ii_theta_by_visit(data, parameters)
        np.testing.assert_allclose(
            by_visit.sum(axis=1), total, rtol=1e-12, atol=1e-12
        )

    def test_nuisance_strength_diagnostics_use_known_simulation_law(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_WRONG,
            n_clusters=20,
            grid=(0.6, 1.2, 2.4, 3.4, 4.6, 6.0),
            outcome_misspecification_feature="residualized_capped_anchor_count",
            omitted_anchor_excess_log_odds=0.0,
            omitted_high_anchor_log_odds=0.0,
            omitted_capped_anchor_log_odds=1.5,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(109))
        options = AIPWOptions(initial_beta=design.beta, initial_gamma=design.gamma)
        data = _prepare_aipw_data(generated.observed, options)
        parameters, _, _ = _initial_stack(
            data, ModelKind.CLUSTER_SPECIFIC_BASELINE, options
        )
        diagnostics = _nuisance_misspecification_diagnostics(
            generated, data, parameters, design
        )
        self.assertTrue(diagnostics["available"])
        self.assertGreater(
            diagnostics["pair_propensity_structural_rmse"], 0.0
        )
        self.assertGreater(
            diagnostics["conditional_regression_structural_l2"], 0.0
        )
        self.assertGreater(
            diagnostics["conditional_regression_relative_l2"], 0.0
        )
        self.assertEqual(len(diagnostics["by_visit"]), len(design.grid) - 1)

        correct_design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=20,
            grid=design.grid,
            outcome_misspecification_feature="residualized_capped_anchor_count",
            omitted_capped_anchor_log_odds=2.25,
        )
        correct_generated = generate_aipw_dataset(
            correct_design, np.random.default_rng(110)
        )
        correct_data = _prepare_aipw_data(correct_generated.observed, options)
        correct_parameters, _, _ = _initial_stack(
            correct_data, ModelKind.CLUSTER_SPECIFIC_BASELINE, options
        )
        correct_diagnostics = _nuisance_misspecification_diagnostics(
            correct_generated,
            correct_data,
            correct_parameters,
            correct_design,
        )
        self.assertLess(
            correct_diagnostics["pair_propensity_structural_rmse"], 1e-12
        )
        self.assertLess(
            correct_diagnostics["conditional_regression_structural_l2"], 1e-12
        )

    def test_model_ii_comparison_methods_are_executable(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=80,
        )
        generated = generate_aipw_dataset(design, np.random.default_rng(104))
        for method in (
            ModelIIComparisonMethod.AIPW,
            ModelIIComparisonMethod.IPW,
            ModelIIComparisonMethod.OUTCOME_REGRESSION,
            ModelIIComparisonMethod.COMPLETE_PAIR,
        ):
            with self.subTest(method=method):
                result = fit_model_ii_comparator(generated.observed, method)
                self.assertTrue(result.success)
                self.assertTrue(np.all(np.isfinite(result.standard_error)))
        oracle = fit_model_ii_comparator(
            generated.full_data, ModelIIComparisonMethod.FULL_DATA_ORACLE
        )
        self.assertTrue(oracle.success)
        self.assertTrue(np.all(np.isfinite(oracle.standard_error)))

    def test_vectorized_model_ii_stack_matches_pair_loop_definition(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=12,
            grid=(0.6, 1.2, 2.4, 3.4, 4.6, 6.0),
        )
        sample = generate_aipw_dataset(design, np.random.default_rng(106)).observed
        options = AIPWOptions(initial_beta=0.2, initial_gamma=0.1)
        data = _prepare_aipw_data(sample, options)
        parameters, _, _ = _initial_stack(
            data, ModelKind.CLUSTER_SPECIFIC_BASELINE, options
        )
        vectorized = _model_ii_stack(data, parameters)
        reference = _reference_model_ii_stack(data, parameters)
        np.testing.assert_allclose(
            vectorized[0], reference[0], rtol=1e-12, atol=1e-12
        )
        self.assertAlmostEqual(vectorized[1], reference[1], places=14)
        self.assertAlmostEqual(vectorized[2], reference[2], places=14)

    def test_vectorized_comparison_stacks_match_pair_loop_definitions(self) -> None:
        design = AIPWDesign(
            model=ModelKind.CLUSTER_SPECIFIC_BASELINE,
            correctness=AIPWCorrectness.BOTH_CORRECT,
            n_clusters=12,
            grid=(0.6, 1.2, 2.4, 3.4, 4.6, 6.0),
        )
        sample = generate_aipw_dataset(design, np.random.default_rng(107)).observed
        options = AIPWOptions(initial_beta=0.2, initial_gamma=0.1)
        data = _prepare_aipw_data(sample, options)
        full, _, _ = _initial_stack(
            data, ModelKind.CLUSTER_SPECIFIC_BASELINE, options
        )
        alpha_stop = 2 + 2 * data.n_later_visits
        parameter_by_method = {
            ModelIIComparisonMethod.IPW: np.concatenate(
                (full[:2], full[alpha_stop:])
            ),
            ModelIIComparisonMethod.OUTCOME_REGRESSION: full[:alpha_stop],
            ModelIIComparisonMethod.COMPLETE_PAIR: full[:2],
            ModelIIComparisonMethod.FULL_DATA_ORACLE: full[:2],
        }
        for method, parameters in parameter_by_method.items():
            with self.subTest(method=method):
                vectorized = _comparison_stack(data, parameters, method)
                reference = _reference_comparison_stack(data, parameters, method)
                np.testing.assert_allclose(
                    vectorized[0], reference[0], rtol=1e-12, atol=1e-12
                )
                if method is ModelIIComparisonMethod.IPW:
                    self.assertAlmostEqual(vectorized[1], reference[1], places=14)
                    self.assertAlmostEqual(vectorized[2], reference[2], places=14)


def _reference_model_ii_stack(data: object, parameters: np.ndarray):
    """Literal pair-loop definition retained only as an equivalence oracle."""

    n_visits = data.n_later_visits
    alpha_stop = 2 + 2 * n_visits
    beta, gamma = parameters[:2]
    alpha = parameters[2:alpha_stop]
    zeta = parameters[alpha_stop:]
    result = np.zeros((data.n_clusters, parameters.size))
    h = np.exp(gamma * data.multiplicative_covariate)
    cluster_h = np.array(
        [float(np.sum(h[subjects])) for subjects in data.cluster_subjects]
    )
    anchor_residual = (
        data.anchor_count - beta * data.additive_covariate * data.grid[0]
    ) / h
    probabilities: list[float] = []
    for left, right, cluster in data.pair_indices:
        pair_z = data.covariates[left] - data.covariates[right]
        a_pair = h[left] * h[right] / cluster_h[cluster] * pair_z
        anchor_contrast = anchor_residual[left] - anchor_residual[right]
        for visit in range(n_visits):
            features = _pair_propensity_features(data, left, right, visit)
            probability = float(expit(features @ zeta))
            probabilities.append(probability)
            joint = float(
                data.attendance[left, visit] and data.attendance[right, visit]
            )
            basis = np.zeros((2, 2 * n_visits))
            basis[:, 2 * visit] = a_pair
            basis[:, 2 * visit + 1] = a_pair * anchor_contrast
            regression = basis @ alpha
            e_left = (
                data.increments[left, visit]
                - beta * data.additive_covariate[left] * data.time_deltas[visit]
            )
            e_right = (
                data.increments[right, visit]
                - beta * data.additive_covariate[right] * data.time_deltas[visit]
            )
            phi = a_pair * (e_left / h[left] - e_right / h[right])
            result[cluster, :2] += regression + joint / probability * (
                phi - regression
            )
            result[cluster, 2:alpha_stop] += (
                joint * basis.T @ (phi - regression)
            )
            result[cluster, alpha_stop:] += features * (joint - probability)
    return result, min(probabilities), max(probabilities)


def _reference_comparison_stack(
    data: object,
    parameters: np.ndarray,
    method: ModelIIComparisonMethod,
):
    beta, gamma = parameters[:2]
    n_visits = data.n_later_visits
    if method is ModelIIComparisonMethod.IPW:
        alpha = None
        zeta = parameters[2:]
    elif method is ModelIIComparisonMethod.OUTCOME_REGRESSION:
        alpha = parameters[2:]
        zeta = None
    else:
        alpha = zeta = None
    result = np.zeros((data.n_clusters, parameters.size))
    h = np.exp(gamma * data.multiplicative_covariate)
    cluster_h = np.array(
        [float(np.sum(h[subjects])) for subjects in data.cluster_subjects]
    )
    anchor_residual = (
        data.anchor_count - beta * data.additive_covariate * data.grid[0]
    ) / h
    probabilities: list[float] = []
    for left, right, cluster in data.pair_indices:
        pair_z = data.covariates[left] - data.covariates[right]
        a_pair = h[left] * h[right] / cluster_h[cluster] * pair_z
        anchor_contrast = anchor_residual[left] - anchor_residual[right]
        for visit in range(n_visits):
            joint = float(
                data.attendance[left, visit] and data.attendance[right, visit]
            )
            e_left = (
                data.increments[left, visit]
                - beta * data.additive_covariate[left] * data.time_deltas[visit]
            )
            e_right = (
                data.increments[right, visit]
                - beta * data.additive_covariate[right] * data.time_deltas[visit]
            )
            phi = a_pair * (e_left / h[left] - e_right / h[right])
            if method is ModelIIComparisonMethod.IPW:
                features = _pair_propensity_features(data, left, right, visit)
                probability = float(expit(features @ zeta))
                probabilities.append(probability)
                result[cluster, :2] += joint / probability * phi
                result[cluster, 2:] += features * (joint - probability)
            elif method is ModelIIComparisonMethod.OUTCOME_REGRESSION:
                basis = np.zeros((2, 2 * n_visits))
                basis[:, 2 * visit] = a_pair
                basis[:, 2 * visit + 1] = a_pair * anchor_contrast
                regression = basis @ alpha
                result[cluster, :2] += regression
                result[cluster, 2:] += joint * basis.T @ (phi - regression)
            elif method is ModelIIComparisonMethod.COMPLETE_PAIR:
                result[cluster, :2] += joint * phi
            else:
                result[cluster, :2] += phi
    if method is ModelIIComparisonMethod.IPW:
        return result, min(probabilities), max(probabilities)
    return result, np.nan, np.nan


if __name__ == "__main__":
    unittest.main()
