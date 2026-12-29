"""Only exact support / deterministic fixtures. No random simulation here."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from panel_count_sim.comparison import targets
from panel_count_sim.comparison.checks import Checks, fingerprint, verify_comparisons
from panel_count_sim.comparison.equations import Equations, FitError
from panel_count_sim.comparison.estimation import ProfileScore, fit, fit_equations, project, solve
from panel_count_sim.comparison.population import enumerate_population
from panel_count_sim.comparison.preflight import evaluate, metadata, save, verify
from panel_count_sim.comparison.registry import DESIGN, FitKey, Row, load_protocol


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_protocol()
        cls.cfg = cls.plan.solver
        cls.pop = enumerate_population(cls.plan, "D33", "U")
        cls.report = evaluate(cls.plan)

    def test_registered_design(self):
        self.assertFalse(self.plan.document["simulation_authorized"])
        self.assertEqual(self.plan.digest, sha256(DESIGN.read_bytes()).hexdigest())

    def test_registry(self):
        self.assertEqual(self.plan.counts(2, 3), [23, 31, 202, 158])
        self.assertEqual(self.plan.counts(1000, 1000), [10000, 14000, 92000, 70000])
        for row in self.plan.rows(800):
            if row.request.method == "IA":
                self.assertEqual((row.study, row.scope), ("1B", "diagnostic"))
            if row.request.spec == "K":
                self.assertFalse(row.primary)
        for n in (200, 800):
            for i in (0, 1):
                self.assertEqual(self.plan.dispatch(n, i, 2, 3), self.plan.dispatch(n, i, 2, 2))
            self.assertEqual(self.plan.dispatch(n, 3, 2, 3), ())
        self.assertEqual(self.plan.dispatch(200, 2, 2, 3), ())
        suffix = self.plan.dispatch(800, 2, 2, 3)
        self.assertEqual(
            {row.fit for row in suffix},
            {
                FitKey(d, "B", m, s)
                for d in ("D30", "D33", "D36")
                for m in ("I", "P", "J")
                for s in ("L0", "L2")
            },
        )
        self.assertTrue(all(row.study == "3" for row in suffix))
        self.assertEqual(
            {r.study for r in self.plan.rows(800) if r.fit == FitKey("D33", "B", "J", "L0")},
            {"1B", "2", "3"},
        )

    def test_singletons_invisible_only_to_pairs(self):
        p = self.pop
        d = np.where(p.attended, p.mean, np.nan)
        altered = d.copy()
        altered[p.attended.sum(axis=1) == 1, 0] += 7
        for method in ("P", "J", "I", "IA"):
            request = FitKey("D33", "U", method, "M")
            first = Equations(p.anchor, d, request)
            second = Equations(p.anchor, altered, request)
            both = method in ("P", "J")
            self.assertEqual(fingerprint(first) == fingerprint(second), both)
            nu = np.full(first.dim, 0.41)
            self.assertEqual(np.array_equal(first.mean(nu), second.mean(nu)), both)
            self.assertTrue(np.isfinite(first.scores(nu)).all())

    def test_empirical_entry_and_negative_estimates(self):
        # All patterns receive equal mass here. At D33 the cell means are
        # integer counts. Subtracting 2 W sets the structural beta to -1.
        p = self.pop
        d = np.where(p.attended, p.mean - [2, 0, 0], np.nan)
        for m, s in (("I", "L2"), ("IA", "K"), ("P", "L1"), ("J", "M")):
            with self.subTest(method=m):
                request = FitKey("D33", "U" if s in ("K", "M") else "B", m, s)
                result = fit(p.anchor, d, request, self.cfg)
                np.testing.assert_allclose(result.nu[:2], [-1.0, np.log(2.0)], atol=1e-9)
                self.assertIsNone(result.inference_error)
                np.testing.assert_allclose(
                    result.covariance, result.influence.T @ result.influence / len(d) ** 2
                )

    def test_reduction_off_root_with_nonuniform_mass_and_wrong_nuisances(self):
        # At fitted roots several blocks vanish by orthogonality. Check them
        # at deliberately nonoptimal logits, theta and regression slopes.
        for name in self.report["fits"]:
            with self.subTest(fit=name):
                key = FitKey(*name.split("/"))
                pop = enumerate_population(self.plan, key.design, key.mask)
                eq = pop.equations(key.method, key.spec)
                nu = np.linspace(-0.6, 0.7, eq.dim)
                theta, logits = nu[:2], nu[2 : eq.logit_end]
                reduced = ProfileScore(eq, logits)

                def direct(t):
                    return eq.mean(eq.profile(t, logits))[:2]

                grad = np.column_stack(
                    [direct(theta + 1j * 1e-24 * e).imag / 1e-24 for e in np.eye(2)]
                )
                np.testing.assert_allclose(reduced(theta), direct(theta), rtol=0, atol=1e-10)
                np.testing.assert_allclose(reduced.jacobian(theta), grad, rtol=0, atol=1e-10)
                np.testing.assert_allclose(
                    eq.projection_jacobian(nu), eq.jacobian(nu), rtol=0, atol=1e-10
                )
                with self.assertRaisesRegex(ValueError, "equal center weights"):
                    fit_equations(eq, self.cfg)

    def test_nonorthogonal_refitting_and_influence(self):
        # Derivative of a fully re-fitted root under a point-mass perturbation.
        p = self.pop
        eq = p.equations("IA", "M")
        nu, _ = solve(eq, self.cfg)
        np.testing.assert_allclose(nu[:2], [1.091967, 0.686239], atol=6e-7)
        np.testing.assert_allclose(nu[-2:], [0.978114, 3.009588], atol=6e-7)
        proj = project(eq, nu, self.cfg)
        u = proj.influence(eq.scores(nu))
        i = 7
        cfg = replace(self.cfg, theta_starts=[[0.0, 0.0]])

        def reweighted(step):
            mass = (1 - step) * p.mass
            mass[i] += step
            other = Equations(
                p.anchor,
                np.where(p.attended, p.mean, np.nan),
                FitKey("D33", "U", "IA", "M"),
                weights=mass,
            )
            return solve(other, cfg)[0][:2]

        diff = (reweighted(1e-6) - reweighted(-1e-6)) / 2e-6
        np.testing.assert_allclose(diff, u[i], atol=2e-7, rtol=1e-7)

    def test_reject_invalid_inputs(self):
        p = self.pop
        with self.assertRaisesRegex(FitError, "separation"):
            fit(p.anchor, p.mean, FitKey("D33", "B", "J", "L0"), self.cfg)
        with self.assertRaisesRegex(FitError, "rank_deficient_logit"):
            fit(
                p.anchor[:8],
                np.where(p.attended[:8], p.mean[:8], np.nan),
                FitKey("D33", "U", "I", "K"),
                self.cfg,
            )
        with self.assertRaisesRegex(ValueError, "increment"):
            Equations(p.anchor, np.where(p.attended, p.mean, np.inf), FitKey("D33", "U", "I", "M"))
        with self.assertRaisesRegex(ValueError, "anchor"):
            Equations(p.anchor + [0, 0, 4], p.mean, FitKey("D33", "B", "J", "L1"))

    def test_only_C_K_individual_requests_take_marker(self):
        for method in ("I", "IA", "P", "J"):
            for mask in ("B", "U", "C"):
                key = FitKey("D33", mask, method, "K")
                p = enumerate_population(self.plan, "D33", mask)
                d = np.where(p.attended, p.mean, np.nan)
                needs_marker = mask == "C" and method in ("I", "IA")
                wrong = None if needs_marker else p.types[:, 1]
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "marker"):
                    fit(p.anchor, d, key, self.cfg, marker=wrong)
                eq = p.equations(method, "K")
                nu, _ = solve(eq, self.cfg)
                np.testing.assert_allclose(nu[:2], [1.0, np.log(2.0)], atol=1e-10)
                np.testing.assert_allclose(
                    eq.probability(nu[2 : eq.logit_end]),
                    p.joint if eq.pair else p.marginal,
                    atol=1e-10,
                )

    def test_swapped_pair_methods_fail_even_if_input_hashes_match(self):
        canonical = Row.fit.fget

        def swapped(row):
            key = canonical(row)
            if row.cell == "U-M" and key.method in ("P", "J"):
                return replace(key, method="P" if key.method == "J" else "J")
            return key

        with (
            patch.object(Row, "fit", property(swapped)),
            patch("panel_count_sim.comparison.preflight.fingerprint", return_value="identical"),
        ):
            bad = evaluate(self.plan, replay=self.report["fits"])
        self.assertEqual(bad["status"], "failed")
        self.assertIn("study-to-fit whitelist", [x["check"] for x in bad["failures"]])

    def test_crossing_validator_has_an_independent_reference(self):
        v = {
            FitKey(*k.split("/")): record["moments"]["centered"]
            for k, record in self.report["fits"].items()
        }
        gate = self.plan.document["G0"]
        check = Checks(gate["identity_tol"])
        with patch.object(targets, "crossings", return_value=np.array([99.0, 98.0, 97.0, 96.0])):
            verify_comparisons(v, check, gate)
        self.assertEqual({f["check"] for f in check.failures}, {"crossings J", "crossings P"})

    def test_formal_J_M_rejects_pooled_only_centering(self):
        original = Equations.scores

        def uncentered(eq, nu, *, counts=None):
            result = original(eq, nu, counts=counts)
            if (eq.method, eq.spec) == ("J", "M"):
                # B_13 (D_3 + V - 12) cancels across z=+1,-1, not within type.
                d = eq.d if counts is None else counts
                result[:, 0] += eq.b[:, 1] * (d[:, 2] + eq.s[:, 0, 0] - 12)
            return result

        with patch.object(Equations, "scores", uncentered):
            bad = evaluate(self.plan, replay=self.report["fits"])
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(
            [(f["scope"], f["check"]) for f in bad["failures"]],
            [("D33/B/J/M", "centerwise projection")],
        )

    def test_verify_rejects_incomplete_or_false_evidence_with_fresh_hashes(self):
        meta = metadata(self.plan)
        for case in ("empty", "missing", "wrong_alias", "wrong_start", "wrong_variance", "nan"):
            with self.subTest(case=case), TemporaryDirectory() as temp:
                bad = deepcopy(self.report)
                item = bad["fits"]["D33/B/J/L0"]
                if case == "empty":
                    bad.update(
                        checks=0,
                        fits={k: {} for k in bad["fits"]},
                        support={k: {} for k in bad["support"]},
                        references=[{}] * 52,
                    )
                    del bad["comparisons"], bad["analytic_only"]
                elif case == "missing":
                    del bad["analytic_only"]
                elif case == "wrong_alias":
                    bad["references"][0]["fit"] = "D33/B/IA/M"
                elif case == "wrong_start":
                    item["joint_attempts"].pop()
                elif case == "wrong_variance":
                    item["moments"]["centered"][0, 0] += 1.0
                else:
                    item["S"][0, 0] = np.nan
                    with self.assertRaises(ValueError):
                        save(Path(temp), meta, bad)
                    continue
                path = save(Path(temp), meta, bad)
                with self.assertRaises(ValueError):
                    verify(path, meta)

    def test_all_population_gates(self):
        report = self.report
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(len(report["fits"]), 38)
        self.assertEqual(len(report["support"]), 7)
        self.assertEqual(len(report["references"]), 52)
        m = report["fits"]["D33/C/IA/M"]
        self.assertAlmostEqual(m["raw_excess"][0, 0], (103 / 1120) ** 2, places=11)
        self.assertAlmostEqual(report["fits"]["D03/B/J/L0"]["root"]["alpha"][1], 0.0)
        self.assertAlmostEqual(report["fits"]["D15/B/J/L0"]["root"]["alpha"][1], 1.5)
        self.assertLess(report["analytic_only"]["J_vs_IA_by_delta"]["3"]["gain_percent"][0], 0)
        self.assertTrue(np.all(report["comparisons"]["D33"]["J"] > 0))
        meta = metadata(self.plan)
        with TemporaryDirectory() as temp:
            path = save(Path(temp), meta, report)
            self.assertEqual(len(verify(path, meta)), 64)
            with self.assertRaises(FileExistsError):
                save(Path(temp), meta, report)
            with self.assertRaisesRegex(ValueError, "stale"):
                verify(path, dict(meta, lock_sha256="different lock"))
            with path.open("ab") as f:
                f.write(b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify(path, meta)
