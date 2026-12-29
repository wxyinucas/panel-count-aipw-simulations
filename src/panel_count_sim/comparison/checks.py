"""Independent numerical gates for v1.1. All comparisons use unscaled moments."""

from dataclasses import dataclass, field
from hashlib import sha256

import numpy as np

from . import targets
from .estimation import ProfileScore, fit_logits, project, solve
from .population import check_support, enumerate_population, projected_moments
from .registry import FitKey


@dataclass
class Checks:
    tol: float
    scope: str = "registry"
    count: int = 0
    failures: list = field(default_factory=list)

    def require(self, name, satisfied, **evidence):
        self.count += 1
        if not satisfied:
            self.failures.append(dict(scope=self.scope, check=name, **evidence))

    def close(self, name, actual, expected, tol=None):
        tol = self.tol if tol is None else tol
        error = np.abs(np.asarray(actual) - expected)
        self.require(
            name,
            np.all(error <= tol),
            max_error=float(error.max()),
            tolerance=float(np.max(tol)),
            actual=actual,
            expected=expected,
        )
        return float(error.max())


def fingerprint(eq):
    """Observed features only. Collapse the four no-edge patterns for P/J.

    Each (type, history) block is in binary attendance order. Only singleton
    weights differ across masks and they sum to the same mass. Verify both
    the actual observable rows and the induced measure on the pair support.
    """
    spec = "L0" if eq.pair and eq.spec == "K" else eq.spec
    digest = sha256(f"{eq.method}/{spec}/{eq.dim}".encode())
    for x in (eq.s, eq.dx, eq.x, eq.present, eq.indicator, eq.b, eq.d):
        digest.update(str(x.shape).encode())
        digest.update(np.ascontiguousarray(x).tobytes())
    weights = eq.weights.reshape(-1, 8)
    if eq.pair:
        weights = np.column_stack((weights[:, [0, 1, 2, 4]].sum(axis=1), weights[:, [3, 5, 6, 7]]))
    digest.update(np.round(weights, 15).tobytes())
    return digest.hexdigest()


def verify_registry(protocol, check, report):
    doc = protocol.document
    requested = sorted(
        {row for n in (200, 800) for row in protocol.rows(n)},
        key=lambda r: (r.study, r.cell, r.request),
    )
    sizes = {k: protocol.counts(*rh) for k, rh in doc["planned_prefix_tail_end"].items()}
    check.require(
        "G1-G3 templates",
        sizes
        == {
            "G1": [20, 28, 184, 140],
            "G2": [2000, 2800, 18400, 14000],
            "G3": [19000, 23000, 146000, 124000],
        },
        counts=sizes,
    )
    report["counts"] = sizes
    report["references"] = [
        dict(
            study=r.study,
            cell=r.cell,
            requested=r.request.name,
            fit=r.fit.name,
            scope=r.scope,
            primary=r.primary,
            n=[n for n in (200, 800) if r in protocol.rows(n)],
        )
        for r in requested
    ]
    actual = {
        (r["study"], r["cell"], r["requested"], r["fit"], r["scope"], r["primary"], tuple(r["n"]))
        for r in report["references"]
    }
    expected = set(targets.expected_references())
    check.require(
        "study-to-fit whitelist",
        actual == expected and len(requested) == len(expected),
        missing=sorted(expected - actual),
        unexpected=sorted(actual - expected),
    )
    populations = {}
    for design, mask in sorted({(r.request.design, r.request.mask) for r in requested}):
        check.scope = design + "/" + mask
        pop = enumerate_population(protocol, design, mask)
        populations[design, mask] = pop
        a, delta = targets.PARAMETERS[design]
        b = 12 + delta * pop.types[::128, 0]
        check.close(
            "structural mean",
            pop.mean.reshape(4, 128, 3).mean(axis=1),
            b[:, None] * [1, 2, 1] + [1, 0, 0],
        )
        signs = 2 * (pop.anchor % 2) - 1
        common = 2 * (pop.anchor[:, 0] // 2) - 1
        check.close(
            "conditional increment mean",
            pop.mean,
            (12 + delta * pop.types[:, :1] + common[:, None] * [1, 0, -1] + a * signs) * [1, 2, 1]
            + [1, 0, 0],
        )
        report["support"][check.scope] = check_support(pop, check)
    return requested, populations


def diagnostics(proj, check, gate):
    out = {}
    for name, matrix in (("K_eta", proj.nuisance), ("S", proj.profile), ("J_stack", proj.stack)):
        sv = np.linalg.svdvals(matrix)
        out[name] = dict(dimension=len(sv), sigma_min=sv[-1], condition=sv[0] / sv[-1])
        check.require(
            name + " rank",
            sv[-1] > gate["min_singular"] and sv[0] / sv[-1] < gate["max_condition"],
            **out[name],
        )
    return out


def check_starts(eq, cfg, gate, check, nu, attempts):
    """Validate reported solutions, not just the optimizer's status strings."""
    if len(attempts) != len(cfg.theta_starts) or nu.shape != (eq.dim,):
        raise ValueError("incomplete joint root evidence")
    lo, hi = np.array(cfg.theta_bounds)
    for start, item in zip(cfg.theta_starts, attempts, strict=True):
        x = np.asarray(item["solution"], dtype=float)
        if x.shape != nu.shape or not np.isfinite(x).all():
            raise ValueError("invalid joint solution")
        eta = x[2 : eq.logit_end]
        prob = eq.probability(eta)
        residual = float(np.max(np.abs(eq.mean(x))))
        check.require(
            "admissible joint start",
            item["start"] == start
            and item["status"] == "interior"
            and type(item["evaluations"]) is int
            and 0 < item["evaluations"] <= cfg.max_evaluations
            and np.all(x[:2] > lo + cfg.boundary_tol)
            and np.all(x[:2] < hi - cfg.boundary_tol)
            and np.all(abs(eta) < cfg.logit_limit - cfg.boundary_tol)
            and np.all(abs(x[eq.logit_end :]) < cfg.alpha_limit - cfg.boundary_tol)
            and min(prob.min(), 1 - prob.max()) > cfg.min_working_probability
            and 0 <= item["residual"] <= gate["residual_tol"]
            and residual <= gate["residual_tol"]
            and abs(residual - item["residual"]) <= gate["identity_tol"]
            and np.max(abs(x - nu)) <= cfg.dedup_tol,
            attempt=item,
        )


def verify_fit(protocol, key, pop, eq, check, out, *, formal, evidence=None):
    """Check a truth-restricted profile independently of the joint solution."""
    cfg, gate = protocol.solver, protocol.document["G0"]
    logits = (
        fit_logits(eq, cfg) if evidence is None else np.asarray(evidence["logits"], dtype=float)
    )
    if logits.shape != (eq.logit_end - 2,) or not np.isfinite(logits).all():
        raise ValueError("invalid profile logit evidence")
    out["logits"] = logits
    prob = eq.probability(logits)
    expected = pop.joint if eq.pair else pop.marginal
    if key.spec == "M":
        expected = 25 / 72 if eq.pair else 7 / 12
    check.close("fitted probabilities", prob, expected)
    out["probability_range"] = [prob.min(), prob.max()]
    out["input_sha256"] = fingerprint(eq)
    reduced = ProfileScore(eq, logits)

    def profile(theta):
        return eq.mean(eq.profile(theta, logits))[:2]

    def probe(theta, tol):
        nu = eq.profile(theta, logits)
        stack = eq.mean(nu)
        score, alpha = targets.profile_reference(key, theta)
        check.close("nuisance residual", stack[2:], 0.0, gate["residual_tol"])
        check.close("profile score", stack[:2], score, tol)
        check.close("reduced vs direct profile", reduced(theta), stack[:2])
        if eq.augmented:
            check.close("regression", nu[-2:], alpha, tol)
        return dict(theta=theta, score=stack[:2], alpha=nu[eq.logit_end :])

    out["truth"] = probe(targets.TRUTH, gate["identity_tol"])
    out["off_truth"] = [probe(np.array(x), gate["identity_tol"]) for x in gate["profile_probes"]]
    if evidence is None:
        nu, attempts = solve(eq, cfg, joint=True, tolerance=gate["residual_tol"])
    else:
        nu = np.asarray(evidence["stack_solution"], dtype=float)
        attempts = evidence["joint_attempts"]
    out["joint_attempts"] = attempts
    check_starts(eq, cfg, gate, check, nu, attempts)
    check.close("joint root", nu[:2], targets.root_reference(key), gate["root_tol"])
    check.close("joint stack residual", eq.mean(nu), 0.0, gate["residual_tol"])
    check.close("joint and profiled nuisance", nu, eq.profile(nu[:2], logits), gate["root_tol"])
    out["root"] = probe(nu[:2], gate["root_tol"])
    out["stack_solution"] = nu
    out["max_theta_error"] = np.max(abs(nu[:2] - targets.root_reference(key)))

    proj = project(eq, nu, cfg)
    check.close("projection vs full complex-step Jacobian", proj.stack, eq.jacobian(nu))
    check.close(
        "reduced vs Schur derivative", reduced.jacobian(nu[:2]), proj.profile, gate["profile_tol"]
    )
    out["blocks"] = diagnostics(proj, check, gate)
    step = gate["derivative_step"]
    central = np.column_stack(
        [(profile(nu[:2] + step * e) - profile(nu[:2] - step * e)) / (2 * step) for e in np.eye(2)]
    )
    out["S"] = proj.profile
    out["schur_error"] = check.close(
        "profile derivative", central, proj.profile, gate["profile_tol"]
    )
    # Directly solve the full linear system independently of the Schur formula.
    check.close("influence projection", proj.operator @ proj.stack, -np.eye(2, eq.dim))

    moments = projected_moments(pop, eq, nu, proj)
    out["moments"] = moments
    means = moments["mean_influence"]
    check.close("pooled influence", means.mean(axis=0), 0.0, gate["centering_tol"])
    if formal:
        check.close("centerwise projection", means, 0.0, gate["centering_tol"])
    if key.spec != "M":
        check.close("correct profile derivative", proj.profile, targets.S, gate["profile_tol"])
    if key.spec.startswith("L"):
        target = targets.variance_reference(key)
        out["covariance_error"] = check.close(
            "conditional covariance",
            moments["centered"],
            target,
            gate["covariance_tol"] * (1 + np.abs(target)),
        )
    if key == FitKey("D33", "C", "IA", "M"):
        sign = pop.types[::128, 1:2]
        d = np.array([103 / 1120, -37 / 5376])
        check.close("C nuisance means", moments["mean_stack"][:, 2:], 0.0)
        check.close("C theta means", moments["mean_stack"][:, :2], sign * [3 / 28, -9 / 70])
        check.close("C projected means", means, sign * d, gate["centering_tol"])
        out["raw_excess"] = moments["raw"] - moments["centered"]
        check.close("C raw excess", out["raw_excess"], np.outer(d, d), gate["centering_tol"])
    return moments["centered"]


def verify_comparisons(variances, check, gate):
    out = {}
    tol = gate["covariance_tol"]
    check.scope = "study2"
    for label, (design, spec), gain in zip(
        targets.E_CELLS,
        targets.E_CELLS.values(),
        ([0, 0], [9.83, 12.13], [26.92, 30.74], [2.76, 3.31], [0, 0]),
        strict=True,
    ):
        p, j = (variances[FitKey(design, "B", m, spec)] for m in ("P", "J"))
        out[label] = targets.gains(j, p)
        check.close(label + " rounded gain", out[label], gain, 0.005)
        if label in ("E0", "E4"):
            check.close(label + " equality", j, p, tol)
    check.scope = "study3"
    for design, order in zip(("D30", "D33", "D36"), ("IJP", "JIP", "JPI"), strict=True):
        v = {m: variances[FitKey(design, "B", m, "L0")] for m in order}
        out[design] = {m: targets.gains(v[m], v["I"]) for m in "PJ"}
        for a, b in zip(order, order[1:]):
            check.require(design + " " + a + " < " + b, np.linalg.eigvalsh(v[b] - v[a])[0] > 0.0)
        for m in "PJ":
            check.close("L2 pair equality", variances[FitKey(design, "B", m, "L2")], v["J"], tol)
    i0 = variances[FitKey("D30", "B", "I", "L0")]
    slope = (variances[FitKey("D36", "B", "I", "L0")] - i0) / 36
    for m, other in (("J", targets.AUG), ("P", targets.PAIR)):
        critical = targets.crossings(i0, slope, variances[FitKey("D33", "B", m, "L0")])
        out["I_vs_" + m] = critical
        ref = targets.crossing_reference(other)
        check.close("crossings " + m, critical, ref, tol)
    return out
