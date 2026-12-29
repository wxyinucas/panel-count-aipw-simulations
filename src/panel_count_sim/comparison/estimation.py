"""Profiled estimates, joint-root cross-check and cluster influence projection."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .equations import LEFT, RIGHT, W, X, Equations, FitError, geometry
from .registry import FitKey, Solver


def _check_overlap(eq):
    """Separation for the finite designs: intercepts, or lines within V strata."""
    for j in range(3):
        x, y = eq.x[:, j], eq.indicator[:, j]
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise FitError("rank_deficient_logit", position=j)
        if eq.spec == "L1" or (eq.spec == "L2" and eq.pair):
            # L1 has a common slope, L2 has two separate slopes. At a tie
            # the separating line may be weak (quasi-complete separation).
            slopes = []
            for v in (-1, 1):
                a = x[(x[:, 1] == v) & (y == 0), 2]
                b = x[(x[:, 1] == v) & (y == 1), 2]
                if not a.size or not b.size:
                    raise FitError("separation", position=j)
                slopes.append([a.max() <= b.min(), b.max() <= a.min()])
            separate = np.all(slopes, axis=0).any() if eq.spec == "L1" else np.any(slopes)
        else:
            # M, K, L0 and marginal L2 are saturated on their supports.
            separate = any(np.linalg.matrix_rank(x[y == level]) < x.shape[1] for level in (0, 1))
        if separate:
            raise FitError("separation", position=j)


def fit_logits(eq: Equations, cfg: Solver):
    _check_overlap(eq)
    z = np.full((3, eq.x.shape[-1]), float(cfg.initial_logit))
    for _ in range(cfg.max_evaluations):
        p = eq.probability(z)
        score = (eq.weights @ eq.logit_score(p)).reshape(3, -1)
        if np.max(np.abs(score)) < cfg.optimizer_tol:
            return z.ravel()
        info = eq.logit_information(p)
        try:
            step = np.linalg.solve(info, score[..., None])[..., 0]
        except np.linalg.LinAlgError as exc:
            raise FitError("rank_deficient_logit") from exc
        z += step / max(1.0, np.max(abs(step)) / 3)
        if np.max(abs(z)) >= cfg.logit_limit:
            raise FitError("logit_boundary")
    raise FitError("logit_nonconvergence")


def _bounds(eq, cfg):
    limits = [cfg.logit_limit] * (eq.logit_end - 2) + [cfg.alpha_limit] * (eq.dim - eq.logit_end)
    return np.column_stack((cfg.theta_bounds, np.outer([-1, 1], limits)))


class ProfileScore:
    """Exact per-fit reduction for the fixed three-position design.

    Since X is binary and W*X=0, each observed R is linear in
    (1, beta, exp(-gamma)). Only its coefficients are reduced across
    centers. Geometry and the complete-pair regression still vary with theta.
    """

    def __init__(self, eq: Equations, logits):
        self.pair = eq.pair
        self.augmented = eq.augmented
        r = np.stack((eq.d * (1 - X), -W * eq.present, eq.d * X), axis=-1)
        delta = r[:, LEFT] - r[:, RIGHT]
        ratio = eq.indicator / eq.probability(logits)
        weights = eq.weights[:, None]
        self.ipw = np.einsum("ne,nef->ef", weights * ratio, delta if self.pair else r)
        if self.augmented:
            self.correction = np.einsum(
                "ne,nef->ef", weights * (1 - ratio), eq.dx if self.pair else eq.s
            )
            # IA also trains on complete pairs, never on individual attendees.
            wt_dx = (weights * eq.b)[..., None] * eq.dx
            self.gram = np.einsum("nei,nej->eij", wt_dx, eq.dx)
            self.rhs = np.einsum("nei,nej->eij", wt_dx, delta)

    def __call__(self, theta):
        h, c, v = geometry(theta[1])
        basis = np.array([1.0, theta[0], 1.0 / h[1]])
        score = self.ipw @ basis
        if self.augmented:
            # Keep squares analytic for the complex-step profile derivative.
            scale = (v * v).sum(axis=1)
            gram = np.einsum("e,eij->ij", scale, self.gram)
            rhs = np.einsum("e,eij->ij", scale, self.rhs)
            try:
                alpha = np.linalg.solve(gram, rhs @ basis)
            except np.linalg.LinAlgError as exc:
                raise FitError("singular_regression") from exc
            score += self.correction @ alpha
        return score @ (v if self.pair else c)

    def jacobian(self, theta):
        """Differentiate the entire profile, including the refit of alpha."""
        beta, gamma = theta
        return np.column_stack(
            (self((beta + 1j * 1e-24, gamma)).imag, self((beta, gamma + 1j * 1e-24)).imag)
        ) / 1e-24


def solve(eq: Equations, cfg: Solver, *, joint=False, tolerance=None):
    """Only observed equations and numerical controls enter root selection."""
    tol = cfg.sample_residual_tol if tolerance is None else tolerance
    bounds = _bounds(eq, cfg)
    if joint:

        def expand(x):
            return x

        fun, jac = eq.mean, eq.jacobian
    else:
        logits = fit_logits(eq, cfg)

        def expand(x):
            return eq.profile(x, logits)

        # Only optimizer iterations use the reduction. Re-expand every
        # candidate and independently verify its full observed-data stack.
        fun = ProfileScore(eq, logits)
        jac = fun.jacobian
    candidates, attempts = [], []
    for start in cfg.theta_starts:
        initial = np.asarray(start, dtype=float)
        if joint:
            initial = np.r_[
                initial,
                np.full(eq.logit_end - 2, cfg.initial_logit),
                np.full(eq.dim - eq.logit_end, cfg.initial_alpha),
            ]
        result = least_squares(
            fun,
            initial,
            jac=jac,
            bounds=bounds[:, : len(initial)],
            x_scale="jac",
            xtol=cfg.optimizer_tol,
            gtol=cfg.optimizer_tol,
            ftol=cfg.optimizer_tol,
            max_nfev=cfg.max_evaluations,
        )
        nu = expand(result.x)
        residual = float(np.max(np.abs(eq.mean(nu))))
        prob = eq.probability(nu[2 : eq.logit_end])
        status = "interior"
        if not np.isfinite(nu).all() or not np.isfinite(residual):
            status = "nonfinite"
        elif np.any(nu - bounds[0] <= cfg.boundary_tol) or np.any(
            bounds[1] - nu <= cfg.boundary_tol
        ):
            status = "boundary"
        elif min(prob.min(), 1 - prob.max()) <= cfg.min_working_probability:
            status = "probability_boundary"
        elif residual > tol:
            status = "no_root" if result.status else "evaluation_limit"
        elif not any(np.max(abs(nu - root)) <= cfg.dedup_tol for root in candidates):
            candidates.append(nu)
        attempts.append(
            dict(
                start=start,
                solution=nu.tolist(),
                residual=residual,
                status=status,
                evaluations=result.nfev,
            )
        )
    if len(candidates) != 1:
        failures = {a["status"] for a in attempts}
        code = (
            "multiple_roots"
            if candidates
            else (failures.pop() if len(failures) == 1 else "no_root")
        )
        raise FitError(code, attempts=attempts, distinct=len(candidates))
    return candidates[0], attempts


@dataclass(frozen=True)
class Projection:
    stack: np.ndarray
    nuisance: np.ndarray
    profile: np.ndarray
    operator: np.ndarray

    def influence(self, scores):
        return scores @ self.operator.T


def project(eq, nu, cfg):
    jac = eq.projection_jacobian(nu)
    k = jac[2:, 2:]
    for matrix in (jac, k):
        if np.linalg.svdvals(matrix)[-1] <= cfg.rank_tol:
            raise FitError("rank_deficient_stack")
    adjust = np.linalg.solve(k.T, jac[:2, 2:].T).T
    s = jac[:2, :2] - adjust @ jac[2:, :2]
    operator = -np.linalg.solve(s, np.column_stack((np.eye(2), -adjust)))
    return Projection(jac, k, s, operator)


@dataclass(frozen=True)
class Estimate:
    nu: np.ndarray
    projection: Projection
    influence: np.ndarray
    covariance: np.ndarray
    attempts: list
    inference_error: str | None


def fit(anchor, increments, request: FitKey, cfg: Solver, *, marker=None):
    """Equal-weight empirical fit. The raw projected meat is diagnostic for C-M-IA."""
    eq = Equations(anchor, increments, request, marker=marker)
    return fit_equations(eq, cfg)


def fit_equations(eq: Equations, cfg: Solver):
    """Fit the same empirical inputs that were checked for reuse by the worker."""
    if not np.all(eq.weights == 1 / len(eq.weights)):
        raise ValueError("empirical covariance requires equal center weights")
    nu, attempts = solve(eq, cfg)
    projection = project(eq, nu, cfg)
    u = projection.influence(eq.scores(nu))
    cov = u.T @ u / len(u) ** 2
    error = None
    if (
        not np.isfinite(cov).all()
        or np.any(cov.diagonal() <= 0)
        or np.linalg.eigvalsh(cov)[0] < -cfg.psd_tol
    ):
        error = "invalid_covariance"
    return Estimate(nu, projection, u, cov, attempts, error)
