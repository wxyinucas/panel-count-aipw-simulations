"""Observed-data equations for the three positions of comparison v1.1.

Rows are centers (or weighted support points for deterministic integration).
Stack order: theta, position/edge-major logits, then the two regression slopes.
"""

import numpy as np

from .registry import FitKey

LEFT, RIGHT = np.triu_indices(3, 1)
Z = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
W, X = Z.T
ELL = np.array([1.0, 0.0, -1.0])


class FitError(ValueError):
    def __init__(self, code, **info):
        super().__init__(code)
        self.code, self.info = code, info


def geometry(gamma):
    h = np.exp(gamma * X)
    c = h[:, None] * (Z - h @ Z / h.sum())
    v = (h[LEFT] * h[RIGHT] / h.sum())[:, None] * (Z[LEFT] - Z[RIGHT])
    return h, c, v


def features(spec, v, u, marker, pair):
    """Direct logits; even with common features, coefficients are per edge."""
    ones = np.ones_like(u)
    vv = v[:, None] * ones
    if spec == "M":
        return ones[..., None]
    if spec == "K" and not pair:
        t3 = u.sum(axis=1) * marker
        cell = ((v + 1) * 2 + (t3 + 3) // 2).astype(int)
        return np.broadcast_to(np.eye(8)[cell, None, :], (*u.shape, 8))
    terms = [ones, vv]
    if spec in ("L1", "L2"):
        d = u[:, LEFT] - u[:, RIGHT] if pair else u
        terms.append(d)
        if spec == "L2":
            terms.append(vv * d)
    return np.stack(terms, axis=-1)


class Equations:
    """No DGM parameters, hidden outcomes, center types or true probabilities."""

    def __init__(self, anchor, increments, request: FitKey, *, marker=None, weights=None):
        if not isinstance(request, FitKey):
            raise TypeError("an explicit fit request including the mask is required")
        method, spec = request.method, request.spec
        if request.mask not in ("B", "U", "C") or (
            request.mask != "B" and (request.design != "D33" or spec not in ("K", "M"))
        ):
            raise ValueError("invalid observation mask for this request")
        if request.needs_marker != (marker is not None):
            raise ValueError("the previsit marker is required only for C-K individual fits")
        # A missing count must be NaN. Never encode missingness with a zero.
        anchor = np.asarray(anchor)
        d = np.asarray(increments, dtype=float)
        n = len(d)
        if not n or d.shape != (n, 3) or anchor.shape != d.shape:
            raise ValueError("need n x 3 anchor and increment arrays")
        if not np.isin(anchor, [0, 1, 2, 3]).all():
            raise ValueError("invalid anchor code")
        if np.isinf(d).any() or np.any(d < 0):
            raise ValueError("invalid increment")
        if weights is None and np.any(d[~np.isnan(d)] % 1):
            raise ValueError("observed increments must be counts")
        if method not in ("I", "IA", "P", "J") or spec not in ("M", "K", "L0", "L1", "L2"):
            raise ValueError("unknown method or specification")
        self.pair = method in ("P", "J")
        self.augmented = method in ("IA", "J")
        if spec == "L1" and not self.pair:
            raise ValueError("L1 is a joint model only")
        self.method, self.spec = method, spec
        anchor = anchor.astype(int)
        v = 2 * (anchor // 2) - 1
        if not np.all(v == v[:, :1]):
            raise ValueError("inconsistent common anchor sign")
        v, u = v[:, 0], 2.0 * (anchor % 2) - 1
        if marker is None:
            marker = np.ones(n)
        marker = np.asarray(marker)
        if marker.shape != (n,) or not np.isin(marker, [-1, 1]).all():
            raise ValueError("invalid previsit marker")
        self.weights = np.full(n, 1 / n) if weights is None else np.asarray(weights, float)
        if (
            self.weights.shape != (n,)
            or not np.all(self.weights > 0)
            or abs(self.weights.sum() - 1) > 1e-12
        ):
            raise ValueError("invalid measure")
        self.x = features(spec, v, u, marker, self.pair)
        self.s = np.stack((v[:, None] * ELL, u - u.mean(axis=1, keepdims=True)), axis=2)
        self.dx = self.s[:, LEFT] - self.s[:, RIGHT]
        present = ~np.isnan(d)
        self.b = (present[:, LEFT] & present[:, RIGHT]).astype(float)
        self.indicator = self.b if self.pair else present.astype(float)
        # Remove singletons entirely for P/J, including in the input fingerprint.
        if self.pair:
            present &= present.sum(axis=1, keepdims=True) >= 2
        self.present = present
        self.d = np.where(present, d, 0.0)
        self.logit_end = 2 + 3 * self.x.shape[-1]
        self.dim = self.logit_end + 2 * self.augmented

    def probability(self, zeta):
        eta = np.einsum("nef,ef->ne", self.x, zeta.reshape(3, -1))
        return 1 / (1 + np.exp(-eta))

    def logit_score(self, prob):
        return (self.x * (self.indicator - prob)[..., None]).reshape(len(prob), -1)

    def logit_information(self, prob):
        w = self.weights[:, None] * prob * (1 - prob)
        return np.einsum("nef,neg->efg", self.x * w[..., None], self.x)

    def _residual(self, theta, d):
        h, c, v = geometry(theta[1])
        r = np.where(self.present, (d - theta[0] * W) / h, 0.0)
        return c, v, r, r[:, LEFT] - r[:, RIGHT]

    def regression(self, theta):
        """Re-solve the unweighted complete-pair normal equations at each theta."""
        if not self.augmented:
            return np.empty(0)
        _, v, _, delta = self._residual(theta, self.d)
        w = self.weights[:, None] * self.b * (v * v).sum(axis=1)
        xt = (w[..., None] * self.dx).reshape(-1, 2).T
        try:
            return np.linalg.solve(xt @ self.dx.reshape(-1, 2), xt @ delta.ravel())
        except np.linalg.LinAlgError as exc:
            raise FitError("singular_regression") from exc

    def scores(self, nu, *, counts=None):
        """One row per center; counts override is for affine moment integration."""
        c, v, r, delta = self._residual(nu[:2], self.d if counts is None else counts)
        prob = self.probability(nu[2 : self.logit_end])
        ratio = self.indicator / prob
        nuisance = [self.logit_score(prob)]
        predicted = 0.0
        if self.augmented:
            alpha = nu[-2:]
            diff = self.dx @ alpha
            # X_e = v_e dx_e^T. The squares are analytic also for complex steps.
            error = self.b * (delta - diff) * (v * v).sum(axis=1)
            nuisance.append(np.einsum("ne,nef->nf", error, self.dx))
            predicted = diff if self.pair else self.s @ alpha
        target = delta if self.pair else r
        psi = (predicted + ratio * (target - predicted)) @ (v if self.pair else c)
        return np.column_stack([psi, *nuisance])

    def mean(self, nu):
        return self.weights @ self.scores(nu)

    def profile(self, theta, logits):
        return np.concatenate((theta, logits, self.regression(theta)))

    def jacobian(self, nu):
        """Complex step on the full stack, not the profiled estimating equation."""
        return np.column_stack(
            [self.mean(nu + 1j * 1e-24 * e).imag / 1e-24 for e in np.eye(self.dim)]
        )

    def projection_jacobian(self, nu):
        """Full stack at a fitted point, exploiting separate edge/position logits.

        The estimating score depends on each logit through its own inverse
        probability. The unweighted regression equations do not depend on logits.
        Keep the direct complex steps for theta and any regression coefficients.
        """
        jac = np.zeros((self.dim, self.dim))
        for j in (*range(2), *range(self.logit_end, self.dim)):
            perturbed = nu.astype(complex)
            perturbed[j] += 1j * 1e-24
            jac[:, j] = self.mean(perturbed).imag / 1e-24

        prob = self.probability(nu[2 : self.logit_end])
        c, v, r, delta = self._residual(nu[:2], self.d)
        error = delta if self.pair else r
        if self.augmented:
            error = error - (self.dx if self.pair else self.s) @ nu[-2:]
        # d(1/p)/d(logit p) = -(1-p)/p. Do not drop this block even
        # when its population counterpart vanishes under a correct regression.
        w = -self.weights[:, None] * self.indicator * (1 - prob) / prob * error
        slopes = np.einsum("ne,nef->ef", w, self.x)
        design = v if self.pair else c
        jac[:2, 2 : self.logit_end] = (design.T[:, :, None] * slopes).reshape(2, -1)
        width = self.x.shape[-1]
        for pos, info in enumerate(self.logit_information(prob)):
            block = slice(2 + pos * width, 2 + (pos + 1) * width)
            jac[block, block] = -info
        return jac
