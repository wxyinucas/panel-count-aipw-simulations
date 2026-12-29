"""Finite support and exact conditional Poisson moments. No sampler."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .equations import Equations
from .registry import FitKey


@dataclass(frozen=True)
class Population:
    design: str
    mask: str
    types: np.ndarray
    anchor: np.ndarray
    attended: np.ndarray
    mean: np.ndarray
    probability: np.ndarray
    marginal: np.ndarray
    joint: np.ndarray

    @property
    def mass(self):
        # Each block is one of 4 x 16 equally weighted previsit histories.
        return self.probability / 64

    def equations(self, method, spec):
        key = FitKey(self.design, self.mask, method, spec)
        return Equations(
            self.anchor,
            np.where(self.attended, self.mean, np.nan),
            key,
            weights=self.mass,
            marker=self.types[:, 1] if key.needs_marker else None,
        )


def enumerate_population(protocol, design, mask):
    """Four deterministic types x sixteen histories x eight attendance vectors."""
    doc = protocol.document
    m, d = doc["model"], doc["designs"][design]
    if mask not in ("B", "U", "C") or (mask != "B" and design != "D33"):
        raise ValueError("mask not available for this DGM")
    histories = list(product((-1, 1), repeat=4))
    patterns = list(product((0, 1), repeat=3))
    rows = list(product(m["center_types"], histories, patterns))
    types, signs, attended = map(np.asarray, zip(*rows))
    z, marker = types.T
    v, u = signs[:, 0], signs[:, 1:]
    anchor = 2 * (v[:, None] == 1) + (u == 1)
    h = m["exp_gamma"] ** np.array(m["X"])
    mean = m["spacing"] * m["beta"] * np.array(m["W"]) + h * (
        m["baseline"] + d["delta"] * z[:, None] + v[:, None] * m["l"] + d["a"] * u
    )
    p = np.array([num / den for num, den in m["p_by_V"]])[(v + 1) // 2]
    t = u.mean(axis=1) * (marker if mask == "C" else 1)
    shift = (0 if mask == "B" else m["epsilon"]) * t[:, None] * m["w"]
    prob = np.prod(np.where(attended, p[:, None], 1 - p[:, None]), axis=1)
    single = attended.sum(axis=1) == 1
    prob[single] += (attended * shift).sum(axis=1)[single]
    return Population(
        design,
        mask,
        types,
        anchor,
        attended.astype(bool),
        mean,
        prob,
        p[:, None] + shift,
        np.repeat(p[:, None] ** 2, 3, axis=1),
    )


def projected_moments(pop, eq, nu, projection):
    """Integrate the *entire* influence, including fitted nuisance equations.

    Scores at fixed nu are affine in D. A unit displacement recovers the
    coefficient of each independent Poisson count including all repeated
    uses of that count on overlapping edges. Missing counts stay masked.
    """
    scores = eq.scores(nu)
    u = projection.influence(scores)
    raw = (u.T * pop.mass) @ u
    for j in range(3):
        shifted = eq.d.copy()
        shifted[:, j] += eq.present[:, j]
        slope = projection.influence(eq.scores(nu, counts=shifted) - scores)
        raw += (slope.T * (pop.mass * pop.mean[:, j])) @ slope
    by_type = 4 * pop.mass.reshape(4, 128, 1)
    means = (by_type * u.reshape(4, 128, 2)).sum(axis=1)
    stack_means = (by_type * scores.reshape(4, 128, -1)).sum(axis=1)
    centered = raw - means.T @ means / 4
    return dict(raw=raw, centered=centered, mean_influence=means, mean_stack=stack_means)


def check_support(pop, check):
    """Independent probability, centering and pair checks on every history."""
    a = pop.attended.reshape(64, 8, 3).astype(float)
    q = pop.probability.reshape(64, 8)
    check.require("positive support", q.min() > 0 and pop.mean.min() > 0)
    check.close("normalization", q.sum(axis=1), 1.0)
    k = pop.anchor[::8]
    v = 2 * (k[:, 0] // 2) - 1
    u = 2 * (k % 2) - 1
    p = (7 + v) / 12
    t = u.mean(axis=1)
    if pop.mask == "C":
        t = t * pop.types[::8, 1]
    rho = p[:, None] + (pop.mask != "B") * 0.05 * t[:, None] * np.array([1, -1, 0])
    check.close("marginals", np.einsum("na,nai->ni", q, a), rho)
    check.close("marginal reference", pop.marginal, np.repeat(rho, 8, axis=0))
    b = a[:, :, [0, 0, 1]] * a[:, :, [1, 2, 2]]
    check.close("joint", np.einsum("na,nai->ni", q, b), p[:, None] ** 2)
    check.close("joint reference", pop.joint, np.repeat(p**2, 8)[:, None])
    check.close("overlapping edges", (q * b[..., 0] * b[..., 1]).sum(axis=1), p**3)
    check.close("P(M=1)", (q * (a.sum(axis=2) == 1)).sum(axis=1), 3 * p * (1 - p) ** 2)
    check.require("positivity", pop.joint.min() >= 0.25 and pop.marginal.min() >= 0.45)
    # Full-risk-set and pair scores compared before any averaging.
    for beta, ratio in ((1.0, 2.0), (-0.5, 0.8)):
        h = np.array([1.0, ratio, 1.0])
        z = np.eye(3, 2)
        e = pop.mean - beta * z[:, 0]
        centered = e @ (z - h @ z / h.sum())
        pair = (
            sum(
                (h[j] * e[:, i] - h[i] * e[:, j])[:, None] * (z[i] - z[j])
                for i, j in ((0, 1), (1, 2), (0, 2))
            )
            / h.sum()
        )
        check.close("full score identity", centered, pair)
        if beta == 1:
            check.close("centerwise full score", centered.reshape(4, 128, 2).mean(axis=1), 0.0)
    return dict(
        support=len(pop.mass),
        min_pattern=q.min(),
        min_individual=rho.min(),
        min_pair=pop.joint.min(),
        min_poisson_mean=pop.mean.min(),
    )
