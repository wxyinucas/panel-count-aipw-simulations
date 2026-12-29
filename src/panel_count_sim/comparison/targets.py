"""Independent, unrounded v1.1 references. Never imported by the estimators."""

import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigvalsh

TRUTH = np.array([1.0, np.log(2.0)])
S = np.array([[-0.75, 6.0], [0.5, -12.0]])
PARAMETERS = {
    "D03": (0.0, 3.0),
    "D15": (1.5, 3.0),
    "D30": (3.0, 0.0),
    "D33": (3.0, 3.0),
    "D36": (3.0, 6.0),
}

# Independent transcription of the v1.1 paper rows, not the dispatch algorithm.
E_CELLS = {
    "E0": ("D03", "L0"),
    "E1": ("D15", "L0"),
    "E2": ("D33", "L0"),
    "E3": ("D33", "L1"),
    "E4": ("D33", "L2"),
}
H_CELLS = {"H0": "D30", "H1": "D33", "H2": "D36"}


def expected_references():
    """Only pair methods may pool masks; only their K logits equal L0."""
    for mask in ("B", "U", "C"):
        for spec in ("M", "K"):
            for method in ("I", "IA", "P", "J"):
                requested = f"D33/{mask}/{method}/{spec}"
                actual = requested
                if method in ("P", "J"):
                    actual = f"D33/B/{method}/" + {"M": "M", "K": "L0"}[spec]
                formal = method == "J" or (spec == "K" and method in ("I", "P"))
                yield (
                    "1B",
                    f"{mask}-{spec}",
                    requested,
                    actual,
                    "formal" if formal else "diagnostic",
                    mask != "C" and spec == "M",
                    (800,) if spec == "K" else (200, 800),
                )
    for cell, (design, spec) in E_CELLS.items():
        for method in ("P", "J"):
            key = f"{design}/B/{method}/{spec}"
            yield ("2", cell, key, key, "formal", True, (200, 800))
    for cell, design in H_CELLS.items():
        for spec in ("L0", "L2"):
            for method in ("I", "P", "J"):
                key = f"{design}/B/{method}/{spec}"
                yield ("3", cell, key, key, "formal", spec == "L0", (200, 800))


def profile_reference(key, theta):
    r = 2 * np.exp(-theta[1])
    x, y = 1 - theta[0], 12 * (r - 1)
    d = ((4 + r * r) * x - 2 * y) / (2 * (3 + r * r))
    a, _ = PARAMETERS[key.design]
    alpha = np.array([1 + 7 * d / 25, a * (6 * (1 + r) + r * r) / (12 + r * r)])
    k = t = 0.0
    if key.spec == "M":
        if key.mask == "U" and key.method in ("I", "IA"):
            k = 3 / 35
        t = {"I": 1 / 7, "IA": -d / 25, "P": 7 / 25, "J": -49 * d / 625}[key.method]
    transform = np.array([[2 + r, -2], [-2, 4]]) / (2 * (1 + r))
    return transform @ [x + k + 2 * t, y - r * k + t], alpha


def root_reference(key):
    if key.spec != "M":
        return TRUTH
    k = 3 / 35 if key.mask == "U" and key.method in ("I", "IA") else 0.0
    t = {"I": 1 / 7, "P": 7 / 25}.get(key.method, 0.0)
    if key.method == "IA" and k:

        def offset(r):
            return k * (r * r + 2 * r + 4) / (48 * (r * r + 3))

        t = offset(brentq(lambda r: (12 - k) * r - 12 + offset(r), 0.5, 2.0, xtol=1e-15))
    return np.array([1 + k + 2 * t, np.log(2 * (12 - k) / (12 - t))])


def individual(delta_squared):
    x = delta_squared
    return np.array([[317 / 4 + 1.5 * x, 13 / 4 + x / 16], [13 / 4 + x / 16, 257 / 576 + x / 96]])


PAIR = np.array([[953 / 8, 1885 / 384], [1885 / 384, 353 / 512]])
AUG = np.array([[1393 / 16, 343 / 96], [343 / 96, 489 / 1024]])


def variance_reference(key):
    a, delta = PARAMETERS[key.design]
    if key.method == "I":
        return individual(delta**2 - (9 if key.spec == "L2" else 0))
    c = np.array([[0.75, -0.5], [-0.5, 1.0], [-0.25, -0.5]])
    v = np.array([[0.5, -0.5], [0.25, 0.0], [0.0, 0.5]])
    g, k = c.T @ c, 2 * v.T @ v
    inv = np.linalg.inv(S)
    j = AUG + (a * a - 9) * (inv @ g @ inv.T)
    if key.method == "J":
        return j
    p = np.array([0.5, 2 / 3])
    q, u = p * p, (1 - p) / p
    lam = (1 - q).sum() / (q * (1 - q)).sum()
    w = {"L0": 1.0, "L1": 1 - lam * q, "L2": 0.0}[key.spec]
    return j + a * a * inv @ ((w * w * u).mean() * g + (w * w * u / p).mean() * k) @ inv.T


def crossings(i0, slope, other):
    """Two diagonal and two generalized-eigenvalue crossings in delta."""
    return np.r_[
        np.sqrt(np.diag(other - i0) / np.diag(slope)), np.sqrt(eigvalsh(other - i0, slope))
    ]


def crossing_reference(other):
    """Solve det(V_I - other) = 0 in x=delta^2 without generalized eigenvalues."""
    a, b, c = 3 / 2, 1 / 16, 1 / 96
    d, e, f = other[0, 0] - 317 / 4, other[0, 1] - 13 / 4, other[1, 1] - 257 / 576
    quadratic = a * c - b * b
    linear = 2 * b * e - a * f - c * d
    radical = np.sqrt(linear**2 - 4 * quadratic * (d * f - e * e))
    roots = (-linear + np.array([-radical, radical])) / (2 * quadratic)
    return np.sqrt([d / a, f / c, *roots])


def gains(numerator, denominator):
    return 100 * (1 - numerator.diagonal() / denominator.diagonal())


def analytic_only(u_ia, check):
    """Sections 4.1 and 6.1: neither changes the design nor invokes a fit."""

    def shifted(theta):
        psi, alpha = profile_reference(u_ia, theta)
        h = np.array([1.0, np.exp(theta[1]), 1.0])
        z = np.eye(3, 2)
        c = h[:, None] * (z - h @ z / h.sum())
        return psi - alpha[1] * (c[0] - c[1]) / 35

    check.close("shifted IA", shifted(TRUTH), 0.0)
    s = np.column_stack([shifted(TRUTH + 1e-24j * e).imag / 1e-24 for e in np.eye(2)])
    singular = np.linalg.svdvals(s)[-1]
    check.close("shifted IA minimum singular value", singular, 0.42931, 5e-6)
    comparisons = {}
    for delta, expected in ((0, [-23.93, -24.46]), (3, [-3.96, -0.02]), (6, [29.93, 37.06])):
        ia = individual(delta**2) - 6 * (individual(1) - individual(0))
        gain = gains(AUG, ia)
        check.close("J vs IA rounded gain", gain, expected, 0.005)
        eig = np.linalg.eigvalsh(ia - AUG)
        if delta == 3:
            check.require("indefinite H1 IA-J", eig[0] < 0 < eig[1])
        comparisons[str(delta)] = dict(variance=ia, gain_percent=gain, difference_eigenvalues=eig)
    return dict(shifted_U_root=TRUTH, shifted_U_smin=singular, J_vs_IA_by_delta=comparisons)
