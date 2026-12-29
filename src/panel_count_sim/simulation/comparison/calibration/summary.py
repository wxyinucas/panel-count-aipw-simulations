"""Reconstruct every row from unique records, retaining failures."""

from statistics import NormalDist

import numpy as np

from ....comparison import targets


def coverage(hits, count, z):
    """Binomial Monte Carlo uncertainty, including the boundaries."""
    p = hits / count
    center = (hits + z**2 / 2) / (count + z**2)
    radius = z * np.sqrt(count * p * (1 - p) + z**2 / 4) / (count + z**2)
    return dict(
        cp=p,
        cp_mcse=np.sqrt(p * (1 - p) / count),
        cp_wilson=[0.0 if not hits else center - radius, 1.0 if hits == count else center + radius],
    )


def row_metrics(row, estimates, ses, reasons, n, gates):
    estimated = np.isfinite(estimates).all(axis=1)
    inferred = estimated & np.isfinite(ses).all(axis=1)
    x, y, se = estimates[estimated], estimates[inferred], ses[inferred]
    root = targets.root_reference(row.fit)
    controls = gates["review"]
    z = NormalDist().inv_cdf((1 + gates["nominal_wald_and_wilson"]) / 2)
    stats = {}
    for j, name in enumerate(("beta", "gamma")):
        flags = []
        v = dict(review=flags)
        if len(x):
            err = x[:, j] - targets.TRUTH[j]
            v.update(
                bias=err.mean(), rmse=np.sqrt(np.mean(err**2)), root_error=x[:, j].mean() - root[j]
            )
        if len(x) >= 2:
            sd = x[:, j].std(ddof=1)
            v.update(mcsd=sd, bias_mcse=sd / np.sqrt(len(x)))
            if not sd or abs(v["root_error"]) > controls["mcse_multiplier"] * v["bias_mcse"]:
                flags.append("population_root")
        else:
            flags.append("too_few_estimates")
        if len(y):
            hits = int(np.sum(abs(y[:, j] - targets.TRUTH[j]) <= z * se[:, j]))
            v.update(avg_se=se[:, j].mean(), hits=hits, **coverage(hits, len(y), z))
        # Only divide AvgSE by the MCSD on the very same inference IDs.
        matched = y[:, j].std(ddof=1) if len(y) >= 2 else None
        v.update(inference_mcsd=matched, avgse_mcsd=v["avg_se"] / matched if matched else None)
        if row.scope == "formal":
            for metric, limit in (("avgse_mcsd", "avgse_mcsd"), ("cp", "coverage")):
                lo, hi = controls[limit]
                if v.get(metric) is None or not lo <= v[metric] <= hi:
                    flags.append(metric)
        stats[name] = v
    return dict(
        fit=row.fit.name,
        inferential_scope=row.scope,
        primary=row.primary,
        metrics=stats,
        n_attempted=len(estimates),
        n_estimate=len(x),
        n_inference=len(y),
        estimate_failure_rate=1 - len(x) / len(estimates),
        inference_failure_rate=1 - len(y) / len(estimates),
        reasons=dict(reasons),
        n_cov=(n * np.cov(x, rowvar=False, ddof=1)).tolist() if len(x) >= 2 else None,
    )


def failure_kind(status, code, gates):
    if status == "estimate_failed" and code in gates["estimate_failure_codes"]:
        return "estimation"
    if status == "inference_failed" and code in gates["inference_failure_codes"]:
        return "inference"
    return "technical"
