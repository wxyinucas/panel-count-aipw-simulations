"""Paired Monte Carlo uncertainty. A draw indexes attempted IDs, never successes."""

import numpy as np

from ....comparison import targets
from ..sampling import array_digest


def resamples(rng, boot, stage, design, n, count):
    """One common index matrix per (stage, design, n), independent of method."""
    spawn = (rng["stage_codes"][stage], rng["design_codes"][design], n)
    seed = boot["stages"][stage]
    gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=spawn)))
    ids = gen.integers(0, count, size=(boot["draws"], count), dtype=np.int64)
    return ids, dict(seed=seed, spawn_key=list(spawn), indices_sha256=array_digest(ids))


def paired_moments(values, ids, minimum):
    """Row zero is the original intersection. Other rows keep bootstrap multiplicities.

    values: (attempted IDs, fits in the comparison, beta/gamma). A missing
    estimate excludes the whole ID, but an SE-only failure does not.
    """
    size = len(values)
    if (
        ids.ndim != 2
        or ids.shape[1] != size
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= size
    ):
        raise ValueError("bootstrap indices do not match the attempted IDs")
    good = np.isfinite(values).all(axis=(1, 2))
    order = np.vstack((np.arange(size), ids))
    means = np.full((len(order), *values.shape[1:]), np.nan)
    variances = np.full_like(means, np.nan)
    if minimum != 2:
        raise ValueError("expected the two-distinct-ID rule")
    # Bound temporary arrays for larger stages. Subtract the first selected
    # value before averaging: an exactly constant reference has zero variance.
    for start in range(0, len(order), 64):
        block = order[start : start + 64]
        keep = good[block]
        lo = np.where(keep, block, size).min(axis=1)
        hi = np.where(keep, block, -1).max(axis=1)
        ok = hi > lo
        if not ok.any():
            continue
        loc = start + np.flatnonzero(ok)
        ref = values[lo[ok]]
        mask = keep[ok, :, None, None]
        count = mask.sum(axis=1)
        x = np.where(mask, values[block[ok]] - ref[:, None], 0.0)
        delta = x.sum(axis=1) / count
        means[loc] = ref + delta
        centered = np.where(mask, x - delta[:, None], 0.0)
        variances[loc] = (centered**2).sum(axis=1) / (count - 1)
    return good, means, variances


def gain(candidate, reference):
    ratio = np.divide(
        candidate, reference, out=np.full_like(candidate, np.nan), where=reference > 0
    )
    return 100 * (1 - ratio)


def uncertainty(series, target, cfg):
    """Separate validity, dispersion and percentile diagnostics per coordinate."""
    boot = cfg["bootstrap"]
    threshold = cfg["gates"]["review"]["mcse_multiplier"]
    out = {}
    for j, name in enumerate(("beta", "gamma")):
        point, draws = series[0, j], series[1:, j]
        valid = draws[np.isfinite(draws)]
        flags = []
        se = interval = None
        if not np.isfinite(point):
            point = None
            flags.append("undefined_point")
        elif len(valid) >= 2:
            se = float(valid.std(ddof=boot["sd_ddof"]))
            interval = np.quantile(
                valid, boot["quantiles"], method=boot["quantile_method"]
            ).tolist()
            if abs(point - target[j]) > threshold * se:
                flags.append("departure_from_target")
        if len(valid) < boot["review_below_valid"]:
            flags.append("few_valid_bootstrap_draws")
        out[name] = dict(
            value=point,
            target=target[j],
            mcse=se,
            mc_percentiles=interval,
            n_valid=len(valid),
            n_invalid=len(draws) - len(valid),
            review=flags,
        )
    return out


def compare(groups, estimates, ids, n, cfg):
    """One cell or a cross-spec sensitivity on the intersection of all methods."""
    keys = [(cell, method) for cell, members in groups.items() for method in members]
    fits = [groups[cell][method].fit for cell, method in keys]
    values = np.stack([estimates[key] for key in fits], axis=1)
    boot = cfg["bootstrap"]
    if len(ids) != boot["draws"]:
        raise ValueError("wrong bootstrap budget")
    good, means, variances = paired_moments(values, ids, boot["minimum_distinct_ids"])
    retained = np.flatnonzero(good).tolist()
    out = dict(n_common=len(retained), common_ids=retained, contrasts={})
    stats = {}
    for cell, members in groups.items():
        if cell.startswith("1B/"):
            pairs = [("IA", "I"), ("J", "P"), ("J", "IA")]
            kind = "signed_bias_difference"
        else:
            pairs = [("J", "P")] if cell.startswith("2/") else [("P", "I"), ("J", "I")]
            kind = "variance_gain_percent"
        for candidate, reference in pairs:
            i, j = (keys.index((cell, m)) for m in (candidate, reference))
            a, b = members[candidate].fit, members[reference].fit
            if kind == "signed_bias_difference":
                sample = means[:, i] - means[:, j]
                target = targets.root_reference(a) - targets.root_reference(b)
            else:
                sample = gain(variances[:, i], variances[:, j])
                target = targets.gains(targets.variance_reference(a), targets.variance_reference(b))
            stats.setdefault(candidate + "_vs_" + reference, []).append((sample, target))
    out["statistic"] = kind
    if len(groups) == 2:
        out["statistic"] += "_change_second_minus_first"
    elif len(groups) != 1:
        raise ValueError("expected one or two matched groups")
    for label, parts in stats.items():
        sample, target = parts[0]
        if len(groups) == 2:
            sample, target = parts[1][0] - sample, parts[1][1] - target
        out["contrasts"][label] = uncertainty(sample, target, cfg)
    if kind == "variance_gain_percent" and len(groups) == 1:
        out["paired_n_cov"] = {
            key.method: (n * np.cov(values[good, j], rowvar=False, ddof=1)).tolist()
            if len(retained) >= 2
            else None
            for j, key in enumerate(fits)
        }
    return out


def cross_cells(groups):
    """Never subtract gains estimated on different ID sets."""
    pairs = [("2/E2", "2/E3"), ("2/E2", "2/E4"), ("2/E3", "2/E4")]
    pairs += [(f"3/H{i}/L0", f"3/H{i}/L2") for i in range(3)]
    pairs += [(f"1B/B-{s}", f"1B/{m}-{s}") for s in ("M", "K") for m in ("U", "C")]
    pairs += [(f"1B/{m}-M", f"1B/{m}-K") for m in ("B", "U", "C")]
    for first, second in pairs:
        if first in groups and second in groups:
            yield first, second
