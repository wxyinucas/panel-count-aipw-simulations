"""G3 reconstruction: pool H IDs, but never lend an H-only ID to a prefix row."""

from collections import Counter, defaultdict

import numpy as np

from ....comparison import targets
from .. import plan, sampling, storage
from ..calibration import paired, summary
from ..calibration.protocol import comparisons, group
from . import execution
from .protocol import require_approval


def index_blocks(gen, draws, r, total):
    """Fixed attempted-ID allocation; all methods see identical prefix multiplicities."""
    prefix = gen.integers(0, r, size=(draws, r), dtype=np.int64)
    if total == r:
        return {r: prefix}
    suffix = gen.integers(r, total, size=(draws, total - r), dtype=np.int64)
    return {r: prefix, total: np.concatenate((prefix, suffix), axis=1)}


def samples(manifest, design, n, total):
    cfg, rng = manifest["config"], manifest["rng"]
    spawn = (rng["stage_codes"]["G3"], rng["design_codes"][design], n)
    seed = cfg["bootstrap_seed"]
    gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=spawn)))
    ids = index_blocks(gen, manifest["bootstrap"]["draws"], cfg["prefix"], total)
    return ids, dict(
        seed=seed,
        spawn_key=list(spawn),
        index_sha256={str(k): sampling.array_digest(v) for k, v in ids.items()},
    )


def extent(row, n, cfg):
    if row.study == "3" and n == 800:
        return cfg["study3_total_n800"]
    return cfg["prefix"]


def limited(success, attempted, cfg):
    return success * 100 < cfg["gates"]["minimum_success_percent"] * attempted


def summarize(pages, manifest, rows, n, design, records, limits):
    cfg = manifest["config"]
    lengths = {group(q): extent(q, n, cfg) for q in rows}
    total = max(lengths.values())
    gates = manifest["failure_policy"]
    groups = comparisons(rows, gates)
    est = {q.fit: np.full((total, 2), np.nan) for q in rows}
    ses = {k: np.full((total, 2), np.nan) for k in est}
    errors = defaultdict(dict)
    last = -1
    for i, (job, rec) in enumerate(records):
        last = i
        if job.key.rep != i or job.key.design != design or job.key.n != n:
            raise ValueError("wrong or missing G3 ID")
        active = {q for q in rows if i < lengths[group(q)]}
        if set(job.rows) != active:
            raise ValueError("prefix / suffix row leakage")
        for k in job.fits:
            label = job.key.fit_id(k)
            fit = rec["fits"][label]
            if fit["status"] != "estimate_failed":
                est[k][i] = fit["estimates"]
            if fit["status"] == "ok":
                ses[k][i] = fit["se"]
            else:
                errors[k][i] = fit["error"]["code"]
                pages["failures"][label] = dict(code=errors[k][i], status=fit["status"])
    if last + 1 != total:
        raise ValueError("incomplete ID range")
    for row in rows:
        k = row.fit
        size = lengths[group(row)]
        name = f"n{n}/{group(row)}/{row.request.method}"
        reasons = Counter(code for rep, code in errors[k].items() if rep < size)
        value = summary.row_metrics(row, est[k][:size], ses[k][:size], reasons, n, gates)
        pages["rows"][name] = value
        if limited(value["n_estimate"], size, cfg):
            limits.append(name + ":estimation")
        if row.scope == "formal" and limited(value["n_inference"], size, cfg):
            limits.append(name + ":inference")
        if k.name not in pages["targets"]:
            pages["targets"][k.name] = dict(
                truth=targets.TRUTH.tolist(), root=targets.root_reference(k).tolist()
            )
        if row.study != "1B":
            pages["targets"][k.name]["variance"] = targets.variance_reference(k).tolist()

    ids, stream = samples(manifest, design, n, total)
    pages["streams"][f"n{n}/{design}"] = stream
    for cells in [(k,) for k in groups] + list(paired.cross_cells(groups)):
        size = min(lengths[k] for k in cells)
        label = f"n{n}/" + "_to_".join(cells)
        result = paired.compare(
            {c: groups[c] for c in cells},
            {k: v[:size] for k, v in est.items()},
            ids[size],
            n,
            cfg | {"bootstrap": manifest["bootstrap"], "gates": gates},
        )
        pages["paired"][label] = dict(n_attempted=size, **result)
        if limited(result["n_common"], size, cfg):
            limits.append(label + ":paired")
        for contrast, coords in result["contrasts"].items():
            for coord, value in coords.items():
                if (
                    value["value"] is None
                    or value["n_valid"] < manifest["bootstrap"]["review_below_valid"]
                ):
                    limits.append(f"{label}/{contrast}/{coord}:uncertainty")


def reconstruct(root, protocol, batches, manifest):
    receipt = storage.read(root / "manifest.json")
    require_approval(manifest, receipt["authorization"])
    if (
        receipt["manifest"] != manifest
        or root.name != plan.digest(manifest)
        or (root / "stopped.json").exists()
        or (root / "errors").exists()
    ):
        raise ValueError("incomplete or modified G3 run")
    grouped = defaultdict(list)
    paths = set()
    for batch in batches.values():
        for job in batch:
            grouped[job.key.n, job.key.design].append(job)
            paths.add(storage.record_path(root, job))
    if len(paths) != manifest["config"]["counts"][0] or paths != set(
        (root / "records").rglob("*.json")
    ):
        raise ValueError("unexpected or missing datasets")

    pages = {k: {} for k in ("targets", "rows", "paired", "failures", "streams", "records")}
    counts = [0, 0, 0, 0]
    limits = []

    def read_records(jobs):
        for job in jobs:
            item = storage.read(storage.record_path(root, job))
            rec = execution.validate(job, item, protocol.solver, manifest, root.name)
            pages["records"][job.key.name] = plan.digest(item)
            counts[0] += 1
            counts[1] += len(rec["masks"])
            counts[2] += len(rec["references"])
            counts[3] += len(rec["fits"])
            yield job, rec

    for (n, design), jobs in sorted(grouped.items()):
        summarize(pages, manifest, jobs[0].rows, n, design, read_records(jobs), limits)
    if counts != manifest["config"]["counts"]:
        raise ValueError("G3 count mismatch")
    return pages, dict(
        schema="comparison-production-report/1",
        manifest_sha256=root.name,
        authorization_sha256=plan.digest(receipt["authorization"]),
        counts=counts,
        claim_limits=limits,
        status="restricted" if limits else "complete",
        timing=storage.read(root / "timing.json"),
        pages={k: plan.digest(v) for k, v in pages.items()},
    )
