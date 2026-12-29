"""Shared scheduling, observed-data fitting and write-once dispatch for the H tail."""

from concurrent.futures import FIRST_COMPLETED, wait
import os
import resource
import sys
from time import perf_counter, process_time

import numpy as np

from .. import plan, sampling, storage, worker
from ..calibration.records import validate_success
from ..calibration.summary import failure_kind

H = {"D30": "H0", "D33": "H1", "D36": "H2"}


def batches(protocol, stage, r, h):
    """Shared boundary for (199,200) replay and the registered production plan."""
    prefix_200, prefix_800, suffix = [], [], []
    for job in plan.jobs(protocol, stage, r, h):
        k = job.key
        if k.rep < r:
            (prefix_200 if k.n == 200 else prefix_800).append(job)
        else:
            if k.n != 800 or k.design not in H or job.masks != ("B",):
                raise ValueError("invalid suffix route")
            expected = {(m, s) for m in ("I", "P", "J") for s in ("L0", "L2")}
            if (
                len(job.rows) != 6
                or {(f.method, f.spec) for f in job.fits} != expected
                or any(
                    row.study != "3" or row.cell != H[k.design] or row.request != row.fit
                    for row in job.rows
                )
            ):
                raise ValueError("invalid H-only method or reference")
            suffix.append(job)
    if [(j.key.rep, j.key.design) for j in suffix] != [(rep, d) for rep in range(r, h) for d in H]:
        raise ValueError("missing, duplicate or out-of-budget suffix")
    return prefix_200, prefix_800, suffix


def perform(job, protocol, rng, core, run_id, saved):
    """Retain original G2 identifiers on replay. A missing input cannot trigger a redraw."""
    wall, cpu = perf_counter(), process_time()
    if job.key.stage == "G2":
        if saved is None or saved.key != job.key:
            raise ValueError("suffix replay requires the original observation")
        data = saved
    elif job.key.stage == "G3" and saved is None:
        data = sampling.draw(protocol, rng, job)
    else:
        raise ValueError("wrong data source")
    record = worker.analyze(job, data, protocol.solver, core)
    return dict(
        manifest_sha256=run_id,
        streams={k: list(v) for k, v in sampling.stream_ids(rng, job.key).items()},
        record=record,
        pid=os.getpid(),
        wall_seconds=perf_counter() - wall,
        cpu_seconds=process_time() - cpu,
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def validate(job, item, solver, manifest, run_id):
    streams = sampling.stream_ids(manifest["rng"], job.key)
    if (
        item["manifest_sha256"] != run_id
        or job.key.stage != manifest["data_stage"]
        or item["streams"] != {k: list(v) for k, v in streams.items()}
        or any(
            not np.isfinite(item[k]) or item[k] <= 0
            for k in ("wall_seconds", "cpu_seconds", "peak_bytes")
        )
    ):
        raise ValueError("foreign record, stream or timing")
    rec = item["record"]
    storage.validate_record(job, rec)
    for key in job.fits:
        fit = rec["fits"][job.key.fit_id(key)]
        if fit["algorithm_sha256"] != worker._algorithm(key, manifest["statistical_core_sha256"]):
            raise ValueError("unregistered fit algorithm")
        if fit["status"] != "estimate_failed":
            validate_success(fit, solver)
        if fit["status"] != "ok":
            code = fit["error"]["code"]
            if failure_kind(fit["status"], code, manifest["failure_policy"]) == "technical":
                raise RuntimeError(f"unknown or technical failure: {code}")
    return rec


def dispatch(pool, batch, protocol, manifest, root, *, saved=None):
    """Single write path. Stop issuing work on an unexpected failure; retain in-flight IDs."""
    start = perf_counter()
    pending, peaks = {}, {}
    cpu = failed = 0.0
    disk = count = 0
    jobs = iter(batch)
    blocked = False
    while True:
        while not blocked and len(pending) < 2 * manifest["workers"]:
            job = next(jobs, None)
            if job is None:
                break
            try:
                future = pool.submit(
                    perform,
                    job,
                    protocol,
                    manifest["rng"],
                    manifest["statistical_core_sha256"],
                    root.name,
                    None if saved is None else saved[job.key],
                )
                pending[future] = job
            except Exception as exc:
                storage.publish(root / "errors" / (job.key.name + ".json"), worker.failure(exc))
                blocked = True
        if not pending:
            break
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            job = pending.pop(future)
            try:
                item = future.result()
                path = storage.record_path(root, job)
                storage.publish(path, item)
                rec = validate(job, item, protocol.solver, manifest, root.name)
                failed += sum(f["seconds"] for f in rec["fits"].values() if f["status"] != "ok")
                peaks[item["pid"]] = max(peaks.get(item["pid"], 0), item["peak_bytes"])
                cpu += item["cpu_seconds"]
                disk += path.stat().st_size
                count += 1
                if count % 500 == 0:
                    print(f"{count}/{len(batch)} datasets", flush=True)
            except Exception as exc:
                storage.publish(root / "errors" / (job.key.name + ".json"), worker.failure(exc))
                blocked = True
    if blocked or count != len(batch):
        raise RuntimeError("interrupted batch; no replacement IDs")
    seconds = perf_counter() - start
    ids = len({j.key.rep for j in batch})
    return dict(
        worker_count=len(peaks),
        effective_cores=cpu / seconds,
        wall_seconds=seconds,
        cpu_seconds=cpu,
        max_worker_peak_bytes=max(peaks.values()),
        seconds_per_id=seconds / ids,
        bytes_per_id=disk / ids,
        failed_fit_seconds=failed,
    )
