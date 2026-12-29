"""Public comparison studies. Planning is the default; --run requires a new directory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import shutil
from time import perf_counter

from ....comparison import preflight
from .. import plan, storage, worker
from . import execution, protocol, summary


def _check_worker(manifest):
    if protocol.inputs()[2] != manifest["implementation"]:
        raise RuntimeError("worker environment or source mismatch")


def verify(root, design, batches, manifest):
    pages, report = summary.reconstruct(root, design, batches, manifest)
    for key, page in pages.items():
        if storage.read(root / (key + ".json")) != page:
            raise ValueError("G3 reconstruction mismatch: " + key)
    if storage.read(root / "production_report.json") != report:
        raise ValueError("G3 report mismatch")
    return report


def run(destination, design, batches, manifest):
    destination.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(destination).free < manifest["config"]["minimum_free_bytes"]:
        raise RuntimeError("reserve at least 2 GiB before running the comparison")
    print("Checking exact finite-support moments", flush=True)
    checks = preflight.evaluate(design)
    check_digest = storage.publish(destination / "preflight.json", checks)
    if checks["status"] != "passed":
        raise ValueError("population checks failed; no sampling")
    root = storage.begin(destination, manifest, protocol.request(manifest))
    print("Reproduction:", root, flush=True)
    started = perf_counter()
    try:
        timing = {}
        with ProcessPoolExecutor(
            manifest["workers"],
            mp_context=get_context("spawn"),
            initializer=_check_worker,
            initargs=(manifest,),
        ) as pool:
            for name, batch in batches.items():
                print(name, flush=True)
                timing[name] = execution.dispatch(pool, batch, design, manifest, root)
        storage.publish(root / "timing.json", timing)
        if protocol.prepare(manifest['workers'])[2] != manifest:
            raise ValueError("protocol changed during G3")
        pages, report = summary.reconstruct(root, design, batches, manifest)
        for key, page in pages.items():
            storage.publish(root / (key + ".json"), page)
        storage.publish(root / "production_report.json", report)
        verified = verify(root, design, batches, manifest)
        print(f"Verified in {perf_counter() - started:.2f}s including execution", flush=True)
        storage.publish(destination / "index.json", dict(
            manifest_sha256=root.name,
            report_sha256=plan.digest(verified),
            preflight_sha256=check_digest,
        ))
        return verified
    except BaseException as exc:
        stored = [
            job.key.name
            for batch in batches.values()
            for job in batch
            if storage.record_path(root, job).is_file()
        ]
        storage.publish(root / "stopped.json", dict(recorded=stored, error=worker.failure(exc)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", type=Path, metavar="NEW_FOLDER")
    args = parser.parse_args()
    inputs = protocol.prepare(args.workers)
    manifest = inputs[2]
    if args.run is None:
        print(json.dumps(dict(
            mode="plan_only", counts=manifest["config"]["counts"],
            segments=manifest["config"]["counts_by_segment"],
            inventory=manifest["inventory_sha256"], workers=manifest["workers"],
            manifest_sha256=plan.digest(manifest),
        ), indent=2))
        return
    report = run(args.run, *inputs)
    if report["status"] != "complete" or report["claim_limits"]:
        raise RuntimeError("restricted comparisons; inspect the report before rendering")


if __name__ == "__main__":
    main()
