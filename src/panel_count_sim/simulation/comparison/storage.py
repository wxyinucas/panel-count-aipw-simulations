"""An exclusive run directory and write-once, checksummed JSON records."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .plan import digest


def _portable(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {k: _portable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(v) for v in value]
    return value


def publish(path: Path, record):
    """Publish a fully flushed file without a check-then-replace race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _portable(record)
    envelope = {"sha256": digest(payload), "payload": payload}
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", mode="w") as temp:
        json.dump(envelope, temp, allow_nan=False, sort_keys=True, separators=(",", ":"))
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, path)
    return envelope["sha256"]


def read(path: Path):
    record = json.loads(path.read_bytes())
    if digest(record["payload"]) != record["sha256"]:
        raise ValueError(f"checksum mismatch: {path}")
    return record["payload"]


def begin(root, manifest, approval):
    """Reserve exactly one attempt. A crash leaves a visible, non-reusable slot."""
    path = root / digest(manifest)
    path.mkdir(parents=True, exist_ok=False)
    publish(path / "manifest.json", dict(manifest=manifest, authorization=approval))
    return path


def record_path(root, job):
    return root / "records" / (job.key.name + ".json")


def _finite(value, shape):
    a = np.asarray(value)
    return a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all()


def validate_record(job, record):
    if (
        record["draw"] != job.key.name
        or record["references"] != job.references()
        or set(record["fits"]) != {job.key.fit_id(k) for k in job.fits}
        or set(record["masks"]) != set(job.masks)
    ):
        raise ValueError("coverage or reference mismatch")
    fingerprints = [record["generation_sha256"]]
    for mask in record["masks"].values():
        fingerprints.extend((mask["mask_sha256"], mask["observed_sha256"]))
        if len(mask["size_histogram"]) != 4 or sum(mask["size_histogram"]) != job.key.n:
            raise ValueError("attendance totals differ")
    for item in record["fits"].values():
        fingerprints.extend((item["input_sha256"], item["algorithm_sha256"]))
    if not all(
        isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)
        for x in fingerprints
    ):
        raise ValueError("invalid fingerprint")
    for item in record["fits"].values():
        status = item["status"]
        if status not in ("ok", "estimate_failed", "inference_failed"):
            raise ValueError("invalid fit status")
        if status != "ok" and not item["error"]["code"]:
            raise ValueError("missing failure reason")
        if status == "estimate_failed":
            continue
        if (
            not _finite(item["estimates"], (2,))
            or not _finite(item["probability_range"], (2,))
            or not 0 < item["probability_range"][0] <= item["probability_range"][1] < 1
            or not item["attempts"]
            or not item["sigma_min"] > 0
        ):
            raise ValueError("incomplete fit")
        if status == "ok":
            cov, se = np.asarray(item["covariance"]), np.asarray(item["se"])
            if (
                not _finite(cov, (2, 2))
                or not _finite(se, (2,))
                or not np.all(se > 0)
                or np.linalg.eigvalsh(cov)[0] < -1e-10
                or not np.allclose(cov, cov.T, rtol=0, atol=1e-10)
                or not np.allclose(se**2, cov.diagonal(), rtol=1e-12, atol=1e-14)
            ):
                raise ValueError("invalid SE or covariance")
