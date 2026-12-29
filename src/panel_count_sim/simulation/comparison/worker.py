"""Fit only observed views. No sampling or persistence in the worker."""

from time import perf_counter
import traceback

import numpy as np

from ...comparison.equations import Equations, FitError
from ...comparison.estimation import fit_equations
from .plan import digest
from .sampling import array_digest


def failure(exc):
    """Keep failed IDs and their numerical evidence, including nonfinite diagnostics."""
    if isinstance(exc, FitError):
        code, detail = exc.code, exc.info
    elif isinstance(exc, TimeoutError):
        code, detail = "timeout", {}
    elif isinstance(exc, FloatingPointError):
        code, detail = "nonfinite", {}
    elif isinstance(exc, np.linalg.LinAlgError):
        code, detail = "linear_algebra", {}
    else:
        code, detail = "technical_error", {}
    return dict(
        code=code,
        type=type(exc).__name__,
        message=str(exc),
        details=detail,
        traceback="".join(traceback.format_exception(exc)),
    )


def _input(eq):
    # Empirical rows are ordered centers, NOT blocks of eight population atoms.
    # Include actual design matrices, not just a specification string.
    return array_digest(eq.x, eq.s, eq.dx, eq.present, eq.indicator, eq.b, eq.d)


def _algorithm(key, core_sha256):
    spec = "L0" if key.method in ("P", "J") and key.spec == "K" else key.spec
    return digest([core_sha256, key.method, spec])


def validate_views(job, data):
    if (
        data.key != job.key
        or set(data.masked) != set(job.masks)
        or data.anchor.shape != (job.key.n, 3)
    ):
        raise ValueError("observed sample does not match draw key")
    base = data.masked["B"]
    base_seen = np.isfinite(base)
    size = base_seen.sum(axis=1)
    hashes = {}
    for mask, d in data.masked.items():
        seen = np.isfinite(d)
        if (
            d.shape != base.shape
            or np.isinf(d).any()
            or not np.array_equal(size, seen.sum(axis=1))
            or not np.array_equal(base_seen[size != 1], seen[size != 1])
            or not np.array_equal(base[seen & base_seen], d[seen & base_seen])
        ):
            raise ValueError("coupled masks disagree on sizes, identities or shared counts")
        hashes[mask] = dict(
            mask_sha256=array_digest(seen),
            observed_sha256=array_digest(data.anchor, seen, d),
            size_histogram=np.bincount(size, minlength=4).tolist(),
        )
    return hashes


def _equations(data, request):
    anchor, d, marker = data.inputs(request)
    return Equations(anchor, d, request, marker=marker)


def _diagnostics(result, eq):
    nu = result.nu
    p = eq.probability(nu[2 : eq.logit_end])
    sv = np.linalg.svdvals(result.projection.stack)
    return dict(
        solution=nu.tolist(),
        estimates=nu[:2].tolist(),
        residual=float(np.linalg.norm(eq.mean(nu), ord=np.inf)),
        probability_range=[float(p.min()), float(p.max())],
        sigma_min=float(sv[-1]),
        condition=float(sv[0] / sv[-1]),
        profile_sigma_min=float(np.linalg.svdvals(result.projection.profile)[-1]),
        attempts=result.attempts,
    )


def _estimate(eq, solver):
    with np.errstate(invalid="raise", divide="raise", over="raise"):
        result = fit_equations(eq, solver)
        record = _diagnostics(result, eq)
        if result.inference_error:
            return dict(**record, status="inference_failed", error={"code": result.inference_error})
        return dict(
            **record,
            status="ok",
            covariance=result.covariance.tolist(),
            se=np.sqrt(np.diag(result.covariance)).tolist(),
        )


def analyze(job, data, solver, core_sha256):
    """No cache survives the (stage, n, replication, design) boundary."""
    observed = validate_views(job, data)
    refs = job.references()
    if len(refs) != len(job.rows):
        raise ValueError("duplicate logical reference")
    equations = {k: _equations(data, k) for k in {r.request for r in job.rows} | set(job.fits)}
    fingerprints = {k: (_input(eq), _algorithm(k, core_sha256)) for k, eq in equations.items()}
    for row in job.rows:
        if fingerprints[row.request] != fingerprints[row.fit]:
            raise ValueError(f"incompatible alias {row.request.name} -> {row.fit.name}")
    records = {}
    for key in job.fits:
        start = perf_counter()
        try:
            details = _estimate(equations[key], solver)
        except Exception as exc:
            details = dict(status="estimate_failed", error=failure(exc))
        inputs, algorithm = fingerprints[key]
        records[job.key.fit_id(key)] = dict(
            **details,
            input_sha256=inputs,
            algorithm_sha256=algorithm,
            seconds=perf_counter() - start,
        )
    return dict(
        draw=job.key.name,
        generation_sha256=data.generation_sha256,
        masks=observed,
        fits=records,
        references=refs,
    )


def comparable(record):
    """Timing and traceback locations are not part of numerical agreement."""

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("seconds", "traceback")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return str(x)
        return x

    return digest(strip(record))
