"""Stable content hashes for the active simulation implementation."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Iterable


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SOURCE_PATHS = (
    "config.py",
    "dgm.py",
    "rng.py",
    "estimators/benchmark.py",
)
AIPW_SOURCE_PATHS = (
    "config.py",
    "dgm.py",
    "rng.py",
    "estimators/aipw.py",
)
AIPW_PREFLIGHT_SOURCE_PATHS = (
    *AIPW_SOURCE_PATHS,
    "simulation/aipw_dgm.py",
    "simulation/aipw_protocol.py",
    "validation/aipw_preflight.py",
)
AIPW_SMOKE_SOURCE_PATHS = (
    *AIPW_PREFLIGHT_SOURCE_PATHS,
    "simulation/aipw_smoke.py",
)
AIPW_COMPARISON_SOURCE_PATHS = (
    *AIPW_SOURCE_PATHS,
    "estimators/aipw_comparators.py",
    "simulation/aipw_dgm.py",
)
AIPW_PRODUCTION_SMOKE_SOURCE_PATHS = (
    *AIPW_COMPARISON_SOURCE_PATHS,
    "simulation/aipw_protocol.py",
    "simulation/aipw_production_smoke.py",
)
AIPW_PERFORMANCE_SOURCE_PATHS = (
    *AIPW_PRODUCTION_SMOKE_SOURCE_PATHS,
    "simulation/aipw_performance.py",
)
AIPW_CALIBRATION_SOURCE_PATHS = (
    *AIPW_PRODUCTION_SMOKE_SOURCE_PATHS,
    "simulation/aipw_calibration.py",
)
WANG_2024_SOURCE_PATHS = (
    "rng.py",
    "benchmarks/wang_2024/model.py",
    "benchmarks/wang_2024/dgm.py",
    "benchmarks/wang_2024/estimator.py",
)


def implementation_hash(relative_paths: Iterable[str]) -> str:
    """Hash an explicitly ordered collection of package sources."""

    digest = sha256()
    for relative_path in relative_paths:
        source = PACKAGE_ROOT / relative_path
        if not source.is_file():
            raise FileNotFoundError(f"implementation source is missing: {source}")
        digest.update(relative_path.encode("utf-8"))
        digest.update(source.read_bytes())
    return digest.hexdigest()


def benchmark_implementation_hash() -> str:
    """Return the hash of the retained benchmark statistical core."""

    return implementation_hash(BENCHMARK_SOURCE_PATHS)


def aipw_implementation_hash() -> str:
    """Return the hash of the active AIPW statistical core."""

    return implementation_hash(AIPW_SOURCE_PATHS)


def aipw_preflight_implementation_hash() -> str:
    """Return the hash of the estimator, DGM, and Jacobian preflight."""

    return implementation_hash(AIPW_PREFLIGHT_SOURCE_PATHS)


def aipw_smoke_implementation_hash() -> str:
    """Return the hash of the estimator, DGM, preflight, and smoke runner."""

    return implementation_hash(AIPW_SMOKE_SOURCE_PATHS)


def aipw_comparison_implementation_hash() -> str:
    """Return the hash of AIPW and its Model-II comparison estimators."""

    return implementation_hash(AIPW_COMPARISON_SOURCE_PATHS)


def aipw_production_smoke_implementation_hash() -> str:
    """Return the hash of the resolved protocol and production smoke path."""

    return implementation_hash(AIPW_PRODUCTION_SMOKE_SOURCE_PATHS)


def aipw_performance_implementation_hash() -> str:
    """Return the hash of the paired R=2 performance benchmark path."""

    return implementation_hash(AIPW_PERFORMANCE_SOURCE_PATHS)


def aipw_calibration_implementation_hash() -> str:
    """Return the hash of the guarded parallel R=200 calibration path."""

    return implementation_hash(AIPW_CALIBRATION_SOURCE_PATHS)


def wang_2024_implementation_hash() -> str:
    """Return the hash of the independent Wang benchmark statistical core."""

    return implementation_hash(WANG_2024_SOURCE_PATHS)
