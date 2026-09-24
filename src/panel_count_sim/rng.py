"""Stable random-stream construction for Monte Carlo replications."""

from __future__ import annotations

from hashlib import blake2b

import numpy as np
from numpy.random import Generator, SeedSequence


def replication_rng(
    master_seed: int,
    scenario_id: str,
    replication_id: int,
) -> Generator:
    """Create a reproducible stream independent of execution order.

    Python's built-in ``hash`` is intentionally avoided because it is randomized
    between interpreter processes.
    """

    if master_seed < 0:
        raise ValueError("master_seed cannot be negative")
    if replication_id < 0:
        raise ValueError("replication_id cannot be negative")
    if not scenario_id:
        raise ValueError("scenario_id must be non-empty")

    digest = blake2b(scenario_id.encode("utf-8"), digest_size=8).digest()
    scenario_key = int.from_bytes(digest, byteorder="little", signed=False)
    entropy = [
        master_seed,
        scenario_key & 0xFFFFFFFF,
        scenario_key >> 32,
        replication_id,
    ]
    return np.random.default_rng(SeedSequence(entropy))
