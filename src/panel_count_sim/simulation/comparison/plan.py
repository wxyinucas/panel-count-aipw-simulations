"""A FitKey is local to one draw; never use it as a global cache key."""

from dataclasses import dataclass
from hashlib import sha256
import json

from ...comparison import targets
from ...comparison.registry import FitKey, Row


def digest(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True, order=True)
class DrawKey:
    stage: str
    design: str
    n: int
    rep: int

    def __post_init__(self):
        if (
            self.stage not in ("G1", "G2", "G3")
            or self.design not in targets.PARAMETERS
            or type(self.n) is not int
            or self.n not in (200, 800)
            or type(self.rep) is not int
            or self.rep < 0
        ):
            raise ValueError("invalid execution key")

    @property
    def name(self):
        return f"{self.stage}/n{self.n}/r{self.rep:06d}/{self.design}"

    def fit_id(self, fit: FitKey):
        if fit.design != self.design:
            raise ValueError("cross-design reuse")
        return f"{self.name}/{fit.mask}/{fit.method}/{fit.spec}"


@dataclass(frozen=True)
class Job:
    key: DrawKey
    rows: tuple[Row, ...]

    @property
    def masks(self):
        return tuple(sorted({r.request.mask for r in self.rows}))

    @property
    def fits(self):
        return tuple(sorted({r.fit for r in self.rows}))

    def references(self):
        return {
            f"{self.key.fit_id(r.request)}/{r.study}/{r.cell}": dict(
                fit=self.key.fit_id(r.fit), scope=r.scope, primary=r.primary
            )
            for r in self.rows
        }


def jobs(protocol, stage, r, h):
    """Expand lazily in (n, replication, design) order, independently of workers."""
    for n in (200, 800):
        for rep in range(h if n == 800 else r):
            rows = protocol.dispatch(n, rep, r, h)
            for design in sorted({row.request.design for row in rows}):
                yield Job(
                    DrawKey(stage, design, n, rep),
                    tuple(row for row in rows if row.request.design == design),
                )


def inventory(tasks):
    draws, masks, fits, rows = set(), set(), set(), set()
    allowed = set(targets.expected_references())
    for job in tasks:
        if job.key.name in draws or len(job.references()) != len(job.rows):
            raise ValueError("duplicate job or row")
        draws.add(job.key.name)
        masks.update((job.key, m) for m in job.masks)
        for row in job.rows:
            spec = (row.study, row.cell, row.request.name, row.fit.name, row.scope, row.primary)
            if not any(item[:-1] == spec and job.key.n in item[-1] for item in allowed):
                raise ValueError("unregistered alias")
            fits.add(job.key.fit_id(row.fit))
        rows.update(job.references())
    return [len(draws), len(masks), len(rows), len(fits)]
