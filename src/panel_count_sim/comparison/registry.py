"""One versioned mapping from paper rows to observations and actual fits."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DESIGN = ROOT / "config/active/comparison_v1_1/design.json"
# Freeze all controls *before* the first G0 run. Changing them needs a new protocol.
DESIGN_SHA256 = "0705a966c77245b260c9dee7da0150213e36156ca74923b7890d80e9ac635f30"


@dataclass(frozen=True)
class Solver:
    theta_bounds: list[list[float]]
    theta_starts: list[list[float]]
    initial_logit: float
    initial_alpha: float
    logit_limit: float
    alpha_limit: float
    min_working_probability: float
    boundary_tol: float
    dedup_tol: float
    optimizer_tol: float
    sample_residual_tol: float
    rank_tol: float
    psd_tol: float
    max_evaluations: int
    selection: str


@dataclass(frozen=True, order=True)
class FitKey:
    design: str
    mask: str
    method: str
    spec: str

    @property
    def name(self):
        return "/".join((self.design, self.mask, self.method, self.spec))

    @property
    def needs_marker(self):
        return self.mask == "C" and self.spec == "K" and self.method in ("I", "IA")


@dataclass(frozen=True)
class Row:
    study: str
    cell: str
    request: FitKey

    @property
    def scope(self):
        """Scope belongs to the planned contrast, not to solver convergence."""
        if self.study != "1B":
            return "formal"
        if self.request.method == "IA":
            return "diagnostic"
        if self.request.spec == "M" and self.request.method != "J":
            return "diagnostic"
        return "formal"

    @property
    def primary(self):
        k = self.request
        if self.study == "1B":
            return k.spec == "M" and k.mask in ("B", "U")
        return self.study == "2" or k.spec == "L0"

    @property
    def fit(self) -> FitKey:
        """Canonical key, valid only with identical observed fit inputs."""
        k = self.request
        if k.method in ("P", "J"):
            return FitKey(k.design, "B", k.method, "L0" if k.spec == "K" else k.spec)
        return k


@dataclass(frozen=True)
class Protocol:
    document: dict
    digest: str
    solver: Solver

    def rows(self, n: int, *, suffix: bool = False) -> tuple[Row, ...]:
        """Template for one (stage, n, replication ID); no RNG or fitting."""
        if n not in (200, 800) or (suffix and n != 800):
            raise ValueError("invalid center count or suffix")
        b, e, h = (self.document["studies"][s] for s in ("1B", "2", "3"))
        rows = [
            Row("3", cell, FitKey(d, "B", method, spec))
            for cell, d in h["cells"].items()
            for spec in h["specs"]
            for method in h["methods"]
        ]
        if not suffix:
            rows.extend(
                Row("2", cell, FitKey(d, "B", method, spec))
                for cell, (d, spec) in e["cells"].items()
                for method in e["methods"]
            )
            rows.extend(
                Row("1B", mask + "-" + spec, FitKey(b["design"], mask, method, spec))
                for mask in b["masks"]
                for spec in b["specs_by_n"][str(n)]
                for method in b["methods"]
            )
        if len(rows) != len(set(rows)):
            raise ValueError("duplicate logical rows")
        return tuple(rows)

    def dispatch(self, n: int, rep: int, r: int, h: int) -> tuple[Row, ...]:
        if not 0 < r <= h or rep < 0:
            raise ValueError("invalid replication range")
        if rep >= (h if n == 800 else r):
            return ()
        return self.rows(n, suffix=rep >= r)

    def counts(self, r: int, h: int) -> list[int]:
        totals = [0] * 4
        for n, rep, times in ((200, 0, r), (800, 0, r), (800, r, h - r)):
            rows = self.dispatch(n, rep, r, h)
            counts = (
                len({row.request.design for row in rows}),
                len({(row.request.design, row.request.mask) for row in rows}),
                len(rows),
                len({row.fit for row in rows}),
            )
            totals = [s + times * c for s, c in zip(totals, counts)]
        return totals


def load_protocol(path: Path = DESIGN) -> Protocol:
    raw = path.read_bytes()
    doc = json.loads(raw)
    if (
        doc["schema"] != "panel-count-comparison/1.1"
        or doc["stage"] != "G0_only"
        or doc["simulation_authorized"] is not False
    ):
        raise ValueError("only comparison v1.1 deterministic G0 is supported")
    solver = Solver(**doc["solver"])
    if (
        solver.selection != "single_distinct_interior_root"
        or not solver.theta_bounds[0][0] < 0 < solver.theta_bounds[1][0]
        or len({tuple(x) for x in solver.theta_starts}) < 2
    ):
        raise ValueError("invalid root search")
    if len({tuple(x) for x in doc["G0"]["profile_probes"]}) < 3:
        raise ValueError("three distinct profile probes required")
    if sha256(raw).hexdigest() != DESIGN_SHA256:
        raise ValueError("unregistered comparison design hash")
    return Protocol(doc, sha256(raw).hexdigest(), solver)
