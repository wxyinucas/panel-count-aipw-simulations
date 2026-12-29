"""Reproduce the published design, not the authors' historical run receipts."""

from hashlib import sha256
import json
from pathlib import Path

from ....comparison import preflight
from ....comparison.registry import DESIGN, ROOT, load_protocol
from .. import plan
from . import execution

BUDGET = DESIGN.with_name("reproduction.json")
BUDGET_SHA256 = "6a12fd0b41e7b1e11a4b82839873396b3ef688f3686e6b2da40740873f62cf86"


def inputs():
    design = load_protocol()
    raw = BUDGET.read_bytes()
    if sha256(raw).hexdigest() != BUDGET_SHA256:
        raise ValueError("unregistered reproduction budget")
    cfg = json.loads(raw)
    meta = preflight.metadata(design)
    info = {k: meta[k] for k in ("sources", "statistical_core_sha256", "lock_sha256",
                                "python", "numpy", "scipy", "platform")}
    info.update(
        budget_sha256=BUDGET_SHA256, design_sha256=design.digest,
        execution_sources={
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
        },
    )
    return design, cfg, info


def prepare(workers):
    if not 1 <= workers <= 8:
        raise ValueError("use 1 to 8 workers")
    design, cfg, info = inputs()
    rng = cfg["rng"]
    r, h = cfg["prefix"], cfg["study3_total_n800"]
    if (design.document["planned_prefix_tail_end"]["G3"] != [r, h]
            or cfg["master_seed"] != rng["master_seeds"]["G3"]
            or cfg["bootstrap_seed"] != rng["master_seeds"]["G3_bootstrap"]
            or cfg["bootstrap_seed"] != cfg["bootstrap"]["stages"]["G3"]):
        raise ValueError("inconsistent budget or seeds")
    batches = dict(zip(("n200_prefix", "n800_prefix", "n800_suffix"),
                       execution.batches(design, "G3", r, h), strict=True))
    actual = {name: plan.inventory(batch) for name, batch in batches.items()}
    if (actual != cfg["counts_by_segment"] or design.counts(r, h) != cfg["counts"]
            or [sum(column) for column in zip(*actual.values())] != cfg["counts"]):
        raise ValueError("unexpected study inventory")
    inventory = {
        name: plan.digest([plan.digest([j.key.name, j.references()]) for j in batch])
        for name, batch in batches.items()
    }
    manifest = dict(
        schema=cfg["schema"], data_stage="G3", config=cfg, inventory_sha256=inventory,
        implementation=info, workers=workers, rng=rng,
        statistical_core_sha256=info["statistical_core_sha256"],
        failure_policy=cfg["failure_policy"], bootstrap=cfg["bootstrap"],
    )
    return design, batches, manifest


def request(manifest):
    return {"mode": "independent-reproduction", "manifest_sha256": plan.digest(manifest)}


def require_approval(manifest, receipt):
    # The CLI run flag requests a new local reproduction. This is not an
    # assertion that a historical production authorization has been supplied.
    if manifest["schema"] != "comparison-reproduction/1" or receipt != request(manifest):
        raise ValueError("invalid reproduction receipt")
