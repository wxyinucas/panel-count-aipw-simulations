"""Run only the deterministic G0 gate for the comparison studies."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
import traceback

import numpy as np
import scipy

from . import targets
from .checks import Checks, fingerprint, verify_comparisons, verify_fit, verify_registry
from .equations import FitError
from .registry import ROOT, FitKey, load_protocol


def evaluate(protocol, *, replay=None):
    """Run the gates or reconstruct them at saved solutions without optimizing."""
    gate = protocol.document["G0"]
    check = Checks(gate["identity_tol"])
    report = dict(status="failed", support={}, fits={}, failures=check.failures)
    try:
        rows, populations = verify_registry(protocol, check, report)
        if check.failures:
            raise ValueError("invalid registry or population support")
        variances = {}
        keys = sorted({row.fit for row in rows})
        if replay is not None and set(replay) != {key.name for key in keys}:
            raise ValueError("unexpected or missing fit keys")
        for key in keys:
            check.scope = key.name
            pop = populations[key.design, key.mask]
            eq = pop.equations(key.method, key.spec)
            out = report["fits"][key.name] = {}
            references = [r for r in rows if r.fit == key]
            for row in references:
                if row.request == key:
                    continue
                k = row.request
                alias = populations[k.design, k.mask].equations(k.method, k.spec)
                check.require("alias " + k.name, fingerprint(alias) == fingerprint(eq))
            saved = None if replay is None else replay[key.name]
            if replay is not None and not isinstance(saved, dict):
                raise ValueError("invalid fit evidence")
            variances[key] = verify_fit(
                protocol,
                key,
                pop,
                eq,
                check,
                out,
                formal=any(row.scope == "formal" for row in references),
                evidence=saved,
            )
        report["comparisons"] = verify_comparisons(variances, check, gate)
        check.scope = "analytic_only"
        report["analytic_only"] = targets.analytic_only(FitKey("D33", "U", "IA", "M"), check)
        if not check.failures:
            report["status"] = "passed"
    except FitError as exc:
        check.require(exc.code, False, **exc.info)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
        check.require(type(exc).__name__, False, reason=str(exc))
    report["checks"] = check.count
    return report


def metadata(protocol):
    package = Path(__file__).resolve().parent
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(package.glob("*.py"))}
    core = {k: hashes[k] for k in ("registry.py", "equations.py", "estimation.py")}
    return dict(
        schema="panel-count-comparison/g0-1.1.2",
        simulation_authorized=False,
        protocol=protocol.document,
        protocol_sha256=protocol.digest,
        sources=hashes,
        statistical_core_sha256=sha256(json.dumps(core, sort_keys=True).encode()).hexdigest(),
        lock_sha256=sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        command=[sys.executable, "-m", __spec__.name, *sys.argv[1:]],
        scope="Exact conditional moments; local root diagnostics only. No random data or finite-sample evidence.",
    )


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def _digest(result):
    return sha256(
        json.dumps(result, sort_keys=True, allow_nan=False, default=_plain).encode()
    ).hexdigest()


def save(folder, meta, report):
    """Separate the numerical result fingerprint from host and command metadata."""
    payload = dict(**meta, **report, result_sha256=_digest(report))
    data = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=_plain) + "\n"
    ).encode()
    path = folder / "preflight_report.json"
    with path.open("xb") as f:
        f.write(data)
    with path.with_suffix(".sha256").open("x") as f:
        f.write(sha256(data).hexdigest() + "  " + path.name + "\n")
    return path


def _same_result(stored, computed):
    """Strict structure and types; allow last-bit differences on replay."""
    if type(stored) is not type(computed):
        return False
    if isinstance(computed, dict):
        return stored.keys() == computed.keys() and all(
            _same_result(stored[k], v) for k, v in computed.items()
        )
    if isinstance(computed, list):
        return len(stored) == len(computed) and all(
            _same_result(a, b) for a, b in zip(stored, computed)
        )
    if isinstance(computed, float):
        return math.isclose(stored, computed, rel_tol=1e-12, abs_tol=1e-12)
    return stored == computed


def verify(path, meta):
    """Read-only check for stale inputs, incomplete reports and changed bytes."""
    data = path.read_bytes()
    if (
        path.with_suffix(".sha256").read_text().strip()
        != sha256(data).hexdigest() + "  " + path.name
    ):
        raise ValueError("report SHA-256 mismatch")
    payload = json.loads(data)
    for key in meta.keys() - {"command", "platform"}:
        if payload.get(key) != meta[key]:
            raise ValueError(f"stale or mismatched {key}")
    result = {k: v for k, v in payload.items() if k not in meta and k != "result_sha256"}
    if payload["result_sha256"] != _digest(result):
        raise ValueError("numerical result fingerprint mismatch")
    if (
        result.get("status") != "passed"
        or result.get("failures") != []
        or not isinstance(result.get("fits"), dict)
    ):
        raise ValueError("not a passing G0 report")
    try:
        replay = evaluate(load_protocol(), replay=result["fits"])
        reference = json.loads(json.dumps(replay, allow_nan=False, default=_plain))
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed G0 evidence") from exc
    if replay["status"] != "passed" or not _same_result(result, reference):
        raise ValueError("G0 evidence does not match independent gate replay")
    return payload["result_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--output-root", type=Path, default=ROOT / "results/preflight/comparison_v1_1"
    )
    modes.add_argument(
        "--verify", type=Path, help="check hashes and replay gates at saved solutions; no optimizer"
    )
    args = parser.parse_args()
    protocol = load_protocol()
    meta = metadata(protocol)
    if args.verify is not None:
        print("verified result sha256:", verify(args.verify, meta))
        return 0
    time = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.output_root / time
    folder.mkdir(parents=True, exist_ok=False)
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            report = evaluate(protocol)
        if metadata(load_protocol()) != meta:
            report["failures"].append(dict(scope="provenance", check="inputs changed during G0"))
            report["status"] = "failed"
        path = save(folder, meta, report)
    except Exception:
        with (folder / "error.log").open("x") as f:
            traceback.print_exc(file=f)
        print("incomplete G0:", folder, file=sys.stderr)
        raise
    print(path)
    print("report sha256:", sha256(path.read_bytes()).hexdigest())
    if report["status"] == "passed":
        print("verified result sha256:", verify(path, meta))
    print(
        f"G0 {report['status']}: {len(report['fits'])} fits; "
        f"{report['checks']} checks; {len(report['failures'])} failures"
    )
    for failure in report["failures"][:12]:
        print(
            failure["scope"], failure["check"], failure.get("max_error", failure.get("reason", ""))
        )
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
