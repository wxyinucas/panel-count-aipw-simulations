"""Adjudicate AIPW-v2 publication scope after unifying adjustment history."""

from __future__ import annotations

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "aipw-v2-publication-scope-adjudication-2"
PRIOR_SCHEMA_VERSION = "aipw-v2-publication-scope-correction-1"
CF_Q_SCOPE = "formal"


def build_publication_summary_v2(
    *,
    source_summary: Path,
    result_ledger: Path,
    prior_scope_report: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Retain frozen numbers and adjudicate CF-Q under anchor-level history."""
    ledger_bytes = result_ledger.read_bytes()
    ledger = json.loads(ledger_bytes)
    if ledger.get("schema_version") != "aipw-v2-production-result-ledger-1":
        raise ValueError("AIPW v2 result-ledger schema mismatch")
    if ledger.get("status") != "completed_passed":
        raise ValueError("AIPW v2 production did not pass")
    expected_source_hash = ledger["artifacts"]["summary"]["sha256"]
    if _sha256(source_summary) != expected_source_hash:
        raise ValueError("source AIPW v2 summary hash mismatch")

    prior_bytes = prior_scope_report.read_bytes()
    prior = json.loads(prior_bytes)
    if prior.get("schema_version") != PRIOR_SCHEMA_VERSION:
        raise ValueError("prior AIPW v2 scope-report schema mismatch")
    if prior.get("source_summary_sha256") != expected_source_hash:
        raise ValueError("prior scope report refers to a different source summary")

    with source_summary.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError("source AIPW v2 summary is empty")

    adjudicated: list[dict[str, str]] = []
    adjudicated_rows = 0
    for source_row in source_rows:
        row = dict(source_row)
        if row["cell"] == "CF-Q":
            if row["inferential_scope"] != CF_Q_SCOPE:
                raise ValueError("unexpected source scope for CF-Q")
            row["publication_scope_reason"] = (
                "formal outcome branch under the prespecified anchor-level "
                "adjustment history; the common frailty posterior multiplier "
                "cancels from the normalized pair contrast"
            )
            adjudicated_rows += 1
        else:
            row["publication_scope_reason"] = "unchanged"
        adjudicated.append(row)
    if adjudicated_rows != 2:
        raise ValueError("expected exactly two CF-Q parameter rows")

    output_directory.mkdir(parents=True, exist_ok=False)
    output_summary = output_directory / "summary_scope_adjudicated.csv"
    with output_summary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(adjudicated[0]))
        writer.writeheader()
        writer.writerows(adjudicated)

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "source_summary": str(source_summary),
        "source_summary_sha256": expected_source_hash,
        "source_result_ledger": str(result_ledger),
        "source_result_ledger_sha256": hashlib.sha256(ledger_bytes).hexdigest(),
        "prior_scope_report": str(prior_scope_report),
        "prior_scope_report_sha256": hashlib.sha256(prior_bytes).hexdigest(),
        "prior_derived_summary_sha256": prior["derived_summary_sha256"],
        "source_protocol_sha256": ledger["protocol_sha256"],
        "statistical_core_implementation_sha256": ledger[
            "statistical_core_implementation_hash"
        ],
        "authorization_snapshot_sha256": ledger["artifacts"][
            "authorization_snapshot"
        ]["sha256"],
        "transformation_implementation_sha256": _sha256(Path(__file__)),
        "derived_summary": output_summary.name,
        "derived_summary_sha256": _sha256(output_summary),
        "row_count": len(adjudicated),
        "scope_adjudicated_rows": adjudicated_rows,
        "numerical_fields_changed": False,
        "source_artifacts_modified": False,
        "adjudication": (
            "The paper now distinguishes the complete observed history from the "
            "prespecified adjustment history sufficient for sequential MAR. Under "
            "the anchor-level history used by the CF-Q attendance law, the shared "
            "frailty posterior multiplier cancels from the pair contrast, so CF-Q "
            "retains its frozen formal outcome-branch scope."
        ),
    }
    (output_directory / "scope_adjudication_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--result-ledger", type=Path, required=True)
    parser.add_argument("--prior-scope-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = build_publication_summary_v2(
        source_summary=arguments.source_summary,
        result_ledger=arguments.result_ledger,
        prior_scope_report=arguments.prior_scope_report,
        output_directory=arguments.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
