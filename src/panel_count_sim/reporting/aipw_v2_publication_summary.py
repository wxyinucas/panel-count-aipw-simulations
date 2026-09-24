"""Create the audited paper-facing AIPW v2 summary without changing raw results."""

from __future__ import annotations

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "aipw-v2-publication-scope-correction-1"
CF_Q_SCOPE = "descriptive_full_history_transport_not_verified"


def build_publication_summary(
    *,
    source_summary: Path,
    result_ledger: Path,
    output_directory: Path,
) -> dict[str, Any]:
    """Downgrade CF-Q metadata while preserving every frozen numerical value."""
    ledger_bytes = result_ledger.read_bytes()
    ledger = json.loads(ledger_bytes)
    if ledger.get("schema_version") != "aipw-v2-production-result-ledger-1":
        raise ValueError("AIPW v2 result-ledger schema mismatch")
    if ledger.get("status") != "completed_passed":
        raise ValueError("AIPW v2 production did not pass")
    expected_source_hash = ledger["artifacts"]["summary"]["sha256"]
    if _sha256(source_summary) != expected_source_hash:
        raise ValueError("source AIPW v2 summary hash mismatch")

    with source_summary.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    if not source_rows:
        raise ValueError("source AIPW v2 summary is empty")

    corrected: list[dict[str, str]] = []
    corrected_rows = 0
    for source_row in source_rows:
        row = dict(source_row)
        if row["cell"] == "CF-Q":
            if row["inferential_scope"] != "formal":
                raise ValueError("unexpected source scope for CF-Q")
            row["inferential_scope"] = CF_Q_SCOPE
            row["publication_scope_reason"] = (
                "shared frailty cancels given anchor history, but the fitted contrast "
                "regression does not represent the full observed-count history"
            )
            corrected_rows += 1
        else:
            row["publication_scope_reason"] = "unchanged"
        corrected.append(row)
    if corrected_rows != 2:
        raise ValueError("expected exactly two CF-Q parameter rows")

    output_directory.mkdir(parents=True, exist_ok=False)
    output_summary = output_directory / "summary_scope_corrected.csv"
    with output_summary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(corrected[0]))
        writer.writeheader()
        writer.writerows(corrected)

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "source_summary": str(source_summary),
        "source_summary_sha256": expected_source_hash,
        "source_result_ledger": str(result_ledger),
        "source_result_ledger_sha256": hashlib.sha256(ledger_bytes).hexdigest(),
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
        "row_count": len(corrected),
        "scope_corrected_rows": corrected_rows,
        "numerical_fields_changed": False,
        "source_artifacts_modified": False,
        "correction": (
            "CF-BC remains a formal propensity-branch sensitivity. CF-Q is "
            "descriptive because the fitted pair regression does not establish the "
            "full-history conditional transportability required by the paper."
        ),
    }
    (output_directory / "scope_correction_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--result-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    report = build_publication_summary(
        source_summary=arguments.source_summary,
        result_ledger=arguments.result_ledger,
        output_directory=arguments.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
