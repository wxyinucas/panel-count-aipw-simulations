"""Mechanically split inferential scope from gate role in extension summaries."""

from __future__ import annotations

import csv
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..simulation.aipw_extension_protocol import load_aipw_extension_protocol


SCHEMA_VERSION = "aipw-extension-summary-scope-correction-1"


def build_scope_corrected_summary(
    *,
    source_summary: Path,
    source_report: Path,
    protocol_path: Path,
    run_authorization: Path,
    output_directory: Path,
    expected_summary_sha256: str,
    expected_report_sha256: str,
) -> dict[str, Any]:
    """Create a derived summary without rewriting the frozen calibration output."""

    if sha256(source_summary.read_bytes()).hexdigest() != expected_summary_sha256:
        raise ValueError("source extension summary hash mismatch")
    if sha256(source_report.read_bytes()).hexdigest() != expected_report_sha256:
        raise ValueError("source extension report hash mismatch")
    protocol = load_aipw_extension_protocol(protocol_path)
    authorization_bytes = run_authorization.read_bytes()
    authorization = json.loads(authorization_bytes)
    blocking = {
        (str(item["cell"]), str(item["method"]))
        for item in authorization["acceptance"]["blocking_rows"]
    }
    negative = authorization["acceptance"]["negative_control"]
    negative_key = (str(negative["cell"]), str(negative["method"]))

    with source_summary.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    corrected: list[dict[str, Any]] = []
    supplementary_rows = 0
    for source_row in source_rows:
        row = dict(source_row)
        old_role = row.pop("calibration_role")
        scenario = protocol.scenario(row["cell"])
        inferential_scope, gate_role = _scope_and_gate_role(
            paper_location=scenario.paper_location,
            correctness=scenario.correctness.value,
            key=(row["cell"], row["method"]),
            blocking=blocking,
            negative_key=negative_key,
        )
        if scenario.paper_location == "supplement":
            supplementary_rows += 1
            if old_role != "blocking_formal":
                raise ValueError("unexpected source role for supplementary sensitivity")
        rebuilt: dict[str, Any] = {}
        for key, value in row.items():
            rebuilt[key] = value
            if key == "method":
                rebuilt["inferential_scope"] = inferential_scope
                rebuilt["gate_role"] = gate_role
        corrected.append(rebuilt)

    output_directory.mkdir(parents=True, exist_ok=False)
    output_summary = output_directory / "summary_scope_corrected.csv"
    with output_summary.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(corrected[0]))
        writer.writeheader()
        writer.writerows(corrected)
    output_hash = sha256(output_summary.read_bytes()).hexdigest()
    implementation_hash = sha256(Path(__file__).read_bytes()).hexdigest()
    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "source_summary": str(source_summary),
        "source_summary_sha256": expected_summary_sha256,
        "source_report": str(source_report),
        "source_report_sha256": expected_report_sha256,
        "source_protocol": str(protocol_path),
        "source_protocol_sha256": protocol.source_sha256,
        "run_authorization": str(run_authorization),
        "run_authorization_sha256": sha256(authorization_bytes).hexdigest(),
        "transformation_implementation_sha256": implementation_hash,
        "derived_summary": output_summary.name,
        "derived_summary_sha256": output_hash,
        "row_count": len(corrected),
        "supplementary_rows_corrected": supplementary_rows,
        "source_artifacts_modified": False,
        "correction": (
            "The legacy calibration_role field was split into inferential_scope and "
            "gate_role; prespecified M10/HET/NLB rows are formal, nonblocking "
            "supplementary sensitivities."
        ),
    }
    report_path = output_directory / "scope_correction_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _scope_and_gate_role(
    *,
    paper_location: str,
    correctness: str,
    key: tuple[str, str],
    blocking: set[tuple[str, str]],
    negative_key: tuple[str, str],
) -> tuple[str, str]:
    if paper_location == "supplement":
        return "formal", "nonblocking_supplement"
    if key == negative_key or correctness == "BW":
        return "descriptive_negative_control", "blocking_negative_control"
    if key in blocking:
        return "formal", "blocking_formal"
    if key[1] == "full-data-oracle":
        return "formal_benchmark", "nonblocking_benchmark"
    return "descriptive", "nonblocking_descriptive"


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-summary", type=Path, required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--run-authorization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-summary-sha256", required=True)
    parser.add_argument("--expected-report-sha256", required=True)
    arguments = parser.parse_args()
    report = build_scope_corrected_summary(
        source_summary=arguments.source_summary,
        source_report=arguments.source_report,
        protocol_path=arguments.protocol,
        run_authorization=arguments.run_authorization,
        output_directory=arguments.output,
        expected_summary_sha256=arguments.expected_summary_sha256,
        expected_report_sha256=arguments.expected_report_sha256,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
