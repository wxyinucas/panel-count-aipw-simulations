"""Generate paper tables from the frozen Wang/AIPW production ledger."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from typing import Any


def generate_wang_comparison_tables(
    ledger_path: Path | str,
    *,
    main_output: Path | str,
    supplement_output: Path | str,
) -> None:
    """Verify frozen artifacts and generate the main and supplementary tables."""

    ledger_file = Path(ledger_path).resolve()
    experiment_root = ledger_file.parents[3]
    ledger = _load_json(ledger_file)
    if ledger.get("status") != "completed_passed" or ledger.get("passed") is not True:
        raise ValueError("Wang production ledger is not completed and passed")

    summary_item = ledger["artifacts"]["summary"]
    report_item = ledger["artifacts"]["report"]
    summary_path = experiment_root / str(summary_item["path"])
    report_path = experiment_root / str(report_item["path"])
    _verify_sha(summary_path, str(summary_item["sha256"]), "summary")
    _verify_sha(report_path, str(report_item["sha256"]), "report")
    report = _load_json(report_path)
    if report.get("passed") is not True:
        raise ValueError("Wang production report did not pass")

    with summary_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    _validate_rows(rows)
    source_comment = (
        "% Generated from the frozen paired Wang/AIPW production summary.\n"
        f"% Summary SHA-256: {summary_item['sha256']}\n"
        f"% Report SHA-256: {report_item['sha256']}\n"
    )
    Path(main_output).write_text(
        source_comment + _main_table(rows),
        encoding="utf-8",
    )
    Path(supplement_output).write_text(
        source_comment + _supplement_table(rows),
        encoding="utf-8",
    )


def _main_table(rows: list[dict[str, str]]) -> str:
    labels = {
        "W24-CAL-NONINFORMATIVE": ("Noninformative", "BC"),
        "W24-P-INFORMATIVE": ("Informative", "P"),
        "W24-Q-INFORMATIVE": ("Informative", "Q"),
    }
    body = []
    for cell, (attendance, branch) in labels.items():
        aipw = _row(rows, cell, "AIPW-II", "beta")
        wang = _row(rows, cell, "Wang-II", "beta")
        body.append(
            f"{attendance} & {branch} & $\\beta$ & "
            f"{_bias(aipw)} & {_spread(aipw)} & {_cp(aipw)} & "
            f"{_bias(wang)} & {_spread(wang)} & {_cp(wang)} \\\\"
        )
    formal_row = body[0]
    stress_rows = "\n".join(body[1:])
    return rf"""\begin{{table}}[!ht]
\centering
\caption{{Paired comparison with Wang et al.'s Model II under noninformative and
informative scheduled attendance.}}
\label{{tab:wang-comparison}}
\begingroup
\setlength{{\tabcolsep}}{{2.5pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\small
\begin{{tabular}}{{lllrrrrrr}}
\toprule
& & & \multicolumn{{3}}{{c}}{{AIPW-II}} &
\multicolumn{{3}}{{c}}{{Wang-II}} \\
\cmidrule(lr){{4-6}}\cmidrule(lr){{7-9}}
Attendance & Branch & Par. &
Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP \\
\midrule
\multicolumn{{9}}{{l}}{{\textit{{Panel A. Formal common-scope calibration}}}} \\
\addlinespace[1pt]
{formal_row}
\addlinespace[4pt]
\multicolumn{{9}}{{l}}{{\textit{{Panel B. Descriptive informative-attendance stress tests}}}} \\
\addlinespace[1pt]
{stress_rows}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Both methods were fitted to each of the same $R=1000$ datasets with $n=200$
centers and five subjects per center; all fits succeeded.  The common target in
this table is the additive coefficient $\beta_0=0.35$.  BC denotes both nuisance
models correct, P the joint-attendance propensity correct, and Q the conditional
pair-contrast regression correct.  Wang-II is an additive comparator whose
estimating equation contains neither inverse-attendance weighting nor augmentation.
Its inferential assessment is formal
only in the noninformative-attendance row; the P and Q rows are descriptive
misspecification comparisons under the prespecified informative-attendance
mechanisms.  CP is coverage of nominal 95\% Wald intervals.
AvgSE in parentheses is the average estimated standard error.
\end{{minipage}}
\end{{table}}
"""


def _supplement_table(rows: list[dict[str, str]]) -> str:
    labels = {
        "W24-CAL-NONINFORMATIVE": ("Noninformative", "BC"),
        "W24-P-INFORMATIVE": ("Informative", "P"),
        "W24-Q-INFORMATIVE": ("Informative", "Q"),
    }
    beta_rows: list[str] = []
    gamma_rows: list[str] = []
    for cell, (attendance, branch) in labels.items():
        aipw_beta = _row(rows, cell, "AIPW-II", "beta")
        wang_beta = _row(rows, cell, "Wang-II", "beta")
        beta_rows.append(
            f"{attendance} & {branch} & {_truth(aipw_beta)} & "
            f"{_bias(aipw_beta)} & {_spread(aipw_beta)} & {_cp(aipw_beta)} & "
            f"{_bias(wang_beta)} & {_spread(wang_beta)} & {_cp(wang_beta)} \\\\"
        )
        aipw_gamma = _row(rows, cell, "AIPW-II", "gamma")
        gamma_rows.append(
            f"{attendance} & {branch} & {_truth(aipw_gamma)} & "
            f"{_bias(aipw_gamma)} & {_spread(aipw_gamma)} & "
            f"{_cp(aipw_gamma)} \\\\"
        )
    return rf"""\begin{{table}}[!ht]
\centering
\caption{{Paired additive-coefficient comparison and AIPW-II multiplicative-coefficient results.}}
\label{{tab:supp-wang-comparison}}
\begingroup
\setlength{{\tabcolsep}}{{2.5pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\small
\textit{{Panel A. Directly comparable additive coefficient $\beta$}}\\[3pt]
\begin{{tabular}}{{lllrrrrrr}}
\toprule
& & & \multicolumn{{3}}{{c}}{{AIPW-II}} &
\multicolumn{{3}}{{c}}{{Wang-II}} \\
\cmidrule(lr){{4-6}}\cmidrule(lr){{7-9}}
Attendance & Branch & True &
Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP \\
\midrule
{beta_rows[0]}
\addlinespace[3pt]
{chr(10).join(beta_rows[1:])}
\bottomrule
\end{{tabular}}
\\[7pt]
\textit{{Panel B. AIPW-II multiplicative coefficient $\gamma$}}\\[3pt]
\begin{{tabular}}{{lllrrr}}
\toprule
Attendance & Branch & True & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(gamma_rows)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Each cell used $n=200$ centers, five subjects per center, and $R=1000$ paired
replications; every reported fit succeeded.  AIPW-II estimates both regression
coordinates.  Wang-II estimates only the common additive target used for the
direct comparison.  Its noninformative-attendance row is a formal nested-model
calibration; its informative-attendance rows are descriptive and quantify what
occurred when this estimator was applied without an attendance correction in
the prespecified P and Q data-generating mechanisms.
\end{{minipage}}
\end{{table}}
"""


def _validate_rows(rows: list[dict[str, str]]) -> None:
    expected = {
        (cell, method, parameter)
        for cell in (
            "W24-CAL-NONINFORMATIVE",
            "W24-P-INFORMATIVE",
            "W24-Q-INFORMATIVE",
        )
        for method, parameter in (
            ("AIPW-II", "beta"),
            ("AIPW-II", "gamma"),
            ("Wang-II", "beta"),
        )
    }
    actual = {
        (row["cell"], row["method"], row["parameter"])
        for row in rows
    }
    if actual != expected:
        raise ValueError(f"unexpected Wang summary membership: {actual ^ expected}")
    if any(int(row["R"]) != 1000 or int(row["n_success"]) != 1000 for row in rows):
        raise ValueError("Wang publication summary contains incomplete rows")


def _row(
    rows: list[dict[str, str]],
    cell: str,
    method: str,
    parameter: str,
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["cell"] == cell
        and row["method"] == method
        and row["parameter"] == parameter
    ]
    if len(matches) != 1:
        raise ValueError(f"nonunique row: {cell}/{method}/{parameter}")
    return matches[0]


def _bias(row: dict[str, str]) -> str:
    value = float(row["Bias"])
    if abs(value) < 0.00005:
        value = 0.0
    return f"{value:.4f}"


def _spread(row: dict[str, str]) -> str:
    return f"{float(row['MCSD']):.3f} ({float(row['AvgSE']):.3f})"


def _cp(row: dict[str, str]) -> str:
    return f"{float(row['CP']):.3f}"


def _truth(row: dict[str, str]) -> str:
    return f"{float(row['truth']):.3f}"


def _parameter(parameter: str) -> str:
    return r"\beta" if parameter == "beta" else r"\gamma"


def _load_json(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return document


def _verify_sha(path: Path, expected: str, label: str) -> None:
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{label} hash mismatch: expected {expected}, got {actual}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--main-output", type=Path, required=True)
    parser.add_argument("--supplement-output", type=Path, required=True)
    return parser


def main() -> None:
    arguments = _build_parser().parse_args()
    generate_wang_comparison_tables(
        arguments.ledger,
        main_output=arguments.main_output,
        supplement_output=arguments.supplement_output,
    )


if __name__ == "__main__":
    main()
