"""Generate publication TeX tables from the immutable AIPW production summary."""

from __future__ import annotations

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any


CELL_LABELS = {
    "M2-BC": "Both correct",
    "M2-P": "Propensity correct",
    "M2-Q": "Outcome correct",
    "M2-BW": r"Both wrong$^{\dagger}$",
}
METHOD_LABELS = {
    "AIPW-II": "AIPW-II",
    "IPW-only": "IPW only",
    "outcome-regression-only": "OR only",
    "complete-pair": "Complete pair",
    "full-data-oracle": "Full-data oracle",
}
METHOD_ORDER = tuple(METHOD_LABELS)
CELL_ORDER = tuple(CELL_LABELS)
PARAMETER_ORDER = ("beta", "gamma")


def generate_tables(summary_path: Path, report_path: Path, tex_root: Path) -> list[Path]:
    """Validate production provenance and generate all main/supplement tables."""

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != "aipw-production-1":
        raise ValueError("tables require an aipw-production-1 report")
    if report.get("status") != "passed":
        raise ValueError("refusing to render tables from a failed production report")
    expected_summary = report_path.parent / report["artifacts"]["summary_csv"]
    if summary_path.resolve() != expected_summary.resolve():
        raise ValueError("summary path does not match the production report")

    with summary_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {(row["cell"], row["method"], row["parameter"]): row for row in rows}
    expected = {
        (cell, method, parameter)
        for cell in CELL_ORDER
        for method in METHOD_ORDER
        for parameter in PARAMETER_ORDER
    }
    if set(index) != expected:
        missing = sorted(expected - set(index))
        extra = sorted(set(index) - expected)
        raise ValueError(f"unexpected production rows; missing={missing}, extra={extra}")

    source_hash = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    outputs = {
        tex_root / "tables" / "table_1_aipw_double_robustness.tex":
            _main_double_robustness(index, source_hash),
        tex_root / "tables" / "table_2_aipw_components.tex":
            _main_components(index, source_hash),
        tex_root / "supplement" / "tables" / "table_s1_aipw_all_methods.tex":
            _supplement_all_methods(index, source_hash),
        tex_root / "supplement" / "tables" / "table_s2_aipw_or_diagnostics.tex":
            _supplement_or_diagnostics(index, source_hash),
    }
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_text(path, text)
    return list(outputs)


def _main_double_robustness(
    index: dict[tuple[str, str, str], dict[str, str]], source_hash: str
) -> str:
    union_body: list[str] = []
    negative_body: list[str] = []
    for parameter in PARAMETER_ORDER:
        values = [_parameter(parameter)]
        for cell in ("M2-BC", "M2-P", "M2-Q"):
            row = index[(cell, "AIPW-II", parameter)]
            values.extend(
                (
                    _fixed(row["bias"], 4),
                    f'{_fixed(row["mcsd"], 3)} ({_fixed(row["mean_se"], 3)})',
                    _fixed(row["coverage"], 3),
                )
            )
        union_body.append(" & ".join(values) + r" \\")
        row = index[("M2-BW", "AIPW-II", parameter)]
        negative_body.append(
            " & ".join(
                (
                    _parameter(parameter),
                    _fixed(row["bias"], 4),
                    f'{_fixed(row["mcsd"], 3)} ({_fixed(row["mean_se"], 3)})',
                    _fixed(row["coverage"], 3),
                )
            )
            + r" \\"
        )
    return _header(source_hash) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Double-robustness operating characteristics of AIPW-II.}}
\label{{tab:aipw-double-robustness}}
\begingroup
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\scriptsize
\textit{{Panel A. Union-model branches}}\\[3pt]
\begin{{tabular}}{{l*{{3}}{{rrr}}}}
\toprule
& \multicolumn{{3}}{{c}}{{Both correct (BC)}}
& \multicolumn{{3}}{{c}}{{Propensity correct (P)}}
& \multicolumn{{3}}{{c}}{{Outcome correct (Q)}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}\cmidrule(lr){{8-10}}
Parameter & Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP
& Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(union_body)}
\bottomrule
\end{{tabular}}
\\[7pt]
\textit{{Panel B. Both-wrong negative control (BW)}}\\[3pt]
\begin{{tabular}}{{lrrr}}
\toprule
Parameter & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(negative_body)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
$R=1000$ with 1,000 successful AIPW-II fits in every row. P denotes a correct
joint-attendance propensity model and Q a correct conditional pair-contrast
regression. The true values are $\beta_0=0.350$ and $\gamma_0=0.336$.
Each MCSD (AvgSE) entry gives the Monte Carlo standard deviation followed in
parentheses by the average projected-sandwich standard error; CP is coverage of
nominal 95\% Wald intervals. Panel B is a prespecified descriptive negative control;
its Wald coverage has no union-model guarantee.
\end{{minipage}}
\end{{table}}
"""


def _main_components(
    index: dict[tuple[str, str, str], dict[str, str]], source_hash: str
) -> str:
    body: list[str] = []
    methods = ("AIPW-II", "IPW-only", "complete-pair", "full-data-oracle")
    for cell in ("M2-P", "M2-Q"):
        branch_label = (
            "Propensity correct (P)" if cell == "M2-P" else "Outcome correct (Q)"
        )
        body.append(
            rf"\addlinespace[2pt]\multicolumn{{9}}{{c}}{{\textit{{{branch_label}}}}} \\"
        )
        body.append(r"\cmidrule(lr){1-9}")
        for parameter in PARAMETER_ORDER:
            values = [_parameter(parameter)]
            for method in methods:
                row = index[(cell, method, parameter)]
                values.extend(
                    (
                        _fixed(row["bias"], 4),
                        _fixed(row["coverage"], 3),
                    )
                )
            body.append(" & ".join(values) + r" \\")
    return _header(source_hash) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Component comparisons in the two single-correct nuisance branches.}}
\label{{tab:aipw-components}}
\begingroup
\setlength{{\tabcolsep}}{{3.3pt}}
\renewcommand{{\arraystretch}}{{1.08}}
\small
\begin{{tabular}}{{l*{{4}}{{rr}}}}
\toprule
& \multicolumn{{2}}{{c}}{{AIPW-II}}
& \multicolumn{{2}}{{c}}{{IPW only}}
& \multicolumn{{2}}{{c}}{{Complete pair}}
& \multicolumn{{2}}{{c}}{{Full-data oracle}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}
Parameter & Bias & CP & Bias & CP & Bias & CP & Bias & CP \\
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
$R=1000$; all displayed fits succeeded. AIPW-II is theorem-supported in both
branches, whereas IPW-only is theorem-supported only in the propensity-correct
branch. Complete-pair rows are descriptive; a favorable value in this DGM is not a
robustness guarantee. The full-data oracle uses complete attendance data and is a
nonblocking benchmark. CP is coverage of nominal 95\% Wald intervals.
\end{{minipage}}
\end{{table}}
"""


def _supplement_all_methods(
    index: dict[tuple[str, str, str], dict[str, str]], source_hash: str
) -> str:
    body: list[str] = []
    for cell in CELL_ORDER:
        for method in METHOD_ORDER:
            beta = index[(cell, method, "beta")]
            gamma = index[(cell, method, "gamma")]
            body.append(
                " & ".join(
                    (
                        CELL_LABELS[cell].replace(r"$^{\dagger}$", ""),
                        METHOD_LABELS[method],
                        beta["n_success"],
                        _fixed(beta["bias"], 4),
                        _fixed(beta["coverage"], 3),
                        _fixed(gamma["bias"], 4),
                        _fixed(gamma["coverage"], 3),
                    )
                )
                + r" \\"
            )
    return _header(source_hash) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Complete method-by-branch production summary.}}
\label{{tab:supp-aipw-all-methods}}
\small
\begin{{tabular}}{{llrrrrr}}
\toprule
& & & \multicolumn{{2}}{{c}}{{$\beta$}} & \multicolumn{{2}}{{c}}{{$\gamma$}} \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}
Branch & Method & $R_{{\rm succ}}$ & Bias & CP & Bias & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Each branch contains 1,000 generated datasets. AIPW-II is theorem-supported in BC,
P, and Q; IPW-only is theorem-supported in BC and P. Oracle rows are nonblocking
benchmarks. All other comparator rows, including every OR-only row, are descriptive.
CP is computed among successful fits and must be read together with
$R_{{\rm succ}}$.
\end{{minipage}}
\end{{table}}
"""


def _supplement_or_diagnostics(
    index: dict[tuple[str, str, str], dict[str, str]], source_hash: str
) -> str:
    body: list[str] = []
    for cell in CELL_ORDER:
        for parameter in PARAMETER_ORDER:
            row = index[(cell, "outcome-regression-only", parameter)]
            body.append(
                " & ".join(
                    (
                        CELL_LABELS[cell].replace(r"$^{\dagger}$", ""),
                        _parameter(parameter),
                        row["n_success"],
                        _fixed(row["bias"], 4),
                        _fixed(row["mcsd"], 3),
                        _fixed(row["mean_se"], 3),
                        _fixed(row["se_to_mcsd"], 3),
                        _fixed(row["coverage"], 3),
                    )
                )
                + r" \\"
            )
    return _header(source_hash) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Descriptive diagnostics for the outcome-regression-only comparator.}}
\label{{tab:supp-aipw-or-diagnostics}}
\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
Branch & Parameter & $R_{{\rm succ}}$ & Bias & MCSD & Mean SE & SE/MCSD & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
The OR-only score lacks a proved local-identification condition and a justified
non-IID projected sandwich in the present paper. Its 79 failures (37 BC, one P, and
41 Q) and all inferential summaries are therefore descriptive. CP is calculated only
among successful fits and must not be interpreted as validation of the AIPW Q branch.
\end{{minipage}}
\end{{table}}
"""


def _header(source_hash: str) -> str:
    return (
        "% Generated from immutable AIPW v13 R=1000 production summary.\n"
        f"% Source summary SHA-256: {source_hash}\n"
    )


def _parameter(parameter: str) -> str:
    return rf"$\{parameter}$"


def _fixed(value: str, digits: int) -> str:
    number = float(value)
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}"


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--tex-root", type=Path, required=True)
    arguments = parser.parse_args()
    for output in generate_tables(arguments.summary, arguments.report, arguments.tex_root):
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
