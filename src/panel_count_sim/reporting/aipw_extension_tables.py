"""Render the paper tables from the frozen anchor and extension summaries."""

from __future__ import annotations

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path


PARAMETERS = ("beta", "gamma")
BRANCHES = ("BC", "P", "Q", "BW")
BRANCH_LABELS = {
    "BC": "Both correct (BC)",
    "P": "Propensity correct (P)",
    "Q": "Outcome correct (Q)",
    "BW": r"Both wrong (BW)$^{\dagger}$",
}
METHODS = (
    "AIPW-II",
    "IPW-only",
    "outcome-regression-only",
    "complete-pair",
    "full-data-oracle",
)
METHOD_LABELS = {
    "AIPW-II": "AIPW-II",
    "IPW-only": "IPW only",
    "outcome-regression-only": "OR only",
    "complete-pair": "Complete pair",
    "full-data-oracle": "Full-data oracle",
}


def generate_extension_tables(
    *,
    anchor_summary: Path,
    anchor_report: Path,
    extension_summary: Path,
    extension_ledger: Path,
    tex_root: Path,
) -> list[Path]:
    anchor_report_data = json.loads(anchor_report.read_text(encoding="utf-8"))
    if anchor_report_data.get("schema_version") != "aipw-production-1":
        raise ValueError("anchor report schema mismatch")
    if anchor_report_data.get("status") != "passed":
        raise ValueError("anchor production did not pass")
    expected_anchor = anchor_report.parent / anchor_report_data["artifacts"]["summary_csv"]
    if expected_anchor.resolve() != anchor_summary.resolve():
        raise ValueError("anchor summary does not match its report")

    extension_ledger_data = json.loads(extension_ledger.read_text(encoding="utf-8"))
    if extension_ledger_data.get("status") != "completed_passed":
        raise ValueError("extension production did not pass")
    expected_extension_hash = extension_ledger_data["publication_summary_sha256"]
    if _sha256(extension_summary) != expected_extension_hash:
        raise ValueError("extension publication-summary hash mismatch")

    anchor = _index(anchor_summary)
    extension = _index(extension_summary)
    _validate_rows(anchor, extension)
    source_note = (
        f"Anchor SHA-256: {_sha256(anchor_summary)}\n"
        f"% Extension publication-summary SHA-256: {expected_extension_hash}\n"
    )
    outputs = {
        tex_root / "tables/table_1_aipw_sample_size.tex":
            _table_sample_size(anchor, extension, source_note),
        tex_root / "tables/table_2_aipw_positivity.tex":
            _table_positivity(anchor, extension, source_note),
        tex_root / "tables/table_3_aipw_noniid.tex":
            _table_noniid(anchor, extension, source_note),
        tex_root / "supplement/tables/table_s1_aipw_sensitivities.tex":
            _table_sensitivities(extension, source_note),
        tex_root / "supplement/tables/table_s2_aipw_oracle.tex":
            _table_oracle(anchor, extension, source_note),
        tex_root / "supplement/tables/table_s3_aipw_all_methods.tex":
            _table_anchor_all_methods(anchor, source_note),
        tex_root / "supplement/tables/table_s4_aipw_or_diagnostics.tex":
            _table_or_diagnostics(anchor, source_note),
    }
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_text(path, content)
    return list(outputs)


def _index(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {(row["cell"], row["method"], row["parameter"]): row for row in rows}


def _validate_rows(
    anchor: dict[tuple[str, str, str], dict[str, str]],
    extension: dict[tuple[str, str, str], dict[str, str]],
) -> None:
    required_anchor = {
        (f"M2-{branch}", method, parameter)
        for branch in BRANCHES for method in METHODS for parameter in PARAMETERS
    }
    if set(anchor) != required_anchor:
        raise ValueError("anchor summary row set has drifted")
    required_extension = {
        (cell, method, parameter)
        for cell, methods in {
            "N100-BC": ("AIPW-II", "IPW-only"),
            "N100-P": ("AIPW-II", "IPW-only"),
            "N100-Q": ("AIPW-II",),
            "N100-BW": ("AIPW-II",),
            "POS-P": ("AIPW-II", "IPW-only", "complete-pair"),
            "NI-BC": ("AIPW-II", "full-data-oracle"),
            "NI-P": ("AIPW-II", "full-data-oracle"),
            "NI-Q": ("AIPW-II", "full-data-oracle"),
            "M10-BC": ("AIPW-II",),
            "M10-Q": ("AIPW-II",),
            "HET-BC": ("AIPW-II",),
            "HET-Q": ("AIPW-II",),
            "NLB-BC": ("AIPW-II",),
            "NLB-Q": ("AIPW-II",),
        }.items()
        for method in methods for parameter in PARAMETERS
    }
    if set(extension) != required_extension:
        raise ValueError("extension summary row set has drifted")


def _table_sample_size(anchor, extension, source_note: str) -> str:
    def branch_rows(branches: tuple[str, ...]) -> str:
        body: list[str] = []
        for parameter in PARAMETERS:
            for branch_index, branch in enumerate(branches):
                n100 = extension[(f"N100-{branch}", "AIPW-II", parameter)]
                n200 = anchor[(f"M2-{branch}", "AIPW-II", parameter)]
                body.append(" & ".join((
                    _parameter(parameter) if branch_index == 0 else "",
                    branch,
                    _fixed(n100["bias"], 4), _ese_ase(n100),
                    _fixed(n100["coverage"], 3),
                    _fixed(n200["bias"], 4), _ese_ase(n200),
                    _fixed(n200["coverage"], 3),
                )) + r" \\")
            if parameter != PARAMETERS[-1]:
                body.append(r"\addlinespace[2pt]")
        return "\n".join(body)

    supported_body = branch_rows(("BC", "P", "Q"))
    negative_control_body = branch_rows(("BW",))
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{AIPW-II operating characteristics across numbers of centers and nuisance-correctness branches.}}
\label{{tab:aipw-sample-size}}
\begingroup
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{$n=100$}} &
\multicolumn{{3}}{{c}}{{$n=200$}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
Par. & Branch & Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel A. Theorem-supported branches}}}} \\
\addlinespace[1pt]
{supported_body}
\addlinespace[4pt]
\multicolumn{{8}}{{l}}{{\textit{{Panel B. Prespecified negative control}}}} \\
\addlinespace[1pt]
{negative_control_body}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Each $n$-specific operating-characteristic triplet is based on $R=1000$
successful AIPW-II fits with five subjects per center. MCSD is the empirical
standard deviation, AvgSE in parentheses is the mean projected-sandwich
standard error, and CP is coverage of nominal 95\% Wald intervals. BC, P, and Q are
the theorem-supported union-model branches. BW is descriptive and has no union-model
coverage guarantee.
\end{{minipage}}
\end{{table}}
"""


def _table_positivity(anchor, extension, source_note: str) -> str:
    body: list[str] = []
    methods = ("AIPW-II", "IPW-only", "complete-pair")
    regimes = (
        (anchor, "M2-P"),
        (extension, "POS-P"),
    )
    for parameter in PARAMETERS:
        for method_index, method in enumerate(methods):
            standard = regimes[0][0][(regimes[0][1], method, parameter)]
            challenging = regimes[1][0][(regimes[1][1], method, parameter)]
            body.append(" & ".join((
                _parameter(parameter) if method_index == 0 else "",
                METHOD_LABELS[method],
                _fixed(standard["bias"], 4), _ese_ase(standard),
                _fixed(standard["coverage"], 3),
                _fixed(challenging["bias"], 4), _ese_ase(challenging),
                _fixed(challenging["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Method comparison under standard and challenging joint positivity.}}
\label{{tab:aipw-positivity}}
\begingroup
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{Standard}} &
\multicolumn{{3}}{{c}}{{Challenging}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
Par. & Method & Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Both designs use the propensity-correct P branch and $R=1000$. The challenging
design has minimum true pair-attendance probability 0.062 and fifth percentile 0.090.
AIPW-II and IPW-only are theorem-supported in this branch. Complete-pair results are
descriptive and show the consequence of omitting attendance correction. SE in
parentheses is AvgSE, the average estimated standard error.
\end{{minipage}}
\end{{table}}
"""


def _table_noniid(anchor, extension, source_note: str) -> str:
    body: list[str] = []
    for parameter in PARAMETERS:
        for branch_index, branch in enumerate(("BC", "P", "Q")):
            iid = anchor[(f"M2-{branch}", "AIPW-II", parameter)]
            noniid = extension[(f"NI-{branch}", "AIPW-II", parameter)]
            body.append(" & ".join((
                _parameter(parameter) if branch_index == 0 else "",
                branch,
                _fixed(iid["bias"], 4), _ese_ase(iid), _fixed(iid["coverage"], 3),
                _fixed(noniid["bias"], 4), _ese_ase(noniid), _fixed(noniid["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{AIPW-II under iid and center-dependent covariate distributions.}}
\label{{tab:aipw-noniid}}
\begingroup
\setlength{{\tabcolsep}}{{3.2pt}}
\renewcommand{{\arraystretch}}{{1.06}}
\footnotesize
\begin{{tabular}}{{llrrrrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{IID covariates}} &
\multicolumn{{3}}{{c}}{{Center-dependent covariates}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
Par. & Branch & Bias & MCSD (AvgSE) & CP & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
$n=200$, five subjects per center, and $R=1000$. In the center-dependent design,
binary covariate prevalences vary with a fixed center score through a logit slope
$\log(3)$. The center-dependent columns directly evaluate the projected-centering and non-IID
sandwich construction. AvgSE in parentheses is the average estimated standard error.
\end{{minipage}}
\end{{table}}
"""


def _table_sensitivities(extension, source_note: str) -> str:
    body: list[str] = []
    designs = (
        ("Cluster size $m=10$", "M10"),
        (r"Baseline heterogeneity $\delta=0.60$", "HET"),
        (r"Nonlinear $\mu_{0k}(t)$", "NLB"),
    )
    for parameter in PARAMETERS:
        for label, prefix in designs:
            for branch_index, branch in enumerate(("BC", "Q")):
                row = extension[(f"{prefix}-{branch}", "AIPW-II", parameter)]
                body.append(" & ".join((
                    _parameter(parameter) if label == designs[0][0] and branch_index == 0 else "",
                    label if branch_index == 0 else "",
                    branch, _fixed(row["bias"], 4),
                    _ese_ase(row), _fixed(row["coverage"], 3),
                )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{AIPW-II sensitivity to cluster size, baseline heterogeneity, and baseline shape.}}
\label{{tab:supp-aipw-sensitivities}}
\small
\begin{{tabular}}{{lllrrr}}
\toprule
Par. & Sensitivity & Branch & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
All rows use $n=200$ centers and $R=1000$. The nonlinear cumulative baseline is
$\mu_{{0k}}(t)=a_k\{{0.4t+t^2/15\}}$. These are formal but prespecified nonblocking
supplementary sensitivities; every row is reported irrespective of its result.
\end{{minipage}}
\end{{table}}
"""


def _table_oracle(anchor, extension, source_note: str) -> str:
    body: list[str] = []
    designs = (
        ("iid", BRANCHES, anchor, "M2"),
        ("Center-dependent", ("BC", "P", "Q"), extension, "NI"),
    )
    for parameter in PARAMETERS:
        for design_index, (design, branches, index, prefix) in enumerate(designs):
            for branch_index, branch in enumerate(branches):
                row = index[(f"{prefix}-{branch}", "full-data-oracle", parameter)]
                body.append(" & ".join((
                    _parameter(parameter) if design_index == 0 and branch_index == 0 else "",
                    design if branch_index == 0 else "",
                    branch, row["n_success"],
                    _fixed(row["bias"], 4), _ese_ase(row), _fixed(row["coverage"], 3),
                )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Full-data-oracle diagnostics.}}
\label{{tab:supp-aipw-oracle}}
\small
\begin{{tabular}}{{lllrrrr}}
\toprule
Par. & Covariate design & Branch & $R_{{\rm succ}}$ & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
The oracle uses unmasked complete attendance data and is a nonblocking formal
benchmark. BW remains a descriptive negative-control design even for comparisons
with the oracle.
\end{{minipage}}
\end{{table}}
"""


def _table_anchor_all_methods(anchor, source_note: str) -> str:
    def panel_body(methods: tuple[str, ...]) -> str:
        body: list[str] = []
        for parameter in PARAMETERS:
            for branch_index, branch in enumerate(BRANCHES):
                row = [
                    _parameter(parameter) if branch_index == 0 else "",
                    branch,
                ]
                for method in methods:
                    value = anchor[(f"M2-{branch}", method, parameter)]
                    row.extend(
                        (
                            value["n_success"],
                            _fixed(value["bias"], 4),
                            _fixed(value["coverage"], 3),
                        )
                    )
                body.append(" & ".join(row) + r" \\")
            if parameter != PARAMETERS[-1]:
                body.append(r"\addlinespace[2pt]")
        return "\n".join(body)

    primary_methods = ("AIPW-II", "IPW-only", "complete-pair")
    diagnostic_methods = ("outcome-regression-only",)
    benchmark_methods = ("full-data-oracle",)
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Compact method-by-branch summary for the $n=200$ anchor design.}}
\label{{tab:supp-aipw-all-methods}}
\begingroup
\setlength{{\tabcolsep}}{{2.6pt}}
\renewcommand{{\arraystretch}}{{1.05}}
\footnotesize
\textit{{Panel A. Proposed method and primary component comparisons}}\\[3pt]
\begin{{tabular}}{{llrrrrrrrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{Proposed: AIPW-II}} &
\multicolumn{{3}}{{c}}{{IPW only}} &
\multicolumn{{3}}{{c}}{{Complete pair}} \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}\cmidrule(lr){{9-11}}
Par. & Branch &
$R_{{\rm succ}}$ & Bias & CP &
$R_{{\rm succ}}$ & Bias & CP &
$R_{{\rm succ}}$ & Bias & CP \\
\midrule
{panel_body(primary_methods)}
\bottomrule
\end{{tabular}}
\\[7pt]
\textit{{Panel B. Outcome-regression diagnostic}}\\[3pt]
\begin{{tabular}}{{llrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{OR only$^\dagger$}} \\
\cmidrule(lr){{3-5}}
Par. & Branch & $R_{{\rm succ}}$ & Bias & CP \\
\midrule
{panel_body(diagnostic_methods)}
\bottomrule
\end{{tabular}}
\\[7pt]
\textit{{Panel C. Full-data benchmark}}\\[3pt]
\begin{{tabular}}{{llrrr}}
\toprule
& & \multicolumn{{3}}{{c}}{{Full-data oracle}} \\
\cmidrule(lr){{3-5}}
Par. & Branch & $R_{{\rm succ}}$ & Bias & CP \\
\midrule
{panel_body(benchmark_methods)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
Each branch contains 1,000 generated datasets. AIPW-II is theorem-supported in BC,
P, and Q; IPW-only is theorem-supported in BC and P. Other wrong-branch comparators
are descriptive, and oracle rows are nonblocking benchmarks. $^\dagger$OR-only
lacks a proved local-identification condition and is reported only as a diagnostic.
\end{{minipage}}
\end{{table}}
"""


def _table_or_diagnostics(anchor, source_note: str) -> str:
    body: list[str] = []
    for parameter in PARAMETERS:
        for branch_index, branch in enumerate(BRANCHES):
            row = anchor[(f"M2-{branch}", "outcome-regression-only", parameter)]
            body.append(" & ".join((
                _parameter(parameter) if branch_index == 0 else "",
                branch, row["n_success"], _fixed(row["bias"], 4),
                _fixed(row["mcsd"], 3), _fixed(row["mean_se"], 3),
                _fixed(row["se_to_mcsd"], 3), _fixed(row["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Descriptive diagnostics for the outcome-regression-only comparator.}}
\label{{tab:supp-aipw-or-diagnostics}}
\small
\begin{{tabular}}{{llrrrrrr}}
\toprule
Par. & Branch & $R_{{\rm succ}}$ & Bias & MCSD & AvgSE & AvgSE/MCSD & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
OR-only lacks a proved local-identification condition and a justified non-IID
projected sandwich. Its 79 failures and all inferential summaries are descriptive;
CP is calculated among successful fits.
\end{{minipage}}
\end{{table}}
"""


def _header(source_note: str) -> str:
    return "% Generated from frozen AIPW anchor and extension summaries.\n% " + source_note


def _parameter(value: str) -> str:
    return rf"$\{value}$"


def _ese_ase(row: dict[str, str]) -> str:
    return f'{_fixed(row["mcsd"], 3)} ({_fixed(row["mean_se"], 3)})'


def _fixed(value: str, digits: int) -> str:
    number = float(value)
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--anchor-summary", type=Path, required=True)
    parser.add_argument("--anchor-report", type=Path, required=True)
    parser.add_argument("--extension-summary", type=Path, required=True)
    parser.add_argument("--extension-ledger", type=Path, required=True)
    parser.add_argument("--tex-root", type=Path, required=True)
    arguments = parser.parse_args()
    outputs = generate_extension_tables(
        anchor_summary=arguments.anchor_summary,
        anchor_report=arguments.anchor_report,
        extension_summary=arguments.extension_summary,
        extension_ledger=arguments.extension_ledger,
        tex_root=arguments.tex_root,
    )
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
