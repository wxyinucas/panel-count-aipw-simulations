"""Render supplementary tables from the frozen AIPW v2 production study."""

from __future__ import annotations

import csv
import hashlib
import json
from argparse import ArgumentParser
from pathlib import Path


PARAMETERS = ("beta", "gamma")
MODEL_I_BRANCHES = ("M1-BC", "M1-P", "M1-Q")
NONIID_BRANCHES = ("NI-BC-VAR", "NI-P-VAR", "NI-Q-VAR")
FRAILTY_BRANCHES = ("CF-BC", "CF-Q")
BRANCH_LABELS = {
    "M1-BC": "Both correct (BC)",
    "M1-P": "Propensity correct (P)",
    "M1-Q": "Outcome correct (Q)",
    "NI-BC-VAR": "Both correct (BC)",
    "NI-P-VAR": "Propensity correct (P)",
    "NI-Q-VAR": "Outcome correct (Q)",
    "CF-BC": "Both correct (BC)",
    "CF-Q": "Outcome correct (Q)",
}
BRANCH_CODES = {
    "M1-BC": "BC",
    "M1-P": "P",
    "M1-Q": "Q",
    "NI-BC-VAR": "BC",
    "NI-P-VAR": "P",
    "NI-Q-VAR": "Q",
    "CF-BC": "BC",
    "CF-Q": "Q",
}


def generate_v2_tables(
    *,
    summary: Path,
    baseline_summary: Path,
    result_ledger: Path,
    scope_adjudication_report: Path,
    tex_root: Path,
) -> list[Path]:
    """Validate frozen provenance and generate Tables S5--S7."""
    ledger = json.loads(result_ledger.read_text(encoding="utf-8"))
    if ledger.get("schema_version") != "aipw-v2-production-result-ledger-1":
        raise ValueError("AIPW v2 result-ledger schema mismatch")
    if ledger.get("status") != "completed_passed":
        raise ValueError("AIPW v2 production did not pass")
    _verify_publication_summary(summary, ledger, scope_adjudication_report)
    _verify_artifact(baseline_summary, ledger, "baseline_summary")

    rows = _index(summary)
    baselines = _baseline_index(baseline_summary)
    _validate_rows(rows, baselines)
    source_note = (
        f"Production-summary SHA-256: {ledger['artifacts']['summary']['sha256']}\n"
        f"% Publication-summary SHA-256: {_sha256(summary)}\n"
        f"% Baseline-summary SHA-256: {_sha256(baseline_summary)}\n"
    )
    outputs = {
        tex_root / "supplement/tables/table_s5_aipw_model_i.tex":
            _table_model_i(rows, baselines, source_note),
        tex_root / "supplement/tables/table_s6_aipw_variance.tex":
            _table_variance(rows, source_note),
        tex_root / "supplement/tables/table_s7_aipw_frailty.tex":
            _table_frailty(rows, source_note),
    }
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_text(path, content)
    return list(outputs)


def _verify_artifact(path: Path, ledger: dict, name: str) -> None:
    artifact = ledger["artifacts"][name]
    if _sha256(path) != artifact["sha256"]:
        raise ValueError(f"{name} hash mismatch")
    expected_suffix = Path(artifact["path"])
    if not str(path.resolve()).endswith(str(expected_suffix)):
        raise ValueError(f"{name} path does not match the result ledger")


def _verify_publication_summary(path: Path, ledger: dict, report_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema_version") != "aipw-v2-publication-scope-adjudication-2":
        raise ValueError("AIPW v2 publication-scope adjudication schema mismatch")
    if report.get("status") != "completed":
        raise ValueError("AIPW v2 publication-scope adjudication did not complete")
    if report.get("source_summary_sha256") != ledger["artifacts"]["summary"]["sha256"]:
        raise ValueError("publication-scope source hash mismatch")
    if _sha256(path) != report.get("derived_summary_sha256"):
        raise ValueError("publication-summary hash mismatch")


def _index(path: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["cell"], row["variance_variant"], row["parameter"]): row
        for row in rows
    }


def _baseline_index(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["cell"]: row for row in rows}


def _validate_rows(rows, baselines) -> None:
    required = {
        (cell, "projected_full_stack", parameter)
        for cell in MODEL_I_BRANCHES + NONIID_BRANCHES + FRAILTY_BRANCHES
        for parameter in PARAMETERS
    }
    required.update({
        (cell, "unprofiled_theta_score", parameter)
        for cell in NONIID_BRANCHES for parameter in PARAMETERS
    })
    missing = required.difference(rows)
    if missing:
        raise ValueError(f"AIPW v2 summary is missing required rows: {sorted(missing)}")
    if set(baselines) != set(MODEL_I_BRANCHES):
        raise ValueError("AIPW v2 baseline-summary row set has drifted")
    for row in rows.values():
        if row["n_attempted"] != "1000" or row["n_success"] != "1000":
            raise ValueError("AIPW v2 publication row is not based on 1000 successes")
    for parameter in PARAMETERS:
        if rows[("CF-Q", "projected_full_stack", parameter)]["inferential_scope"] != "formal":
            raise ValueError("CF-Q publication scope is not formal after adjudication")
    for row in baselines.values():
        if row["n_success"] != "1000" or row["n_positive_grid_times"] != "6":
            raise ValueError("Model I baseline summary has drifted")


def _table_model_i(rows, baselines, source_note: str) -> str:
    parameter_body: list[str] = []
    baseline_body: list[str] = []
    for parameter in PARAMETERS:
        for branch_index, cell in enumerate(MODEL_I_BRANCHES):
            row = rows[(cell, "projected_full_stack", parameter)]
            parameter_body.append(" & ".join((
                _parameter(parameter) if branch_index == 0 else "",
                BRANCH_CODES[cell], _fixed(row["bias"], 4),
                _mcsd_avgse(row), _fixed(row["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            parameter_body.append(r"\addlinespace[2pt]")
    for cell in MODEL_I_BRANCHES:
        baseline = baselines[cell]
        baseline_body.append(" & ".join((
            BRANCH_LABELS[cell],
            _fixed(baseline["mean_absolute_grid_bias"], 4),
            _fixed(baseline["maximum_absolute_grid_bias"], 4),
            _fixed(baseline["mean_grid_rmse"], 3),
            _fixed(baseline["maximum_grid_rmse"], 3),
        )) + r" \\")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{AIPW-I regression and scheduled-time baseline recovery.}}
\label{{tab:supp-aipw-model-i}}
\small
\textit{{Panel A: Regression-parameter operating characteristics}}\\[3pt]
\begin{{tabular}}{{llrrr}}
\toprule
Par. & Branch & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(parameter_body)}
\bottomrule
\end{{tabular}}

\vspace{{7pt}}
\textit{{Panel B: Baseline recovery at scheduled visit times}}\\[3pt]
\begin{{tabular}}{{lrrrr}}
\toprule
Branch & Mean $|$bias$|$ & Max $|$bias$|$ & Mean RMSE & Max RMSE \\
\midrule
{chr(10).join(baseline_body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
All cells use $n=200$ centers, five subjects per center, and $R=1000$ successful
replications. AvgSE in parentheses is the mean theorem-supported projected-sandwich
standard error.
Baseline summaries are calculated over the six positive frozen scheduled times;
the artificial plotting origin and all between-grid interpolation are excluded.
Consequently, Panel B evaluates grid-point recovery, not whole-curve consistency.
\end{{minipage}}
\end{{table}}
"""


def _table_variance(rows, source_note: str) -> str:
    body: list[str] = []
    for parameter in PARAMETERS:
        for branch_index, cell in enumerate(NONIID_BRANCHES):
            projected = rows[(cell, "projected_full_stack", parameter)]
            unprofiled = rows[(cell, "unprofiled_theta_score", parameter)]
            body.append(" & ".join((
                _parameter(parameter) if branch_index == 0 else "",
                BRANCH_CODES[cell], _fixed(projected["bias"], 4),
                _fixed(projected["mcsd"], 3),
                _fixed(projected["mean_se"], 3), _fixed(projected["se_to_mcsd"], 3),
                _fixed(projected["coverage"], 3), _fixed(unprofiled["mean_se"], 3),
                _fixed(unprofiled["se_to_mcsd"], 3), _fixed(unprofiled["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{Projected and unprofiled variance calculations under non-identically distributed centers.}}
\label{{tab:supp-aipw-variance}}
\begingroup
\setlength{{\tabcolsep}}{{3.0pt}}
\renewcommand{{\arraystretch}}{{1.05}}
\footnotesize
\begin{{tabular}}{{llrrrrrrrr}}
\toprule
& & & & \multicolumn{{3}}{{c}}{{Projected full stack}} &
\multicolumn{{3}}{{c}}{{Unprofiled $\theta$ score$^\dagger$}} \\
\cmidrule(lr){{5-7}}\cmidrule(lr){{8-10}}
Par. & Branch & Bias & MCSD & AvgSE & Ratio & CP & AvgSE & Ratio & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\endgroup
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
$n=200$, five subjects per center, and $R=1000$. Ratio is AvgSE/MCSD. Both columns
use the same AIPW-II point estimates. The projected full-stack sandwich is the
theorem-supported construction. $^\dagger$The unprofiled calculation holds fitted
nuisances fixed and is descriptive; it is not an uncentered full-stack sandwich.
Its numerical similarity here does not establish theoretical validity or a general
equivalence between the two variance calculations.
\end{{minipage}}
\end{{table}}
"""


def _table_frailty(rows, source_note: str) -> str:
    body: list[str] = []
    for parameter in PARAMETERS:
        for branch_index, cell in enumerate(FRAILTY_BRANCHES):
            row = rows[(cell, "projected_full_stack", parameter)]
            body.append(" & ".join((
                _parameter(parameter) if branch_index == 0 else "",
                BRANCH_CODES[cell], _fixed(row["bias"], 4),
                _mcsd_avgse(row), _fixed(row["coverage"], 3),
            )) + r" \\")
        if parameter != PARAMETERS[-1]:
            body.append(r"\addlinespace[2pt]")
    return _header(source_note) + rf"""\begin{{table}}[!ht]
\centering
\caption{{AIPW-II sensitivity to shared center frailty.}}
\label{{tab:supp-aipw-frailty}}
\small
\begin{{tabular}}{{llrrr}}
\toprule
Par. & Branch & Bias & MCSD (AvgSE) & CP \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\begin{{minipage}}{{0.96\linewidth}}\footnotesize
All cells use $n=200$ centers, five subjects per center, $R=1000$, and an independent
mean-one Gamma center frailty with variance $0.5$. The frailty multiplies the event
baseline component shared by subjects in a center. BC is a theorem-supported
propensity-branch sensitivity. $Q$ is a theorem-supported outcome-branch sensitivity
under the prespecified anchor-level adjustment history: conditional on that history,
the posterior frailty multiplier is common to all subjects in the center and cancels
from the normalized pair contrast. This does not cover attendance laws that use
post-anchor counts without a correspondingly enlarged contrast regression.
\end{{minipage}}
\end{{table}}
"""


def _header(source_note: str) -> str:
    return "% Generated from the frozen AIPW v2 production summaries.\n% " + source_note


def _parameter(value: str) -> str:
    return rf"$\{value}$"


def _mcsd_avgse(row: dict[str, str]) -> str:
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
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--result-ledger", type=Path, required=True)
    parser.add_argument("--scope-adjudication-report", type=Path, required=True)
    parser.add_argument("--tex-root", type=Path, required=True)
    arguments = parser.parse_args()
    outputs = generate_v2_tables(
        summary=arguments.summary,
        baseline_summary=arguments.baseline_summary,
        result_ledger=arguments.result_ledger,
        scope_adjudication_report=arguments.scope_adjudication_report,
        tex_root=arguments.tex_root,
    )
    for output in outputs:
        print(output)
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
