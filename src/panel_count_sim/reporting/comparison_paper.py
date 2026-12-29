"""Render only from a complete public reproduction; never draw data, bootstrap or refit."""

import argparse
import csv
import json
from pathlib import Path

from . import comparison_tables as src
from . import comparison_figures as figures
from .aipw_extension_tables import _fixed, _sha256
from ..comparison import targets
from ..simulation.comparison.plan import digest
from ..simulation.comparison.storage import read
from ..simulation.comparison.production.protocol import BUDGET_SHA256, require_approval


def source_file(release, entry, key):
    path = (release / entry[key]).resolve()
    src.require(path.parent == (release / entry["root"]).resolve()
                and path.is_relative_to(release), key + " path")
    src.require(_sha256(path) == entry[key + "_sha256"], key + " checksum")
    return path


def inputs(release):
    meta = json.loads((release / "reproduction_manifest.json").read_text())
    src.require(meta["status"] == "completed" and
                meta["schema_version"] == "panel-count-publication-reproduction-2", "release")
    studies = meta["studies"]
    anchor, ext = (studies[k] for k in ("anchor_v13", "extension_v1"))
    for entry in (anchor, ext):
        report = json.loads(source_file(release, entry, "report").read_text())
        src.require(report["status"] == "passed", "study 1A failed")
        if entry is anchor:
            src.require(report["schema_version"] == "aipw-production-1", "anchor production")
        else:
            src.require(report["stage"] == "production", "extension production")
    cmp = studies["comparison_v1_1"]
    index = read(source_file(release, cmp, "index"))
    g0 = read(source_file(release, cmp, "preflight"))
    src.require(g0["status"] == "passed" and digest(g0) == index["preflight_sha256"], "preflight")
    key = index["manifest_sha256"]
    src.require(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "run id")
    root = release / cmp["root"] / key
    src.require(not (root / "stopped.json").exists() and not (root / "errors").exists(), "incomplete")
    return source_file(release, anchor, "summary"), source_file(release, ext, "summary"), root, index


def checked_pages(root, index):
    report = read(root / "production_report.json")
    bundle = read(root / "manifest.json")
    manifest = bundle["manifest"]
    require_approval(manifest, bundle["authorization"])
    src.require(digest(manifest) == root.name == report["manifest_sha256"], "manifest")
    src.require(manifest["implementation"]["budget_sha256"] == BUDGET_SHA256, "budget")
    src.require(digest(report) == index["report_sha256"], "production report")
    src.require(digest(bundle["authorization"]) == report["authorization_sha256"], "request")
    src.require(report["status"] == "complete" and not report["claim_limits"], "restricted")
    src.require(report["counts"] == [19000, 23000, 146000, 124000], "run size")
    pages = {key: read(root / f"{key}.json") for key in ("rows", "targets", "paired", "failures")}
    for key, page in pages.items():
        src.require(digest(page) == report["pages"][key], key + " checksum")
    validate_pages(pages)
    return pages


def validate_pages(pages):
    src.require(not pages["failures"], "failed fits: inspect summaries, do not print success claims")
    expected = set()
    for study, cell, requested, fit, scope, _, sizes in targets.expected_references():
        method, spec = requested.split("/")[2:]
        if study == "3":
            cell = f"{cell}/{spec}"
        for n in sizes:
            key = f"n{n}/{study}/{cell}/{method}"
            row = pages["rows"][key]
            count = 4000 if study == "3" and n == 800 else 1000
            src.require(key not in expected and row["fit"] == fit, key)
            expected.add(key)
            src.require(row["inferential_scope"] == scope, key)
            src.require(row["n_estimate"] == row["n_inference"] == row["n_attempted"] == count, key)
            paired = pages["paired"][key.rsplit("/", 1)[0]]
            src.require(paired["common_ids"] == list(range(count)), key)
            ref = pages["targets"][fit]
            for i, c in enumerate(src.COEFS):
                x = row["metrics"][c]
                src.require(abs(x["bias"] - x["root_error"] - ref["root"][i] + ref["truth"][i]) < 1e-10, key)
                src.require(abs(x["rmse"]**2 - x["bias"]**2 - (1 - 1/count)*x["mcsd"]**2) < 1e-10, key)
                src.require(abs(x["hits"]/count - x["cp"]) < 1e-12, key)
    src.require(expected == set(pages["rows"]), "study inventory")


def panel(title, width):
    return rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{title}}}}} \\"


def method(m):
    return r"$\mathsf{" + m + "}$"


def values(row, names, digits):
    return [_fixed(row["metrics"][c][key], d) for c in src.COEFS
            for key, d in zip(names, digits, strict=True)]


def grouped(title, label, headers, fmt, body, note):
    block = "".join("S[table-format=" + f + "]" for f in fmt)
    width = len(fmt)
    names = " & ".join("{" + h + "}" for h in headers)
    heading = (
        rf"& & \multicolumn{{{width}}}{{c}}{{$\beta$}} & \multicolumn{{{width}}}{{c}}{{$\gamma$}} \\"
        "\n" + rf"\cmidrule(lr){{3-{2+width}}}\cmidrule(lr){{{3+width}-{2+2*width}}}"
        "\n" + src.data_row("Design", "Fit", names, names)
    )
    return src.table(title, "supp-" + label, "ll" + block + r"@{\hspace{10pt}}" + block,
                     heading, body, note).replace(r"\small", r"\footnotesize").replace("2.7pt", "2pt")


def balance(rows):
    body = []
    for n, model, desc in [(200, "M", "Intercepts"), (800, "M", "Intercepts"),
                           (800, "K", "Correct propensity models")]:
        body.append(panel(rf"{desc} ({model}), $n={n}$", 12))
        for mask in ("B", "U", "C"):
            for m in ("I", "IA", "P", "J"):
                row = rows[f"n{n}/1B/{mask}-{model}/{m}"]
                if m in ("P", "J"):
                    src.require(row["metrics"] == rows[f"n{n}/1B/B-{model}/{m}"]["metrics"], "pair alias")
                    if mask != "C":
                        continue
                body.append(src.data_row({"I": mask, "P": "All"}.get(m, ""), method(m),
                    *values(row, ("bias", "mcsd", "rmse", "root_error", "bias_mcse"), (4, 3, 3, 4, 4))))
            body.append(r"\addlinespace[2pt]")
    return grouped(
        "Study 1B: sampling error and displacement from the profiled roots.",
        "balance", ("Bias", "MCSD", "RMSE", "Error", "MCSE"),
        ("+1.4", "1.3", "1.3", "+1.4", "1.4"), body[:-1],
        r"""B: balanced; U: imbalanced; C: cancellation across center types. All: identical
pair fits across the three attendance laws. Fits are individual IPW ($\mathsf I$),
matched individual augmentation ($\mathsf{IA}$), pair IPW ($\mathsf P$) and pair AIPW
($\mathsf J$). Bias and root mean squared error (RMSE) use the true coefficient;
Error subtracts the method's population root instead of the truth from the Monte Carlo
mean. Its Monte Carlo standard error (MCSE) is MCSD/$\sqrt{1000}$. All fits succeeded.""")


def inference(rows, study):
    body = []

    def add(label, key, methods):
        for i, m in enumerate(methods):
            row = rows[f"{key}/{m}"]
            src.require(row["inferential_scope"] == "formal", key)
            body.append(src.data_row(label if not i else "", method(m),
                        *values(row, ("bias", "mcsd", "avg_se", "cp"), (4, 3, 3, 3))))
        body.append(r"\addlinespace[2pt]")

    if study == 2:
        title = "Studies 1B and 2: regression inference after fitting the working models."
        body.append(panel(r"Study 1B: intercepts (M) or correct probabilities (K)", 10))
        for n in (200, 800):
            add(f"M, $n={n}$", f"n{n}/1B/B-M", "J")
        for mask in ("B", "U", "C"):
            add(f"K, {mask}", f"n800/1B/{mask}-K", "I")
        add("K, all", "n800/1B/B-K", "PJ")
        for n in (200, 800):
            body.append(panel(rf"Study 2: signal and joint logit, $n={n}$", 10))
            for cell, (d, spec) in targets.E_CELLS.items():
                a = targets.PARAMETERS[d][0]
                add(f"$a={a:g}, L_{spec[1]}$", f"n{n}/2/{cell}", "PJ")
        note = r"""Study 1B uses the notation of Table~\ref{tab:supp-balance}; K uses $n=800$.
Pair results apply to all three laws. Under M only pair AIPW is included for inference;
the matched individual augmentation is diagnostic under both specifications.
All rows use 1,000 replications."""
    else:
        title = "Study 3: regression inference by baseline spread and propensity model."
        for n in (200, 800):
            for spec in ("L0", "L2"):
                body.append(panel(rf"$n={n}$, $L_{spec[1]}$", 10))
                for cell, design in targets.H_CELLS.items():
                    cv = 100 * targets.PARAMETERS[design][1] / 12
                    add(rf"{cv:g}\%", f"n{n}/3/{cell}/{spec}", "IPJ")
        note = r"""Design gives the coefficient of variation of center baseline increments.
Each model uses the same 1,000 replications at $n=200$ or 4,000 at $n=800$."""
    return grouped(title, f"inference-{study}", ("Bias", "MCSD", "AvgSE", "CP"),
                   ("+1.4", "1.3", "1.3", "1.3"), body[:-1],
                   note + r""" $\mathsf I$: individual IPW; $\mathsf P$: pair IPW; $\mathsf J$: pair AIPW.
MCSD is the empirical standard deviation, AvgSE the mean projected sandwich standard
error and CP the coverage of nominal 95\% Wald intervals. All fits succeeded.""")


def reversals(pages):
    body = []
    for spec in ("L0", "L2"):
        for m in ("P", "J"):
            body.append(panel(rf"{src.METHODS[m]} versus individual IPW, $L_{spec[1]}$", 12))
            for cell, design in targets.H_CELLS.items():
                cv = 100 * targets.PARAMETERS[design][1] / 12
                result = []
                for c in src.COEFS:
                    small, large = [src.gain(pages, f"n{n}/3/{cell}/{spec}", m + "_vs_I", c, count)
                                    for n, count in ((200, 1000), (800, 4000))]
                    src.require(small["target"] == large["target"], cell)
                    result.extend(_fixed(x, 2) for x in (small["target"], small["value"],
                                                        small["mcse"], large["value"], large["mcse"]))
                body.append(src.data_row(rf"{cv:g}\%", method(m), *result))
            body.append(r"\addlinespace[4pt]")
    return grouped(
        r"Study 3: variance reduction (\%) relative to individual IPW.",
        "reversal", ("Limit", "$G_{200}$", "MCSE", "$G_{800}$", "MCSE"),
        ("+2.2", "+2.2", "1.2", "+2.2", "1.2"), body[:-1],
        r"""Design is the baseline coefficient of variation. Limit is the first-order reduction;
$G_n$ uses empirical variances from 1,000 ($n=200$) or 4,000 ($n=800$) common replications.
Negative values favor individual IPW under the same specification. MCSE is the standard
deviation over 2,000 paired bootstrap draws, in percentage points.""")


def write_rows(rows, path):
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        columns = ["fit", "inferential_scope", "n_attempted", "n_estimate", "n_inference"]
        metrics = ["bias", "bias_mcse", "root_error", "mcsd", "rmse", "avg_se",
                   "avgse_mcsd", "cp", "cp_mcse", "hits"]
        writer.writerow(["row", "parameter", *columns, *metrics])
        for key, row in rows.items():
            for c, x in row["metrics"].items():
                writer.writerow([key, c, *(row[k] for k in columns), *(x[k] for k in metrics)])


def render(release: Path, out: Path):
    release = release.resolve()
    anchor, extension, root, index = inputs(release)
    pages = checked_pages(root, index)
    write_exhibits(anchor, extension, pages, out, root.name,
                   _sha256(root / "production_report.json"))


def write_exhibits(anchor, extension, pages, out, manifest_id, report_sha):
    rows = pages["rows"]
    tables = {
        "tables/table_1_sample_size": src.sample_size(anchor, extension),
        "tables/table_2_balance": src.balance(pages),
        "tables/table_3_augmentation": src.augmentation(pages),
        "supplement/tables/comparison_balance": balance(rows),
        "supplement/tables/comparison_inference_2": inference(rows, 2),
        "supplement/tables/comparison_inference_3": inference(rows, 3),
        "supplement/tables/comparison_reversal": reversals(pages),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, source in tables.items():
        target = out / (name + ".tex")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    figures.render(out / "figs", pages, manifest_id, report_sha)
    write_rows(rows, out / "estimates.csv")
    manifest = {
        "study_1a": {"anchor": _sha256(anchor), "extension": _sha256(extension)},
        "manifest": manifest_id, "production_report": report_sha,
        "renderer": {Path(p).name: _sha256(Path(p)) for p in (__file__, src.__file__, figures.__file__)},
        "files": {str(p.relative_to(out)): _sha256(p) for p in sorted(out.rglob("*")) if p.is_file()},
    }
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.release, args.output)
    print(args.output)
