"""Main-paper table definitions and paired comparison checks."""

import numpy as np

from ..comparison import targets
from . import aipw_extension_tables as legacy

COEFS = ("beta", "gamma")
METHODS = {"I": "Individual IPW", "IA": "Individual augmentation", "P": "Pair IPW", "J": "Pair AIPW"}


def require(ok, context):
    if not ok:
        raise ValueError(f"Unexpected preview input: {context}")


def gain(pages, group, comparison, coef, count):
    p = pages["paired"][group]
    require(p["n_common"] == p["n_attempted"] == count, group)
    require(p["common_ids"] == list(range(count)), group)
    g = p["contrasts"][comparison][coef]
    require(g["n_valid"] == 2000 and not g["n_invalid"], group)
    i = COEFS.index(coef)
    candidate, reference = comparison.split("_vs_")
    cov = p["paired_n_cov"]
    empirical = 100 * (1 - cov[candidate][i][i] / cov[reference][i][i])
    require(abs(empirical - g["value"]) < 1e-9, group)
    return g


def data_row(*cells):
    return " & ".join(cells) + r" \\"


def table(title, label, columns, header, body, note):
    return r"""\begin{table}[!htbp]
\centering
\caption{%(title)s}
\label{tab:%(label)s}
\small
\setlength{\tabcolsep}{2.7pt}
\renewcommand{\arraystretch}{1.09}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}%(columns)s@{}}
\toprule
%(header)s
\midrule
%(body)s
\bottomrule
\end{tabular*}\par
\vspace{4pt}
\begin{minipage}{\linewidth}\footnotesize
%(note)s
\end{minipage}
\end{table}
""" % dict(title=title, label=label, columns=columns, header=header,
           body="\n".join(body), note=note)


def sample_size(anchor_path, extension_path):
    anchor, ext = legacy._index(anchor_path), legacy._index(extension_path)
    legacy._validate_rows(anchor, ext)
    body = []
    for label, branches in [("A. At least one model correct", ("BC", "P", "Q")),
                            ("B. Both models misspecified (negative control)", ("BW",))]:
        if body:
            body.append(r"\addlinespace[5pt]")
        body.append(r"\multicolumn{10}{@{}l}{\textit{Panel " + label + r"}} \\")
        for c in COEFS:
            if c == "gamma":
                body.append(r"\addlinespace[2pt]")
            for j, branch in enumerate(branches):
                values = []
                for data, prefix in ((ext, "N100"), (anchor, "M2")):
                    v = data[f"{prefix}-{branch}", "AIPW-II", c]
                    require(v["n_attempted"] == v["n_success"] == "1000", v["cell"])
                    values.extend(legacy._fixed(v[k], 4 if k == "bias" else 3)
                                  for k in ("bias", "mcsd", "mean_se", "coverage"))
                body.append(data_row(legacy._parameter(c) if not j else "", branch, *values))
    block = "S[table-format=+1.4]*{3}{S[table-format=1.3]}"
    return table(
        "Pair AIPW with intermittent visits: bias, precision and coverage.",
        "aipw-sample-size", "ll" + block + r"@{\hspace{14pt}}" + block,
        r"""& & \multicolumn{4}{c}{$n=100$} & \multicolumn{4}{c}{$n=200$} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Parameter & Branch & {Bias} & {MCSD} & {AvgSE} & {CP} & {Bias} & {MCSD} & {AvgSE} & {CP} \\""", body,
        r"""Each cell used 1,000 successful fits with five subjects per center. BC: both models correct;
P: only the joint propensity correct; Q: only the pair contrast correct; BW: neither correct.
MCSD is the Monte Carlo standard deviation, AvgSE the mean projected sandwich standard
error and CP the coverage of nominal 95\% Wald intervals. Panel B is descriptive.""")


def balance(pages):
    body = []
    for i, c in enumerate(COEFS):
        if i:
            body.append(r"\addlinespace[5pt]")
        for m, name in METHODS.items():
            values = []
            for mask in ("B", "U"):
                key = f"D33/{mask if m in ('I', 'IA') else 'B'}/{m}/M"
                ref = pages["targets"][key]
                limit = ref["root"][i] - ref["truth"][i]
                values.append(legacy._fixed(limit, 4))
                for n in (200, 800):
                    r = pages["rows"][f"n{n}/1B/{mask}-M/{m}"]
                    require(r["fit"] == key and r["n_estimate"] == r["n_attempted"] == 1000, key)
                    require((r["inferential_scope"] == "formal") == (m == "J"), key)
                    x = r["metrics"][c]
                    require(abs(x["bias"] - x["root_error"] - limit) < 1e-10, key)
                    values.append(legacy._fixed(x["bias"], 4))
            body.append(data_row(legacy._parameter(c) if m == "I" else "", name, *values))
    block = "*{3}{S[table-format=+1.4]}"
    return table(
        "Bias under balanced and imbalanced individual weights.",
        "comparison-balance", "ll" + block + r"@{\hspace{16pt}}" + block,
        r"""& & \multicolumn{3}{c}{Balanced} & \multicolumn{3}{c}{Imbalanced} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Parameter & Method & {Limit} & {$n{=}200$} & {$n{=}800$} & {Limit} & {$n{=}200$} & {$n{=}800$} \\""", body,
        r"""Limit is the profiled population root minus the true coefficient. Empirical biases use
1,000 replications per cell and intercept-only propensity models. The designs differ only in
who attends when one subject is present, so both pair estimates are unchanged. Individual
augmentation uses the same contrast model as pair AIPW and is a diagnostic comparator.""")


def augmentation(pages):
    body = []
    for i, c in enumerate(COEFS):
        if i:
            body.append(r"\addlinespace[5pt]")
        for cell, (design, spec) in targets.E_CELLS.items():
            a, _ = targets.PARAMETERS[design]
            cov = [np.array(pages["targets"][f"{design}/B/{m}/{spec}"]["variance"])
                   for m in ("J", "P")]
            theory = targets.gains(*cov)[i]
            values = [legacy._fixed(theory, 2)]
            for n in (200, 800):
                g = gain(pages, f"n{n}/2/{cell}", "J_vs_P", c, 1000)
                require(abs(theory - g["target"]) < 1e-9, cell)
                values.extend(legacy._fixed(g[k], 2) for k in ("value", "mcse"))
            body.append(data_row(legacy._parameter(c) if cell == "E0" else "",
                                 f"{a:g}", f"$L_{spec[1]}$", *values))
    block = r"S[table-format=+2.2]S[table-format=1.2]"
    return table(
        r"Variance reduction (\%) from augmenting pair IPW.",
        "comparison-augmentation", "lccS[table-format=2.2]" + block + r"@{\hspace{18pt}}" + block,
        r"""& & & & \multicolumn{2}{c}{$n=200$} & \multicolumn{2}{c}{$n=800$} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Parameter & {Signal $a$} & Joint logit & {Theory} & {Gain} & {MCSE} & {Gain} & {MCSE} \\""", body,
        r"""Gain is the percentage reduction in variance for pair AIPW relative to pair IPW.
Theory gives the first-order gain. The joint logit includes $V$ in $L_0$, adds $d=U_i-U_j$
in $L_1$ and adds the interaction $Vd$ in $L_2$. Monte Carlo standard errors (MCSE) use
2,000 paired bootstrap draws from 1,000 replications per cell.""")
