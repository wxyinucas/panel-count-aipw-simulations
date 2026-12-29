"""Study 3: the two manuscript figures, using the same paired summaries."""

from hashlib import sha256
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np

from ..comparison import targets
from . import comparison_tables as source

N, REPS = 800, 4000
STYLES = {"J": ("#145B92", "-", "o"), "P": ("#B84D13", (0, (4.2, 2.2)), "s")}
SHADE, SHARED, REFERENCE = "#E6F1F3", "#63527F", "#424B53"
CV = np.linspace(0, 50, 501)
FILES = {"A": "figure_1A_crossovers", "B": "figure_1B_propensity"}


def theory(spec, method, cv):
    # At a = 3, enriching both logits removes a 9-unit contribution in
    # the argument of V_I and yields the same first-order V for P and J.
    delta2 = (12 * cv / 100) ** 2
    v_i = targets.individual(delta2 - (9 if spec == "L2" else 0))
    v_pair = targets.AUG if method == "J" or spec == "L2" else targets.PAIR
    return targets.gains(v_pair, v_i)


def extract(pages):
    points = {}
    for spec in ("L0", "L2"):
        for method in STYLES:
            for i, coef in enumerate(source.COEFS):
                series = []
                for cell, design in targets.H_CELLS.items():
                    cv = targets.PARAMETERS[design][1] * 100 / 12
                    group = f"n{N}/3/{cell}/{spec}"
                    g = source.gain(pages, group, method + "_vs_I", coef, REPS)
                    target = theory(spec, method, cv)[i]
                    source.require(abs(target - g["target"]) < 1e-9, group)
                    lo, hi = g["mc_percentiles"]
                    source.require(-68 < lo <= g["value"] <= hi < 52, group)
                    series.append((cv, g["value"], lo, hi))
                points[spec, method, i] = np.array(series).T
    return points


def crossings():
    cuts = {}
    for method, v in (("J", targets.AUG), ("P", targets.PAIR)):
        # Coordinatewise equalities, not bounds for matrix ordering.
        cuts[method] = targets.crossing_reference(v)[:2] * 100 / 12
        for i, cut in enumerate(cuts[method]):
            source.require(abs(theory("L0", method, cut)[i]) < 1e-10, "L0 crossover")
    source.require(np.all((0 < cuts["J"]) & (cuts["J"] < cuts["P"]) & (cuts["P"] < 50)), "cuts")
    return cuts


def shade(ax, cuts, i):
    left, right = (cuts[m][i] for m in ("J", "P"))
    ax.axvspan(left, right, color=SHADE, lw=0, zorder=0)
    ax.vlines([left, right], -68, 52, color="#83979D", ls=(0, (3, 3)), lw=.72, zorder=1)
    ax.text((left + right) / 2, -52, f"CV: {left:.1f}–{right:.1f}%",
            color="#254B56", ha="center", va="center", fontsize=9.7)


def panel(ax, points, lines, spec, i, legend):
    ax.set(xlim=(-3.1, 53.1), ylim=(-68, 52), yticks=np.arange(-60, 50, 20))
    ax.set_xticks([0, 12.5, 25, 37.5, 50], ["0", "12.5", "25", "37.5", "50"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE3E7", lw=.46)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set(color="#7D858F", linewidth=.65)
    ax.tick_params(color="#7D858F", length=3, width=.65, pad=4)
    legend["ref"] = ax.axhline(0, color=REFERENCE, lw=1.05)
    if spec == "L2":
        legend["shared"], = ax.plot(CV, lines[spec, "J"][:, i], color=SHARED, lw=1.5)

    for m, (color, style, marker) in STYLES.items():
        if spec == "L0":
            legend[m], = ax.plot(CV, lines[spec, m][:, i], color=color, ls=style, lw=1.55)
        x, y, lo, hi = points[spec, m, i]
        # Displace the overlapping L2 marks in physical points, not in data units.
        transform = ax.transData
        if spec == "L2":
            dx = -3.9 if m == "J" else 3.9
            transform += ScaledTranslation(dx / 72, 0, ax.figure.dpi_scale_trans)
        legend[m + "mc"] = ax.errorbar(
            x, y, yerr=[y - lo, hi - y], transform=transform, ls="none", color=color,
            marker=marker, ms=5.1 if m == "J" else 4.65,
            mec="white" if m == "J" else color, mew=.85 if m == "J" else 1.05,
            mfc=color if m == "J" else "white", capsize=3, elinewidth=1, zorder=4,
        )


def draw(which, points, lines, cuts, out):
    basic = which == "A"
    specs = ("L0",) if basic else ("L0", "L2")
    fig = Figure(figsize=(6.27, 4.15 if basic else 6.44))
    axes = fig.subplots(len(specs), 2, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.112, right=.99, top=.89 if basic else .931,
                        bottom=.283 if basic else .18, wspace=.12, hspace=.36)
    handles = {}
    for r, spec in enumerate(specs):
        for i, (coef, title) in enumerate(zip(source.COEFS, ("Additive", "Multiplicative"))):
            ax = axes[r, i]
            prefix = "abcd"[2 * r + i]
            if basic:
                name = rf"{title} coefficient $\{coef}$"
                shade(ax, cuts, i)
            else:
                model = r"basic propensity ($L_0$)" if not r else r"enriched propensity ($L_2$)"
                name = rf"$\{coef}$, {model}"
            ax.set_title(f"({prefix})  {name}", pad=9, fontsize=11.35)
            panel(ax, points, lines, spec, i, handles)

    center = .586 if basic else .555
    fig.text(.024, center, "Variance reduction vs. individual IPW (%)",
             ha="center", va="center", rotation=90)
    fig.text(.551, .16 if basic else .101, "Coefficient of variation of center baselines (%)",
             ha="center")
    handles["band"] = Patch(facecolor=SHADE, edgecolor="#9EB6BA", linewidth=.6)
    suffix = "" if basic else r" ($L_0$)"
    keys = [("J", "Pair AIPW theory" + suffix), ("Jmc", "Pair AIPW estimate"),
            ("P", "Pair IPW theory" + suffix), ("Pmc", "Pair IPW estimate"),
            ("ref", "Individual IPW"),
            ("band", "Gain for pair AIPW only") if basic else ("shared", r"Shared theory ($L_2$)")]
    fig.legend([handles[k] for k, _ in keys], [name for _, name in keys],
               loc="lower center", bbox_to_anchor=(.5, .004), ncols=3, fontsize=9.6,
               frameon=False, handlelength=2.2, handletextpad=.6, columnspacing=1.55,
               labelspacing=.63)
    fig.savefig(out / (FILES[which] + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(out / (FILES[which] + ".png"), dpi=300)


def render(out, pages, manifest_id, report_sha):
    points, cuts = extract(pages), crossings()
    curves = {(s, m): np.array([theory(s, m, x) for x in CV])
              for s in ("L0", "L2") for m in STYLES}
    source.require(np.array_equal(curves["L2", "J"], curves["L2", "P"]), "L2 tie")
    out.mkdir(parents=True, exist_ok=False)
    with mpl.rc_context({"pdf.fonttype": 42, "font.family": "STIXGeneral",
                         "mathtext.fontset": "stix", "font.size": 10.5}):
        for version in FILES:
            draw(version, points, curves, cuts, out)

    def file_hash(path):
        return sha256(Path(path).read_bytes()).hexdigest()

    info = {
        "g3_manifest": manifest_id, "g3_report_file_sha256": report_sha,
        "centers": N, "replications": REPS, "bootstrap_draws": 2000,
        "L0_crossover_cv_percent": {m: dict(zip(source.COEFS, x.tolist())) for m, x in cuts.items()},
        "code_sha256": {Path(f).name: file_hash(f) for f in (__file__, targets.__file__, source.__file__)},
        "files_sha256": {p.name: file_hash(p) for p in sorted(out.iterdir())},
    }
    (out / "sources.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
