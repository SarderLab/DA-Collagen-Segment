"""
Bootstrap distributions of Spearman rho with pathology, DA vs source-only collagen model, as violins.

  python rho_violins.py --features slide_features_da_vs_source_only.csv --out <dir> [--n-boot 5000]
  python rho_violins.py --out <dir> --plot-only      # redraw the figure from <dir>/rho_bootstrap_*.csv
  python rho_violins.py --out <dir> --plot-only --alternative greater   # one-sided (H1: rho DA > source-only)
  python rho_violins.py --out <dir> --plot-only --alternative both      # both p-values on each bracket (paper Fig. 7)

Input: the per-slide table written by source_only_vs_da.py (one row per T0 slide; *_da and *_src features,
ci = Banff ci, if_pct = pathologist IF%). Nothing else is read, so this runs anywhere (laptop or HiPerGator).

For each reference (ci, IF%) and feature, patients are resampled with replacement (the same resample for both
models, so the comparison is paired) and Spearman rho is recomputed for DA, source-only, and their difference.
Resamples in which the reference has one value only are skipped (same rule as source_only_vs_da.py).

Writes to --out:
  rho_bootstrap_draws.csv     every draw: reference, feature, draw, rho_DA, rho_source_only, rho_diff
  rho_bootstrap_summary.csv   point rho, Kendall tau-b, p, percentile 95% CI per model; diff CI and bootstrap p
  rho_violins[_one_sided|_both].png/.pdf/.tiff  one row per reference, one boxed panel per feature; style and colours of the
                              manuscript's Fig. 4 (source-only blue, domain adaptation orange, median line,
                              dotted quartiles; regular-weight text), bracket = paired bootstrap p of rho(DA) - rho(source-only)
Whole-tissue features: the cortex masks cover the whole tissue on the slides checked, so no cortex restriction.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402

# names used in the manuscript (M = the model's pixel-wise collagen probability map)
FEATURES = [("m_mean_iqr", "Collagen variability"),
            ("m_density", "Collagen density"),
            ("collagen_ratio", "Collagen ratio")]
REFS = [("ci", "Banff ci"), ("if_pct", "IF%")]
# plotting order and colours as in the manuscript's Fig. 4 (GraphPad): source-only first
MODELS = [("source_only", "Source Only", "#4040ff"), ("DA", "Domain Adaptation", "#ffa040")]
MEDIAN = "#ff2080"


def rho(x, y):
    return spearmanr(x, y)[0]


def bootstrap(a, b, y, n_boot, rng):
    n, out = len(y), []
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        if np.unique(y[i]).size < 2:
            continue
        ra, rb = rho(a[i], y[i]), rho(b[i], y[i])
        out.append((k, ra, rb, ra - rb))
    return np.array(out)


def fmt_p(p, label="p"):
    """italic p (mathtext); label "p" for the paper, "p-val" for slides"""
    lab = r"$p$" + label[1:]
    return f"{lab} < 0.001" if p < 0.001 else f"{lab} = {p:.3f}"


def compute(a):
    df = pd.read_csv(a.features)
    rng = np.random.default_rng(a.seed)
    draws, summ = [], []
    for ref, ref_lab in REFS:
        for f, f_lab in FEATURES:
            d = df.dropna(subset=[ref, f + "_da", f + "_src"])
            y, xa, xb = d[ref].to_numpy(float), d[f + "_da"].to_numpy(float), d[f + "_src"].to_numpy(float)
            bt = bootstrap(xa, xb, y, a.n_boot, rng)
            draws.append(pd.DataFrame({"reference": ref_lab, "feature": f_lab, "draw": bt[:, 0].astype(int),
                                       "rho_DA": bt[:, 1], "rho_source_only": bt[:, 2], "rho_diff": bt[:, 3]}))
            row = {"reference": ref_lab, "feature": f_lab, "n": len(d), "n_boot_used": len(bt)}
            for key, x, col in (("DA", xa, 1), ("source_only", xb, 2)):
                r, p = spearmanr(x, y)
                t, pt = kendalltau(x, y)  # tau-b (handles the many ties in ci / IF%)
                lo, hi = np.nanpercentile(bt[:, col], [2.5, 97.5])
                row.update({f"rho_{key}": r, f"p_{key}": p, f"rho_{key}_lo": lo, f"rho_{key}_hi": hi,
                            f"tau_b_{key}": t, f"p_tau_{key}": pt})
            dlo, dhi = np.nanpercentile(bt[:, 3], [2.5, 97.5])
            p_diff = min(1.0, 2 * min((bt[:, 3] <= 0).mean(), (bt[:, 3] >= 0).mean()))
            row.update({"rho_diff": row["rho_DA"] - row["rho_source_only"], "diff_lo": dlo, "diff_hi": dhi,
                        "p_diff_boot": p_diff, "p_diff_boot_greater": float((bt[:, 3] <= 0).mean()),
                        "frac_draws_DA_higher": float((bt[:, 3] > 0).mean())})
            summ.append(row)
    draws, summ = pd.concat(draws, ignore_index=True), pd.DataFrame(summ)
    draws.to_csv(a.out / "rho_bootstrap_draws.csv", index=False)
    summ.to_csv(a.out / "rho_bootstrap_summary.csv", index=False)
    return draws, summ


def violin(ax, v, pos, colour):
    body = ax.violinplot(v, [pos], widths=0.8, showextrema=False)["bodies"][0]
    body.set_facecolor(colour); body.set_edgecolor("black"); body.set_linewidth(1.0); body.set_alpha(1.0)
    # median (solid) and quartiles (dotted), clipped to the violin outline as in GraphPad
    path = body.get_paths()[0].vertices
    for q, style, col, lw in ((0.25, ":", "black", 0.9), (0.5, "-", MEDIAN, 1.3), (0.75, ":", "black", 0.9)):
        yq = np.quantile(v, q)
        xs = path[:, 0][np.abs(path[:, 1] - yq) < (v.max() - v.min()) / 200]
        half = (xs.max() - pos) if len(xs) else 0.2
        ax.hlines(yq, pos - half, pos + half, colors=col, linestyles=style, linewidth=lw, zorder=3)


def p_one_sided(dd):
    """H1: rho(DA) > rho(source-only); share of paired draws with no DA advantage."""
    return float((dd["rho_diff"] <= 0).mean())


def plot(draws, summ, out, n_boot, alternative="two-sided", p_label="p"):
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": "black", "axes.labelcolor": "black",
                         "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
                         "axes.linewidth": 1.0, "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
    fig, axes = plt.subplots(len(REFS), len(FEATURES), figsize=(6.5, 7.2), sharey=True,
                             gridspec_kw={"wspace": 0, "hspace": 0.62})
    lo_all = min(draws[["rho_DA", "rho_source_only"]].min())
    ylim = (np.floor(lo_all * 5) / 5 - 0.05, 1.0)
    for r, (_, ref_lab) in enumerate(REFS):
        for c, (_, f_lab) in enumerate(FEATURES):
            ax = axes[r, c]
            s = summ[(summ.reference == ref_lab) & (summ.feature == f_lab)].iloc[0]
            dd = draws[(draws.reference == ref_lab) & (draws.feature == f_lab)]
            tops = []
            for k, (key, _, colour) in enumerate(MODELS):
                v = dd[f"rho_{key}"].dropna().to_numpy()
                violin(ax, v, k, colour)
                tops.append(v.max())
            yb = max(tops) + 0.04
            ax.plot([0, 0, 1, 1], [yb - 0.02, yb, yb, yb - 0.02], color="black", lw=1.0)
            if alternative == "both":
                lab = (f"two-sided {fmt_p(s.p_diff_boot, p_label)}\n"
                       f"one-sided {fmt_p(p_one_sided(dd), p_label)}")
                ax.text(0.5, yb + 0.015, lab, ha="center", va="bottom", fontsize=7.5, linespacing=1.3)
            else:
                p = s.p_diff_boot if alternative == "two-sided" else p_one_sided(dd)
                ax.text(0.5, yb + 0.015, fmt_p(p, p_label), ha="center", va="bottom", fontsize=8.5)
            ax.text(0.5, ylim[0] + 0.05, f_lab, ha="center", va="bottom", fontsize=9)
            ax.axhline(0, color="black", lw=0.6, ls="--", zorder=0)
            ax.set_xlim(-0.7, 1.7)
            ax.set_ylim(*ylim)
            ax.set_xticks([0, 1], [lab for _, lab, _ in MODELS], rotation=40, ha="right", rotation_mode="anchor",
                          fontsize=8.5)
            ax.tick_params(axis="x", length=3)
            if c == 0:
                ax.set_ylabel(rf"Spearman $\rho$ with {ref_lab}")
            else:
                ax.tick_params(axis="y", length=0)
        n = int(summ.loc[summ.reference == ref_lab, "n"].iloc[0])
        axes[r, 0].set_title(f"({'ab'[r]}) {ref_lab}, n = {n} patients", loc="left", fontsize=10, x=0.0)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.955, bottom=0.135)
    stem = "rho_violins" + {"two-sided": "", "greater": "_one_sided", "both": "_both"}[alternative] + ("" if p_label == "p" else "_slides")
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"{stem}.{ext}", dpi=600 if ext == "tiff" else 300,
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--alternative", choices=["two-sided", "greater", "both"], default="two-sided",
                    help="p in the brackets: two-sided, one-sided (H1 rho(DA) > rho(source-only)), or both")
    ap.add_argument("--p-label", default="p", help='bracket label, e.g. "p-val" for slides (files get _slides)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        draws = pd.read_csv(a.out / "rho_bootstrap_draws.csv")
        summ = pd.read_csv(a.out / "rho_bootstrap_summary.csv")
    else:
        if a.features is None:
            ap.error("--features is required unless --plot-only")
        draws, summ = compute(a)
    plot(draws, summ, a.out, a.n_boot, a.alternative, a.p_label)
    pd.set_option("display.width", 220)
    cols = ["reference", "feature", "n", "rho_DA", "rho_DA_lo", "rho_DA_hi", "rho_source_only",
            "rho_source_only_lo", "rho_source_only_hi", "rho_diff", "diff_lo", "diff_hi", "p_diff_boot"]
    print(summ[cols].round(3).to_string(index=False))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
