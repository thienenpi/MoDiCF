#!/usr/bin/env python3
"""Draw the paper's result figures from the per-seed training logs.

Each run is scored at its best-test-Recall@20 epoch, as in aggregate_seeds.py,
so every number plotted here equals the corresponding table entry. M0 (MoDiCF)
has no per-seed logs: it is drawn from the mean and standard deviation that the
MoDiCF paper reports.

Usage:
    python scripts/plot_paper_figures.py [--out latex/figures]

Figures written (vector PDF, text set with the paper's fonts):
    fig_absolute.pdf        Recall@20 and NDCG@20 of every multimodal method
    fig_seeds.pdf           per-seed Recall@20 of M1, M2 and RAID-CF on each dataset
    fig_synergy.pdf         relative Recall@20 gain over M0: M1, M2, their sum, RAID-CF
"""
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aggregate_seeds import PAT, parse_floats  # noqa: E402

# ---------------------------------------------------------------- data sources
# Log locations whose aggregates reproduce Tables 2-5 of the paper.
SOURCES = {
    "M1": "latex/logs/gmddc-{d}-k10-b0.3-seed*.out",
    "M2": "backup/run2/logs/deconf-group-{d}-l1.0-k10-seed*.out",
    "RAID-CF": "backup/runfull1/logs/raid-cf-raid-cf-{d}-l1.0-gk10-k10-b0.3-seed*.out",
}

DATASETS = [("baby", "Baby"), ("tiktok", "Tiktok"), ("allrecipes", "Allrecipes")]

# M0 Recall@20 as reported by MoDiCF (percent): mean, standard deviation.
M0_R20 = {"baby": (8.76, 0.21), "tiktok": (9.29, 0.54), "allrecipes": (3.65, 0.28)}

# Mean Recall@20 of the ablation table, used for the relative gains so that the
# figure states the same numbers as the text of Section 6.3.
TABLE_R20 = {
    "baby": {"M1": 9.08, "M2": 8.80, "RAID-CF": 8.68},
    "tiktok": {"M1": 9.85, "M2": 10.19, "RAID-CF": 10.28},
    "allrecipes": {"M1": 3.66, "M2": 3.76, "RAID-CF": 3.58},
}

# Seed-paired bootstrap 95% intervals for delta, from Section 6.3 of the paper.
DELTA_CI = {"baby": (-8.8, -1.9), "tiktok": (-10.4, 0.4), "allrecipes": (-14.4, 3.3)}

# --------------------------------------------------------------------- styling
# Slots 1-3 of the reference categorical palette, in their validated order;
# marker shapes repeat the identity for grayscale print.
COLOR = {"M1": "#257de0", "M2": "#f47230", "RAID-CF": "#00b894"}
MARKER = {"M1": "o", "M2": "s", "RAID-CF": "D"}
REF_GRAY = "#9c9c9c"
TEXT = "#1f1f1f"
GRID = "#e3e3e3"


def set_style():
    """Match the ACM sigconf body: Linux Libertine text at 8pt, thin axes."""
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{libertine}\usepackage[libertine]{newtxmath}",
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": "#8a8a8a",
        "axes.linewidth": 0.6,
        "axes.labelcolor": TEXT,
        "xtick.color": "#5a5a5a",
        "ytick.color": "#5a5a5a",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


# ------------------------------------------------------------------- log parsing
def best_epoch_metrics(path):
    """Recall and NDCG (percent, at K=10 and K=20) of the best-Recall@20 epoch.

    Some logs contain runs of NUL bytes from an interrupted copy; they are
    dropped before parsing so the surviving test lines are still read.
    """
    with open(path, errors="ignore") as f:
        text = f.read().replace("\x00", "")
    best, best_r20 = None, -1.0
    for line in text.splitlines():
        m = PAT.search(line)
        if not m:
            continue
        recall, ndcg = parse_floats(m.group(1)), parse_floats(m.group(4))
        if recall[2] > best_r20:
            best_r20 = recall[2]
            best = {"R@10": recall[1] * 100, "R@20": recall[2] * 100,
                    "N@10": ndcg[1] * 100, "N@20": ndcg[2] * 100}
    if best is None:
        raise ValueError(f"no test lines in {path}")
    return best


def per_seed(pattern, metric="R@20"):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return np.array([best_epoch_metrics(p)[metric] for p in paths])


def load_all():
    return {d: {name: per_seed(pat.format(d=d)) for name, pat in SOURCES.items()}
            for d, _ in DATASETS}


# --------------------------------------------------------------------- figures
def fig_seeds(data, out):
    """One panel per dataset: each seed as a dot, mean +/- std as a bar, M0 as a band."""
    names = list(SOURCES)
    fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.6))
    rng = np.random.default_rng(0)
    for ax, (d, title) in zip(axes, DATASETS):
        mu, sd = M0_R20[d]
        ax.axhspan(mu - sd, mu + sd, color=REF_GRAY, alpha=0.18, lw=0)
        ax.axhline(mu, color=REF_GRAY, lw=0.9, ls=(0, (3, 2)))
        for x, name in enumerate(names):
            v = data[d][name]
            jitter = rng.uniform(-0.13, 0.13, len(v))
            ax.scatter(x + jitter, v, s=9, marker=MARKER[name], color=COLOR[name],
                       alpha=0.55, lw=0.4, edgecolor="white", zorder=3)
            ax.errorbar(x + 0.3, v.mean(), yerr=v.std(ddof=1), fmt=MARKER[name],
                        ms=3.6, color=COLOR[name], mec=TEXT, mew=0.4,
                        elinewidth=1.0, capsize=1.8, capthick=0.8, zorder=4)
        ax.set_xlabel(title, labelpad=2)
        ax.set_xticks([])
        ax.set_xlim(-0.45, len(names) - 0.25)
        ax.margins(y=0.12)
    axes[0].set_ylabel(r"Recall@20 (\%)")
    handles = [plt.Line2D([], [], ls="none", marker=MARKER[n], color=COLOR[n], ms=4,
                          mec=TEXT, mew=0.4) for n in names]
    handles.append((plt.Rectangle((0, 0), 1, 1, color=REF_GRAY, alpha=0.18, lw=0),
                    plt.Line2D([], [], color=REF_GRAY, lw=0.9, ls=(0, (3, 2)))))
    fig.legend(handles, names + [r"M0 (mean $\pm$ std)"], ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.04), handlelength=1.4, columnspacing=0.9,
               handletextpad=0.3)
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(out, "fig_seeds.pdf"))
    plt.close(fig)


# Recall@20 and NDCG@20 (percent), mean and std: multimodal baselines from
# Table 2 (reported by MoDiCF), our variants from Tables 2 and 3.
ACCURACY = {
    "baby": {
        "FREEDOM": (7.51, 0.94, 3.15, 0.40), "MCLN": (7.94, 0.14, 3.22, 0.04),
        "CI$^2$MG": (8.29, 0.64, 3.58, 0.28), "MoDiCF": (8.76, 0.21, 3.78, 0.10),
        "M1": (9.08, 0.12, 3.92, 0.06), "M2": (8.80, 0.12, 3.78, 0.08),
        "RAID-CF": (8.68, 0.35, 3.77, 0.12)},
    "tiktok": {
        "FREEDOM": (7.48, 0.37, 3.13, 0.22), "MCLN": (7.25, 0.92, 2.89, 0.36),
        "CI$^2$MG": (7.74, 0.28, 3.38, 0.19), "MoDiCF": (9.29, 0.54, 3.99, 0.30),
        "M1": (9.85, 0.74, 4.05, 0.75), "M2": (10.19, 0.32, 4.38, 0.25),
        "RAID-CF": (10.28, 0.22, 4.42, 0.14)},
    "allrecipes": {
        "FREEDOM": (2.01, 0.34, 0.77, 0.12), "MCLN": (2.64, 0.63, 1.07, 0.24),
        "CI$^2$MG": (3.23, 0.46, 1.21, 0.19), "MoDiCF": (3.65, 0.28, 1.50, 0.18),
        "M1": (3.66, 0.14, 1.65, 0.10), "M2": (3.76, 0.39, 1.67, 0.08),
        "RAID-CF": (3.58, 0.28, 1.59, 0.08)},
}
ROW_LABEL = {"M1": "M1 (retrieval)", "M2": "M2 (counterfactual)", "RAID-CF": "RAID-CF"}


def fig_absolute(out):
    """Recall@20 (top row) and NDCG@20 (bottom row) of every multimodal method."""
    methods = ["FREEDOM", "MCLN", "CI$^2$MG", "MoDiCF", "M1", "M2", "RAID-CF"]
    n_base = 4
    fig, axes = plt.subplots(2, 3, figsize=(3.33, 2.75), sharey=True)
    y = np.arange(len(methods))[::-1]
    for row, (idx, metric) in enumerate(((0, "Recall@20"), (2, "NDCG@20"))):
        for col, (d, title) in enumerate(DATASETS):
            ax = axes[row, col]
            ax.axhspan(len(methods) - n_base - 0.5, len(methods) - 0.5,
                       color="#f4f4f4", lw=0, zorder=0)
            for yi, name in zip(y, methods):
                val, sd = ACCURACY[d][name][idx], ACCURACY[d][name][idx + 1]
                col_ = COLOR.get(name, "#8a8a8a")
                ax.errorbar(val, yi, xerr=sd, fmt=MARKER.get(name, "o"), ms=3.4,
                            mfc=col_, mec=col_ if name not in COLOR else TEXT,
                            mew=0.4, ecolor=col_, elinewidth=0.8, capsize=0, zorder=3)
            ax.grid(axis="x", color=GRID, lw=0.5)
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            if row == 0:
                ax.set_title(title, pad=3)
        axes[row, 2].text(1.06, 0.5, metric + r" (\%)", transform=axes[row, 2].transAxes,
                          rotation=270, ha="left", va="center", fontsize=7)
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels([ROW_LABEL.get(m, m) for m in methods])
    for ax in axes.flat:
        ax.set_ylim(-0.6, len(methods) - 0.4)
    fig.tight_layout(w_pad=0.4, h_pad=0.6)
    fig.savefig(os.path.join(out, "fig_absolute.pdf"))
    plt.close(fig)


def gains(data):
    """Relative Recall@20 gain over M0's reported mean, in percent (table means)."""
    res = {}
    for d, _ in DATASETS:
        m0 = M0_R20[d][0]
        g = {name: (TABLE_R20[d][name] / m0 - 1) * 100 for name in SOURCES}
        g["sum"] = g["M1"] + g["M2"]
        g["delta"] = g["RAID-CF"] - g["sum"]
        res[d] = g
    return res


def fig_synergy(data, out):
    """Grouped bars per dataset: M1, M2, their sum (expected if additive), RAID-CF."""
    g = gains(data)
    fig, ax = plt.subplots(figsize=(3.33, 1.75))
    width, gap = 0.19, 0.025
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * (width + gap)
    for i, (d, title) in enumerate(DATASETS):
        bars = [("M1", g[d]["M1"]), ("M2", g[d]["M2"]),
                ("sum", g[d]["sum"]), ("RAID-CF", g[d]["RAID-CF"])]
        for off, (name, val) in zip(offsets, bars):
            if name == "sum":
                ax.bar(i + off, val, width, facecolor="white", edgecolor="#6f6f6f",
                       lw=0.7, hatch="////", zorder=3)
            else:
                ax.bar(i + off, val, width, color=COLOR[name], lw=0, zorder=3)
        lo, hi = DELTA_CI[d]
        top = max(0.0, *(v for _, v in bars))
        ax.text(i, top + 1.0,
                rf"$\delta={g[d]['delta']:.1f}$" + "\n" + rf"$[{lo:.1f},\,{hi:.1f}]$",
                ha="center", va="bottom", fontsize=6.3, color=TEXT, linespacing=1.1)
    ax.axhline(0, color="#8a8a8a", lw=0.6)
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([t for _, t in DATASETS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(r"Recall@20 gain over M0 (\%)")
    ax.set_ylim(-4, 22)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR["M1"]),
               plt.Rectangle((0, 0), 1, 1, color=COLOR["M2"]),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#6f6f6f",
                             hatch="////", lw=0.7),
               plt.Rectangle((0, 0), 1, 1, color=COLOR["RAID-CF"])]
    ax.legend(handles, ["M1", "M2", "M1 + M2", "RAID-CF"], ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.2), handlelength=1.2, columnspacing=1.0,
              handletextpad=0.4)
    fig.savefig(os.path.join(out, "fig_synergy.pdf"))
    plt.close(fig)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="latex/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_style()

    data = load_all()
    for d, title in DATASETS:
        line = "  ".join(f"{n}={v.mean():.2f}±{v.std(ddof=1):.2f} (n={len(v)})"
                         for n, v in data[d].items())
        print(f"{title:<11} R@20  {line}")
    fig_absolute(args.out)
    fig_seeds(data, args.out)
    g = fig_synergy(data, args.out)
    for d, title in DATASETS:
        print(f"{title:<11} gain  M1={g[d]['M1']:+.1f}  M2={g[d]['M2']:+.1f}  "
              f"RAID-CF={g[d]['RAID-CF']:+.1f}  delta={g[d]['delta']:+.1f}")
    print(f"wrote 3 figures to {args.out}")


if __name__ == "__main__":
    main()
