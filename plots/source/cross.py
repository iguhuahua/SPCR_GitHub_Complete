"""TNSE main Figure 6: cross-topology reconstruction at M=600.

Same data and panels as plot_figure5_cross_topology_svg.py, drawn in the
shared matplotlib style. Bars show mean +/- sample standard deviation (ten seeds).
"""

from __future__ import annotations

import math
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

import figure_style as fs


ROOT = Path(os.environ['SPCR_PLOT_OUTPUT'])
DATA_DIR = Path(os.environ["SPCR_PLOT_TABLES"])
OUTPUT_STEM = ROOT / "figures/cross_topology"

TOPOLOGIES = ("ER", "BA", "WS", "HIGH_SCHOOL_3", "KARATE")
TOPOLOGY_LABELS = {
    "ER": "ER",
    "BA": "BA",
    "WS": "WS",
    "HIGH_SCHOOL_3": "High School",
    "KARATE": "Karate",
}
SEMIREAL = ("HIGH_SCHOOL_3", "KARATE")


def sample_sd(values: pd.Series) -> float:
    data = values.dropna().to_numpy(dtype=float)
    if data.size < 2:
        return 0.0
    return float(np.std(data, ddof=1))


def method_legend(ax, **kwargs) -> None:
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=fs.METHOD_COLORS[m], alpha=fs.BAR_ALPHA, label=fs.METHOD_LABELS[m])
        for m in fs.METHODS
    ]
    ax.legend(handles=handles, **kwargs)


def grouped_bars(ax, df, value_fn, topologies, ylim):
    x = np.arange(len(topologies))
    width = 0.2
    for j, method in enumerate(fs.METHODS):
        means, errors = [], []
        for topology in topologies:
            values = value_fn(df[(df.topology == topology) & (df.method == method)])
            means.append(values.mean())
            errors.append(sample_sd(values))
        positions = x + (j - 1.5) * width
        ax.bar(positions, means, width, color=fs.METHOD_COLORS[method], alpha=fs.BAR_ALPHA,
               edgecolor="none", zorder=2)
        ax.errorbar(positions, means, yerr=errors, fmt="none", zorder=3,
                    **{**fs.ERROR_KW, "capsize": 3, "elinewidth": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels([TOPOLOGY_LABELS[t] for t in topologies], fontsize=10, fontweight="bold")
    ax.set_ylim(*ylim)


def main() -> None:
    fs.apply_style()
    df = pd.read_csv(DATA_DIR / "cross_topology_replicates.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    ax = axes[0, 0]
    grouped_bars(ax, df, lambda d: d.f1_3, TOPOLOGIES, (0, 1.18))
    ax.set_ylabel(r"$F_1^{(3)}$")
    ax.set_title("(a) Third-order $F_1$ across topologies")
    method_legend(ax, ncol=4, loc="upper center")
    fs.finish_axis(ax)

    ax = axes[0, 1]
    for topology in TOPOLOGIES:
        for method in fs.METHODS:
            sub = df[(df.topology == topology) & (df.method == method)]
            ax.scatter(sub.recall_3.mean(), sub.precision_3.mean(), s=80,
                       marker=fs.TOPOLOGY_MARKERS[topology], color=fs.METHOD_COLORS[method],
                       edgecolors="#333333", linewidths=0.8, zorder=3)
    topo_handles = [
        Line2D([0], [0], marker=fs.TOPOLOGY_MARKERS[t], linestyle="none", markersize=8,
               color="#bbbbbb", markeredgecolor="#333333", label=TOPOLOGY_LABELS[t])
        for t in TOPOLOGIES
    ]
    method_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=8, color=fs.METHOD_COLORS[m],
               markeredgecolor="#333333", label=fs.METHOD_LABELS[m])
        for m in fs.METHODS
    ]
    ax.legend(handles=method_handles + topo_handles, ncol=2, loc="center", bbox_to_anchor=(0.6, 0.45))
    ax.set_xlim(0.25, 1.03)
    ax.set_ylim(0.25, 1.03)
    ax.set_xlabel(r"Recall$^{(3)}$")
    ax.set_ylabel(r"Precision$^{(3)}$")
    ax.set_title("(b) Precision-recall operating points")
    fs.finish_axis(ax, "both")

    ax = axes[1, 0]
    grouped_bars(ax, df, lambda d: (d.TP_3 + d.FP_3) / d.triplets, TOPOLOGIES, (0, 3.3))
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=1.2, zorder=1)
    ax.set_ylabel(r"$|\hat{E}_3| \,/\, |E_3|$")
    ax.set_title("(c) Recovered third-order support relative to truth")
    method_legend(ax, ncol=4, loc="upper center")
    fs.finish_axis(ax)

    ax = axes[1, 1]
    metric_specs = (("f1_3", "o", r"$F_1^{(3)}$"), ("precision_3", "s", r"Precision$^{(3)}$"),
                    ("recall_3", "^", r"Recall$^{(3)}$"))
    for i, topology in enumerate(SEMIREAL):
        for j, method in enumerate(fs.METHODS):
            sub = df[(df.topology == topology) & (df.method == method)]
            center = i + (j - 1.5) * 0.2
            for k, (metric, marker, _) in enumerate(metric_specs):
                ax.errorbar(center + (k - 1) * 0.05, sub[metric].mean(), yerr=sample_sd(sub[metric]),
                            fmt=marker, markersize=7, color=fs.METHOD_COLORS[method],
                            markeredgecolor="#333333", markeredgewidth=0.7,
                            ecolor="#333333", elinewidth=1.0, capsize=2, zorder=3)
    ax.axvline(0.5, color="#999999", linewidth=1.0, linestyle=":")
    metric_handles = [
        Line2D([0], [0], marker=marker, linestyle="none", markersize=7, color="#bbbbbb",
               markeredgecolor="#333333", label=label)
        for _, marker, label in metric_specs
    ]
    ax.legend(handles=method_handles + metric_handles, ncol=2, loc="lower right")
    ax.set_xticks(range(len(SEMIREAL)))
    ax.set_xticklabels([TOPOLOGY_LABELS[t] for t in SEMIREAL], fontsize=10, fontweight="bold")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("(d) Semi-real network performance")
    fs.finish_axis(ax)

    fig.subplots_adjust(wspace=0.22, hspace=0.3)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT_STEM.with_suffix(f".{suffix}"))
    plt.close(fig)
    print(OUTPUT_STEM.with_suffix(".png"))


if __name__ == "__main__":
    main()
