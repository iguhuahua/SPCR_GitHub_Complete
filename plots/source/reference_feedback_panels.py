from __future__ import annotations
import math
from typing import *
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator
from scipy.stats import t
import original_figure_style as fs
TOPOLOGIES=fs.TOPOLOGIES
TOPOLOGY_MARKERS=fs.TOPOLOGY_MARKERS
def finite(values):
 a=np.array(list(values),dtype=float);return a[np.isfinite(a)]
def mean_ci(values):
 a=finite(values);return float(a.mean()),float(a.std(ddof=1))
FULL='Full-closed-loop'
OFF='Without-structure-feedback'
SEEDS=tuple(range(2026,2036))
VARIANTS=(FULL,OFF)
COLORS={FULL:'#ff7f0e',OFF:'#2ca02c'}
LABELS={FULL:'SPCR',OFF:'w/o struct. feedback'}
SHORT_LABELS=LABELS
def select(rows,topology,variant):return [r for r in rows if r['topology']==topology and r['method']==variant]
def style_axis(ax,grid='y'):fs.finish_axis(ax,grid)
def plot_precision_recall(
    rows: Sequence[Dict[str, str]], ax: plt.Axes, variants: Sequence[str] = VARIANTS,
) -> None:
    for topology in TOPOLOGIES:
        for variant in variants:
            subset = select(rows, topology, variant)
            precision = finite(row.get("precision_3") for row in subset)
            recall = finite(row.get("recall_3") for row in subset)
            if not precision.size or not recall.size:
                continue
            p_mean, p_ci = mean_ci(precision)
            r_mean, r_ci = mean_ci(recall)
            ax.errorbar(
                r_mean,
                p_mean,
                xerr=r_ci,
                yerr=p_ci,
                fmt=TOPOLOGY_MARKERS[topology],
                markersize=6 if variant == "Full-closed-loop" else 5,
                color=COLORS[variant],
                markerfacecolor=COLORS[variant] if variant == "Full-closed-loop" else "white",
                markeredgecolor=COLORS[variant],
                markeredgewidth=1.0,
                capsize=2,
                alpha=0.95,
                label=f"{topology}, {SHORT_LABELS[variant]}",
            )
    ax.set_xlim(0, 1.025)
    ax.set_ylim(0.30, max(1.025, ax.dataLim.ymax + 0.015))
    ax.set_xlabel(r"Recall$^{(3)}$")
    ax.set_ylabel(r"Precision$^{(3)}$")
    ax.set_title("Precision-recall balance")
    style_axis(ax, grid="both")
    variant_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="", color=COLORS[variant],
            markerfacecolor=COLORS[variant] if variant == "Full-closed-loop" else "white",
            markeredgecolor=COLORS[variant], markersize=5.5, label=LABELS[variant]
        )
        for variant in variants
    ]
    topology_handles = [
        Line2D(
            [0], [0], marker=TOPOLOGY_MARKERS[topology], linestyle="",
            color="#555555", markerfacecolor="#999999", markersize=5.3, label=topology
        )
        for topology in TOPOLOGIES
    ]
    ax.legend(
        handles=variant_handles + topology_handles,
        frameon=True,
        fontsize=8.5,
        ncol=2,
        loc="lower left",
        columnspacing=0.8,
        handletextpad=0.3,
    )

def plot_paired_changes(ax, trials, effects):
    jitter = np.linspace(-0.064, 0.064, len(SEEDS))
    for metric, label, color, marker, offset in (
        ("precision_3", "Precision", "#1f77b4", "o", -0.16),
        ("recall_3", "Recall", "#ff7f0e", "s", 0.16),
    ):
        for index, topology in enumerate(TOPOLOGIES):
            column = index + offset
            differences = [
                100 * (float(trials[topology, seed, FULL][metric])
                       - float(trials[topology, seed, OFF][metric]))
                for seed in SEEDS
            ]
            row = effects[topology, metric]
            mean, low, high = [100 * float(row[key]) for key in ("mean_gain", "ci_low", "ci_high")]
            np.testing.assert_allclose(mean, np.mean(differences), atol=1e-9, rtol=0)
            ax.scatter(
                column + jitter, differences, color=color, marker=marker, s=16,
                alpha=0.32, linewidths=0, zorder=2.5,
            )
            ax.errorbar(
                column, mean, yerr=[[mean - low], [high - mean]],
                fmt=marker, color=color, markersize=6, capsize=3,
                linewidth=1.35, zorder=4, label=label if index == 0 else None,
            )
    ax.axhline(0, color="#555555", linewidth=0.9, zorder=2)
    ax.set_xticks(range(len(TOPOLOGIES)), TOPOLOGIES)
    ax.set_xlim(-0.5, len(TOPOLOGIES) - 0.5)
    low, high = ax.dataLim.ymin, ax.dataLim.ymax
    span = high - low
    ax.set_ylim(low - 0.07 * span, high + 0.18 * span)
    ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.set_xlabel("Topology")
    ax.set_ylabel("Paired change (percentage points)")
    ax.legend(loc="upper center", ncol=2)
    fs.finish_axis(ax)

def plot_absolute_structure_feedback(ax, rows):
    plot_precision_recall(rows, ax, (FULL, OFF))
    ax.set_xlim(ax.dataLim.xmin - 0.020, 1.025)
    ax.set_ylim(ax.dataLim.ymin - 0.045, max(1.015, ax.dataLim.ymax + 0.011))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))