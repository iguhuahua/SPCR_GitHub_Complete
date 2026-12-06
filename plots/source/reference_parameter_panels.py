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
METHODS=fs.METHODS
METHOD_LABELS=fs.METHOD_LABELS
METHOD_SHORT=fs.METHOD_LABELS
COLORS=fs.METHOD_COLORS
analysis=SimpleNamespace(as_float=lambda x:float(x))
def style_axis(ax,grid_axis='y'):fs.finish_axis(ax,grid_axis)
def subset(rows: Sequence[Dict], topology: str, method: str) -> List[Dict]:
    return [
        row
        for row in rows
        if row.get("topology") == topology and row.get("method") == method
    ]

def plot_heatmap(rows: Sequence[Dict], ax: plt.Axes) -> None:
    metrics = (
        ("r0_relative_rmse", r"$r_0$ relative RMSE"),
        ("B_relative_error", r"$B$ relative error"),
        ("theta2_full_nrmse", "Second-order coefficient NRMSE"),
        ("theta3_full_nrmse", "Third-order coefficient NRMSE"),
    )
    columns = [(topology, method) for topology in TOPOLOGIES for method in METHODS]
    matrix = np.full((len(metrics), len(columns)), np.nan)
    for column, (topology, method) in enumerate(columns):
        method_rows = subset(rows, topology, method)
        for metric_index, (metric, _) in enumerate(metrics):
            values = finite(analysis.as_float(row.get(metric)) for row in method_rows)
            if values.size:
                matrix[metric_index, column] = float(np.mean(values))

    positive = matrix[np.isfinite(matrix) & (matrix > 0)]
    vmin = max(float(np.min(positive)) * 0.8, 1e-5)
    vmax = float(np.max(positive)) * 1.05
    image=ax.pcolormesh(np.arange(len(columns)+1)-.5,np.arange(len(metrics)+1)-.5,np.maximum(matrix,vmin),cmap='viridis',norm=LogNorm(vmin=vmin,vmax=vmax),rasterized=False)
    ax.set_ylim(len(metrics)-.5,-.5)
    ax.set_xticks(np.arange(len(columns)))
    ax.set_xticklabels(
        [f"{topology}-{METHOD_SHORT[method]}" for topology, method in columns],
        rotation=45,
        ha="right",
        fontsize=9,
    )
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels([label for _, label in metrics], fontsize=10)
    ax.set_xlabel("Topology and method")
    ax.set_title("Parameter-recovery error across methods")
    for row_index in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row_index, column]
            if not math.isfinite(value):
                continue
            normalized = (math.log(max(value, vmin)) - math.log(vmin)) / max(
                math.log(vmax) - math.log(vmin), 1e-12
            )
            color = "white" if normalized < 0.48 else "#111111"
            value_label = f"{value:.1e}" if value < 1e-3 else f"{value:.3f}"
            ax.text(
                column,
                row_index,
                value_label,
                ha="center",
                va="center",
                fontsize=7.3,
                color=color,
            )
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.solids.set_rasterized(False)
    colorbar.set_label("Mean error (log scale)", fontsize=10, fontweight="bold")
    colorbar.ax.tick_params(labelsize=9, direction="in")

def plot_r0_before_after(rows: Sequence[Dict], ax: plt.Axes) -> None:
    x = np.arange(len(TOPOLOGIES))
    for topology_index, topology in enumerate(TOPOLOGIES):
        method_rows = subset(rows, topology, "Closed-loop")
        for row in method_rows:
            initial = analysis.as_float(row.get("r0_relative_rmse_mf"))
            final = analysis.as_float(row.get("r0_relative_rmse"))
            if not (math.isfinite(initial) and math.isfinite(final)):
                continue
            ax.plot(
                [topology_index - 0.16, topology_index + 0.16],
                [initial, final],
                color="#8A8A8A",
                linewidth=0.7,
                alpha=0.55,
                zorder=1,
            )
            ax.scatter(
                [topology_index - 0.16, topology_index + 0.16],
                [initial, final],
                s=23,
                color=["#A8A8A8", COLORS["Closed-loop"]],
                edgecolors="white",
                linewidths=0.4,
                zorder=2,
            )

    initial_means, initial_ci, final_means, final_ci = [], [], [], []
    for topology in TOPOLOGIES:
        method_rows = subset(rows, topology, "Closed-loop")
        mean, ci = mean_ci(
            analysis.as_float(row.get("r0_relative_rmse_mf")) for row in method_rows
        )
        initial_means.append(mean)
        initial_ci.append(ci)
        mean, ci = mean_ci(
            analysis.as_float(row.get("r0_relative_rmse")) for row in method_rows
        )
        final_means.append(mean)
        final_ci.append(ci)
    ax.errorbar(
        x - 0.16,
        initial_means,
        yerr=initial_ci,
        fmt="o",
        color="#666666",
        markerfacecolor="#B0B0B0",
        markeredgecolor="#333333",
        markersize=5,
        capsize=2,
        label="Mean-field initialization",
        zorder=4,
    )
    ax.errorbar(
        x + 0.16,
        final_means,
        yerr=final_ci,
        fmt="D",
        color=COLORS["Closed-loop"],
        markerfacecolor=COLORS["Closed-loop"],
        markeredgecolor="#222222",
        markersize=5,
        capsize=2,
        label=f"{fs.PROPOSED} final refit",
        zorder=4,
    )
    ax.set_xticks(x, TOPOLOGIES)
    ax.set_xlabel("Topology")
    ax.set_ylabel(r"$r_0$ relative RMSE")
    ax.set_title(r"$r_0$ recovery before and after correction")
    ax.legend(frameon=True, loc="upper right")
    style_axis(ax)

def plot_error_f1(rows: Sequence[Dict], ax: plt.Axes) -> None:
    for method in METHODS:
        for topology in TOPOLOGIES:
            method_rows = subset(rows, topology, method)
            x_values = np.asarray(
                [analysis.as_float(row.get("theta3_full_nrmse")) for row in method_rows]
            )
            y_values = np.asarray(
                [analysis.as_float(row.get("f1_3")) for row in method_rows]
            )
            valid = np.isfinite(x_values) & np.isfinite(y_values)
            if not np.any(valid):
                continue
            edge = "#111111" if method == "Closed-loop" else "white"
            linewidth = 0.8 if method == "Closed-loop" else 0.4
            ax.scatter(
                x_values[valid],
                y_values[valid],
                s=38,
                alpha=0.76,
                color=COLORS[method],
                marker=TOPOLOGY_MARKERS[topology],
                edgecolors=edge,
                linewidths=linewidth,
            )
    ax.set_xlabel("Full-space third-order coefficient NRMSE")
    ax.set_ylabel(r"$F_1^{(3)}$")
    ax.set_title("Coefficient error versus topology recovery")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.04)
    style_axis(ax, grid_axis="both")
    method_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            color=COLORS[method],
            markerfacecolor=COLORS[method],
            markeredgecolor="#111111" if method == "Closed-loop" else "white",
            markersize=5.5,
            label=METHOD_LABELS[method],
        )
        for method in METHODS
    ]
    topology_handles = [
        Line2D(
            [0],
            [0],
            marker=TOPOLOGY_MARKERS[topology],
            linestyle="none",
            color="#555555",
            markerfacecolor="#999999",
            markersize=5.3,
            label=topology,
        )
        for topology in TOPOLOGIES
    ]
    ax.legend(
        handles=method_handles + topology_handles,
        frameon=True,
        ncol=2,
        loc="lower left",
        columnspacing=0.9,
        handletextpad=0.35,
    )