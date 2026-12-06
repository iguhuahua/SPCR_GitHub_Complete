from pathlib import Path
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figure_style as fs
ROOT=Path(os.environ['SPCR_PLOT_OUTPUT'])
TOPOLOGIES=('ER','BA','WS')
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(fig,stem):
    for ext in ('pdf','svg','png'):fig.savefig(ROOT/'figures'/f'{stem}.{ext}',bbox_inches=None)
    plt.close(fig)

def build_figure_s3():
    rows = read_csv(Path(os.environ["SPCR_PLOT_TABLES"]) / "coverage_summary.csv")
    colors = {"ER": "#1F4E79", "BA": "#E76F51", "WS": "#2A9D8F"}
    fractions = np.asarray((0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90))
    fs.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8))

    def draw(ax, metric, ylabel, linestyle="-"):
        for topology in TOPOLOGIES:
            subset = sorted((r for r in rows if r["topology"] == topology),
                            key=lambda r: float(r["perturbation_fraction"]))
            mean = np.asarray([float(r[f"{metric}_mean"]) for r in subset])
            ci = np.asarray([float(r[f"{metric}_std"]) for r in subset])
            ax.errorbar(fractions, mean, yerr=ci, marker="o", markersize=4.8,
                        linewidth=1.8, linestyle=linestyle, capsize=2.2,
                        color=colors[topology], label=topology)
        ax.set_xticks(fractions)
        ax.set_xlim(0.27, 0.93)
        ax.set_xlabel("Perturbation coverage fraction")
        ax.set_ylabel(ylabel)
        fs.finish_axis(ax)

    draw(axes[0], "f1_3", r"$F_1^{(3)}$")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("(a) Third-order recovery", fontweight="bold")

    draw(axes[1], "precision_3", r"Precision$^{(3)}$")
    for topology in TOPOLOGIES:
        subset = sorted((r for r in rows if r["topology"] == topology),
                        key=lambda r: float(r["perturbation_fraction"]))
        axes[1].errorbar(
            fractions,
            [float(r["recall_3_mean"]) for r in subset],
            yerr=[float(r["recall_3_std"]) for r in subset],
            marker="o", markersize=4.8, linewidth=1.8, linestyle="--",
            capsize=2.2, color=colors[topology],
        )
    axes[1].set_ylabel(r"Precision$^{(3)}$ / Recall$^{(3)}$")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("(b) Precision and recall", fontweight="bold")
    axes[1].legend(handles=[
        Line2D([0], [0], color=colors[t], marker="o", linestyle="-", label=f"{t} precision")
        for t in TOPOLOGIES
    ] + [
        Line2D([0], [0], color=colors[t], marker="o", linestyle="--", label=f"{t} recall")
        for t in TOPOLOGIES
    ], frameon=True, fontsize=7.5, ncol=2, loc="lower left")

    draw(axes[2], "r0_rmse", r"$r_0$ RMSE")
    axes[2].set_yscale("log")
    for topology in TOPOLOGIES:
        subset = sorted((r for r in rows if r["topology"] == topology),
                        key=lambda r: float(r["perturbation_fraction"]))
        axes[2].errorbar(
            fractions,
            [float(r["B_abs_error_mean"]) for r in subset],
            yerr=[float(r["B_abs_error_std"]) for r in subset],
            marker="s", markersize=4.5, linewidth=1.8, linestyle="--",
            capsize=2.2, color=colors[topology],
        )
    axes[2].set_ylabel("Parameter error (log scale)")
    axes[2].set_title("(c) Parameter errors", fontweight="bold")
    axes[2].legend(handles=[
        Line2D([0], [0], color=colors[t], marker="o", linestyle="-", label=f"{t}: $r_0$ RMSE")
        for t in TOPOLOGIES
    ] + [
        Line2D([0], [0], color=colors[t], marker="s", linestyle="--", label=f"{t}: $B$ error")
        for t in TOPOLOGIES
    ], frameon=True, fontsize=7.5, ncol=2, loc="lower left")
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.19, top=0.88, wspace=0.30)
    save(fig, "perturbation_coverage")