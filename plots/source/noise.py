"""TNSE main Figure 4: SPCR noise (a-c) and sample-size (d-f) sensitivity.

Same data and panels as plot_figure4_combined_svg.py, drawn in the shared
matplotlib style. Points show mean +/- sample standard deviation over ten seeds.
"""

from __future__ import annotations

from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from scipy.stats import t

import figure_style as fs


ROOT = Path(os.environ['SPCR_PLOT_OUTPUT'])
SNR_DIR = Path(os.environ["SPCR_PLOT_TABLES"])
M_DIR = Path(os.environ["SPCR_PLOT_TABLES"])
OUTPUT_STEM = ROOT / "figures/noise_sample_size"


def aggregate_m(raw: pd.DataFrame) -> pd.DataFrame:
    metrics = ["f1_3", "precision_3", "recall_3", "r0_rmse", "B_abs_error"]
    grouped = raw.groupby(["M", "topology"])[metrics]
    means = grouped.mean().add_suffix("_mean")
    stds = grouped.std(ddof=1).add_suffix("_std")
    counts = grouped.size().rename("runs")
    return pd.concat([means, stds, counts], axis=1).reset_index()


def draw_metric(ax, df, x_key, metric, linestyle="-", marker_override=None):
    for topology in fs.TOPOLOGIES:
        data = df[df.topology == topology].sort_values(x_key)
        runs = data["runs"].to_numpy()
        half = data[f"{metric}_std"]
        ax.errorbar(
            data[x_key], data[f"{metric}_mean"], yerr=half,
            color=fs.TOPOLOGY_COLORS[topology],
            marker=marker_override or fs.TOPOLOGY_MARKERS[topology],
            linestyle=linestyle, linewidth=2, markersize=6,
            markeredgecolor="#333333", markeredgewidth=0.6,
            capsize=3, elinewidth=1.2, zorder=3,
        )


def topology_handles():
    return [
        Line2D([0], [0], color=fs.TOPOLOGY_COLORS[t], marker=fs.TOPOLOGY_MARKERS[t],
               markeredgecolor="#333333", linewidth=2, label=t)
        for t in fs.TOPOLOGIES
    ]


def metric_handles(entries):
    return [
        Line2D([0], [0], color="#333333", marker=marker, linestyle=style, linewidth=1.6,
               markerfacecolor="#bbbbbb", label=label)
        for marker, style, label in entries
    ]


def main() -> None:
    fs.apply_style()
    snr = pd.read_csv(SNR_DIR / "noise_summary.csv")
    m = aggregate_m(pd.read_csv(M_DIR / "sample_size_replicates.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    snr_ticks = [30, 35, 40, 45, 50, 55, 60]
    m_ticks = [200, 250, 300, 350, 400, 450, 500]

    ax = axes[0, 0]
    draw_metric(ax, snr, "snr_db", "f1_3")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"$F_1^{(3)}$")
    ax.set_title("(a) Third-order support recovery")
    ax.legend(handles=topology_handles(), loc="lower right")

    ax = axes[0, 1]
    draw_metric(ax, snr, "snr_db", "B_abs_error", "-", "o")
    draw_metric(ax, snr, "snr_db", "r0_rmse", "--", "s")
    ax.set_yscale("log")
    ax.set_ylabel("Absolute error")
    ax.set_title("(b) Baseline parameter recovery")
    ax.legend(handles=topology_handles() + metric_handles(
        [("o", "-", r"$|\hat{B}-B^*|$"), ("s", "--", r"$r_0$ RMSE")]), ncol=2, loc="upper right")

    ax = axes[0, 2]
    draw_metric(ax, snr, "snr_db", "sigma2_abs_error", "-", "o")
    draw_metric(ax, snr, "snr_db", "sigma3_abs_error", "--", "^")
    ax.set_yscale("log")
    ax.set_ylabel("Absolute error")
    ax.set_title("(c) Interaction-strength recovery")
    ax.legend(handles=topology_handles() + metric_handles(
        [("o", "-", r"$|\hat{\sigma}_2-\sigma_2^*|$"), ("^", "--", r"$|\hat{\sigma}_3-\sigma_3^*|$")]),
        ncol=2, loc="upper right")

    for ax in axes[0]:
        ax.set_xticks(snr_ticks)
        ax.set_xlabel("SNR (dB)")

    ax = axes[1, 0]
    draw_metric(ax, m, "M", "f1_3")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel(r"$F_1^{(3)}$")
    ax.set_title("(d) Third-order recovery vs. sample size")
    ax.legend(handles=topology_handles(), loc="lower right")

    ax = axes[1, 1]
    draw_metric(ax, m, "M", "precision_3", "-", "o")
    draw_metric(ax, m, "M", "recall_3", "--", "^")
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("(e) Precision and recall vs. sample size")
    ax.legend(handles=topology_handles() + metric_handles(
        [("o", "-", r"Precision$^{(3)}$"), ("^", "--", r"Recall$^{(3)}$")]), ncol=2, loc="lower right")

    ax = axes[1, 2]
    draw_metric(ax, m, "M", "B_abs_error", "-", "o")
    draw_metric(ax, m, "M", "r0_rmse", "--", "s")
    ax.set_yscale("log")
    ax.set_ylabel("Absolute error")
    ax.set_title("(f) Baseline parameter error vs. sample size")
    ax.legend(handles=topology_handles() + metric_handles(
        [("o", "-", r"$|\hat{B}-B^*|$"), ("s", "--", r"$r_0$ RMSE")]), ncol=2, loc="upper right")

    for ax in axes[1]:
        ax.set_xticks(m_ticks)
        ax.set_xlabel(r"Number of steady-state samples $M$")
    for ax in axes.flat:
        fs.finish_axis(ax, "both")
    fig.subplots_adjust(wspace=0.28, hspace=0.32)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUTPUT_STEM.with_suffix(f".{suffix}"))
    plt.close(fig)
    print(OUTPUT_STEM.with_suffix(".png"))


if __name__ == "__main__":
    main()
