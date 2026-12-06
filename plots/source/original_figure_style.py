"""Shared method names, colors and plotting style for all paper figures.

The style follows plot_complete_figure_abc.py: Liberation Serif, inward ticks,
1.5 pt frames, bold axis labels and "(a) Title" panel titles, translucent bars
with dark error bars.

Final method names
------------------
SPCR          Structure-Parameter Closed-loop Reconstruction (proposed)
NNLS          higher-order non-negative least squares baseline
Signal Lasso  higher-order Signal-Lasso baseline
SINDy         higher-order (full joint) SINDy baseline

The raw CSV keys ("Closed-loop", "HO-NNLS-Balanced", ...) are unchanged so the
saved results stay readable; only the displayed labels are mapped here.
"""

from __future__ import annotations

import matplotlib.pyplot as plt


PROPOSED = "SPCR"
PROPOSED_FULL = "Structure-Parameter Closed-loop Reconstruction"

# Raw method key -> display label (main comparison).
METHODS = (
    "Closed-loop",
    "HO-NNLS-Balanced",
    "HO-Signal-Lasso-Balanced",
    "Full-Joint-HO-SINDy-Balanced",
)
METHOD_LABELS = {
    "Closed-loop": PROPOSED,
    "HO-NNLS-Balanced": "NNLS",
    "HO-Signal-Lasso-Balanced": "Signal Lasso",
    "Full-Joint-HO-SINDy-Balanced": "SINDy",
}
METHOD_COLORS = {
    "Closed-loop": "#ff7f0e",
    "HO-NNLS-Balanced": "#1f77b4",
    "HO-Signal-Lasso-Balanced": "#2ca02c",
    "Full-Joint-HO-SINDy-Balanced": "#9467bd",
}
METHOD_MARKERS = {
    "Closed-loop": "D",
    "HO-NNLS-Balanced": "o",
    "HO-Signal-Lasso-Balanced": "s",
    "Full-Joint-HO-SINDy-Balanced": "^",
}

# Raw ablation key -> display label (mechanism ablation).
VARIANTS = (
    "Full-closed-loop",
    "Without-parameter-feedback",
    "Without-structure-feedback",
    "Without-terminal-refit",
    "Two-stage",
)
VARIANT_LABELS = {
    "Full-closed-loop": PROPOSED,
    "Without-parameter-feedback": "w/o param. feedback",
    "Without-structure-feedback": "w/o struct. feedback",
    "Without-terminal-refit": "w/o terminal refit",
    "Two-stage": "Two-stage",
}
VARIANT_COLORS = {
    "Full-closed-loop": "#ff7f0e",
    "Without-parameter-feedback": "#1f77b4",
    "Without-structure-feedback": "#2ca02c",
    "Without-terminal-refit": "#d62728",
    "Two-stage": "#7f7f7f",
}

TOPOLOGIES = ("ER", "BA", "WS")
TOPOLOGY_MARKERS = {"ER": "o", "BA": "s", "WS": "^", "HIGH_SCHOOL_3": "D", "KARATE": "h"}
TOPOLOGY_COLORS = {"ER": "#1f77b4", "BA": "#d62728", "WS": "#2ca02c"}

BAR_ALPHA = 0.55
ERROR_KW = dict(ecolor="#333333", capsize=4, elinewidth=1.5, capthick=1.5)
GRID_KW = dict(linestyle=":", alpha=0.4)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.labelweight": "bold",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.linewidth": 1.5,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "legend.fontsize": 9,
            "legend.framealpha": 0.9,
            "legend.edgecolor": "gray",
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def finish_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.grid(True, axis=grid_axis, zorder=1, **GRID_KW)
    ax.set_axisbelow(True)


def set_title(ax: plt.Axes, label: str, title: str) -> None:
    ax.set_title(f"{label} {title}", fontsize=12, fontweight="bold")
