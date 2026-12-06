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
 a=finite(values);return float(a.mean()),float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
from reference_feedback_panels import plot_paired_changes
def original_panel_size():
    subplot = plt.rcParams
    width = 15 * (subplot["figure.subplot.right"] - subplot["figure.subplot.left"]) / (2 + 0.32)
    height = 11 * (subplot["figure.subplot.top"] - subplot["figure.subplot.bottom"]) / (2 + 0.42)
    return width, height

def create_equal_panel_axes():
    width, height = original_panel_size()
    left, right, bottom, top = 1.00, 0.32, 0.61, 0.44
    lower_gap, upper_gap, row_gap = 0.92, 2.18, 1.34
    lower_width = 3 * width + 2 * lower_gap
    upper_width = 2 * width + upper_gap
    figure_width = left + lower_width + right
    figure_height = bottom + 2 * height + row_gap + top
    upper_left = left + (lower_width - upper_width) / 2
    upper_y = bottom + height + row_gap
    fig = plt.figure(figsize=(figure_width, figure_height))
    positions = (
        (upper_left, upper_y),
        (upper_left + width + upper_gap, upper_y),
        (left, bottom),
        (left + width + lower_gap, bottom),
        (left + 2 * (width + lower_gap), bottom),
    )
    axes = tuple(
        fig.add_axes((x / figure_width, y / figure_height, width / figure_width, height / figure_height))
        for x, y in positions
    )
    return fig, axes

def add_feedback_inset(ax, trials, effects):
    ax.set_ylim(0.765, ax.get_ylim()[1])
    for label in ax.get_legend().get_texts():
        label.set_fontsize(7.0)
    inset = ax.inset_axes((0.49, 0.12, 0.49, 0.37))
    plot_paired_changes(inset, trials, effects)
    inset.set_xlabel("")
    inset.set_ylabel("")
    inset.set_title("Paired change (pp)", fontsize=8, pad=3)
    inset.tick_params(labelsize=7.6)
    inset.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    handles, labels = inset.get_legend_handles_labels()
    inset.legend(handles, labels, loc="upper center", ncol=2, fontsize=7.4,
                 columnspacing=0.65, handletextpad=0.35, borderpad=0.3)
    for spine in inset.spines.values():
        spine.set_linewidth(0.9)