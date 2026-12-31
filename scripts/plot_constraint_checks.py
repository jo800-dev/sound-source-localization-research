"""Draw a development-only comparison from the saved acoustic checks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def draw(folder):
    views = pd.read_csv(folder / "view_summary.csv", index_col="group")
    rank = pd.read_csv(folder / "ranking.csv")
    fig = Figure(figsize=(12.4, 6.3))
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.095, bottom=0.25, right=0.97, top=0.73, wspace=0.31)
    navy = "#1a3855"
    teal = "#007668"
    red = "#BD5217"
    fig.text(0.04, 0.92, "How reliable are the spatial cues?", size=20, weight="bold", color=navy)
    fig.text(
        0.04,
        0.855,
        "2,400 original development recordings    /    180 new room simulations from 18 of the same clips",
        size=12,
        color=navy,
    )
    ax = axes[0]
    ax.set_title("Direction within 10° of the true bearing", loc="left", pad=13, weight="bold")
    ks = ["time_good", "filtered_good", "six_good", "seven_good", "full_good"]
    y = np.arange(len(ks))
    for group, d, color, label in [
        ("development", -0.17, navy, "Original rooms"),
        ("pilot", 0.17, teal, "Five new rooms"),
    ]:
        ax.barh(y + d, views.loc[group, ks].astype(float), height=0.31, color=color, label=label)
    ax.set_yticks(y, ["1 s", "1 s filtered", "6 mics", "7 mics", "8 mics"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=0.18)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.11), frameon=False, ncol=2, fontsize=10)
    ax = axes[1]
    ax.set_title("True range preferred over a shifted range", loc="left", pad=13, weight="bold")
    for group, ls in [("development", "-"), ("pilot", "--")]:
        rows = rank[(rank.group == group) & (rank.axis == "range")].sort_values("cm")
        for k, color, marker in [("curvature", red, "o"), ("tdoa", navy, "s")]:
            name = {"curvature": "Curvature", "tdoa": "TDOA loss"}[k]
            ax.plot(
                rows.cm,
                rows[k + "_win"],
                ls,
                marker=marker,
                color=color,
                lw=2,
                label=name if ls == "-" else None,
            )
    ax.set_xticks([5, 10, 20, 40], ["5 cm", "10 cm", "20 cm", "40 cm"])
    ax.set_ylim(0.45, 1.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.11), frameon=False, ncol=2, fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    fig.text(
        0.04,
        0.06,
        "Window scores require at least two usable windows. Solid lines show original rooms. Dashed lines show the small pilot.",
        fontsize=10,
        color=navy,
    )
    fig.text(
        0.04,
        0.023,
        "Acoustic diagnostics only. The groups share sounds and the five-room pilot repeats the same 36 positions.",
        fontsize=10,
        color=navy,
    )
    fig.savefig(folder / "constraints.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis_folder", type=Path)
    draw(parser.parse_args().analysis_folder)
