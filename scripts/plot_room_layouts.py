"""Draw all floor plans from the simulator definitions, at one common scale."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Wedge

from ssl_research.room_layouts import DESIGNS
from ssl_research.rooms import MAX_RADIUS_M, MICROPHONES_M, MIN_RADIUS_M

COLORS = {"hard": "#20385c", "plaster": "#458bc5", "curtain": "#d66b26"}
LABELS = {
    "offset": "Offset rectangle",
    "trapezoid": "Trapezoid",
    "cut-corner": "Cut corner",
    "hexagon": "Irregular hexagon",
    "ell": "L-shaped room",
}


def draw():
    fig = Figure(figsize=(12, 8.7), facecolor="white")
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.045, right=0.975, bottom=0.05, top=0.845, wspace=0.09, hspace=0.3)
    fig.text(
        0.055,
        0.93,
        "Five room layouts with a fixed microphone cube",
        fontsize=21,
        weight="bold",
        color="#152f49",
    )
    fig.text(
        0.055,
        0.885,
        "Top view   /   Equal scale in metres   /   Ceiling height 3.2 m",
        fontsize=12,
        color="#425669",
    )
    axes = fig.subplots(2, 3).ravel()
    for n, layout in enumerate(DESIGNS, 1):
        ax = axes[n - 1]
        ax.set(xlim=(-5.1, 5.1), ylim=(-4.25, 5.1), aspect="equal")
        ax.set_axis_off()
        ax.set_title(
            f"{n:02d}    {LABELS[layout.name]}", loc="left", color="#152f49", weight="bold"
        )
        p = np.asarray(layout.corners)
        ax.fill(*p.T, color="#f1f5fa")
        ax.add_patch(
            Wedge((0, 0), MAX_RADIUS_M, 0, 360, width=MAX_RADIUS_M - MIN_RADIUS_M, color="#b6e4dd")
        )
        for k, m in enumerate(layout.walls):
            ax.plot(*p[[k, (k + 1) % len(p)]].T, lw=3.5, color=COLORS[m], solid_capstyle="round")
        ax.scatter(*MICROPHONES_M[:4, :2].T, s=30, c="#006655", zorder=3)
    ax = axes[-1]
    ax.set(xlim=(0, 10.2), ylim=(0, 9.35), aspect="equal")
    ax.set_axis_off()
    ax.set_title("Reading the plans", loc="left", color="#152f49", weight="bold")
    ax.scatter([0.5], [8.25], s=42, c="#006655")
    ax.text(1.4, 8.25, "Two microphones per dot", va="center", fontsize=11)
    ax.text(1.4, 7.48, "Heights of 1.1 and 1.9 m", va="center", color="#425669")
    ax.scatter([0.5], [6.2], marker="s", s=140, c="#b6e4dd")
    ax.text(1.4, 6.2, "Allowed source positions", va="center", fontsize=11)
    ax.text(1.4, 5.43, "Radius of 0.8 to 2.1 m", va="center", color="#425669")
    for i, (profile, c) in enumerate(COLORS.items()):
        y = 4.2 - i * 0.9
        ax.plot([0.15, 0.88], [y, y], color=c, lw=3.5)
        ax.text(1.4, y, profile.capitalize() + " wall profile", va="center", fontsize=11)
    ax.plot([0.15, 2.15], [0.9, 0.9], lw=1.6, color="#152f49", marker="|", ms=9)
    ax.text(2.5, 0.9, "2 m", va="center", color="#152f49")
    fig.savefig(Path("docs/room_layouts.png"), dpi=155)


if __name__ == "__main__":
    draw()
