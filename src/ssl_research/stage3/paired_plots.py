"""Development-only figures for the five-seed two-position design."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .plots import COL, INK, LABEL, MUTED, key, page
from .protocol import ARMS, PAIRED_BUDGETS


def plots(out, metrics, history, target):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.labelpad": 8,
            "pdf.fonttype": 42,
        }
    )
    with PdfPages(out / "development.pdf") as pdf:

        def save(fig, name, caption):
            fig.text(0.075, 0.045, caption, color=MUTED, fontsize=9)
            fig.savefig(out / (name + ".png"), dpi=215)
            fig.savefig(out / (name + ".pdf"))
            pdf.savefig(fig)
            plt.close(fig)

        def budgets(ax):
            ax.set_xticks(np.arange(7), [f"{n:,}" for n in PAIRED_BUDGETS])
            ax.set_xlabel("Labeled positions, including validation")
            ax.margins(x=0.05)

        x = np.arange(7)
        fig, (a, b) = page(
            "How many labels reach the target?",
            "Development validation only    /    five matched seeds    /    three grouped folds    /    two positions per sound",
            2,
            [1.18, 1],
        )
        key(fig, ARMS)
        a.axhline(target, ls="--", color=MUTED, lw=1.2)
        b.axhline(0, color=INK, lw=1)
        for g in ARMS:
            m = metrics[metrics.group == g].sort_values("budget")
            a.plot(x, m.mean_m, lw=1.7, marker="o", ms=4.5, color=COL[g])
            if g != "C":
                b.plot(x, m.delta_to_C_m * 100, lw=1.6, marker="o", ms=4, color=COL[g])
        budgets(a)
        budgets(b)
        a.set_ylabel("Mean 3D error (m)")
        b.set_ylabel("Difference from C (cm)")
        save(
            fig,
            "learning_curves",
            f"Dashed line = {target:.2f} m target. Budgets are equally spaced categories. Negative differences favour the physics group.",
        )

        fig, (a, b) = page(
            "Do the results repeat across seeds?",
            "Left shows the conventional model. Right compares each physics term with C at the same budget and seed.",
        )
        key(fig, ARMS)
        seeds = pd.read_csv(out / "paired_differences_m.csv")
        full = metrics[metrics.group == "C"].sort_values("budget")
        a.fill_between(x, full.seed_min_m.to_numpy(), full.seed_max_m.to_numpy(), color="#d7e4ed")
        a.plot(x, full.mean_m, color=INK, marker="o", lw=2, ms=4)
        a.axhline(target, ls="--", color=MUTED, lw=1)
        a.set_ylabel("C   /   Mean 3D error (m)")
        b.axhline(0, color=INK, lw=1)
        for offset, g in zip(np.linspace(-0.22, 0.22, 4), ARMS[1:], strict=True):
            for k, n in enumerate(PAIRED_BUDGETS):
                vals = seeds.loc[seeds.budget == n, g] * 100
                b.scatter([k + offset] * len(vals), vals, s=13, alpha=0.72, color=COL[g])
                b.plot(
                    [k + offset - 0.06, k + offset + 0.06], [vals.mean()] * 2, color=COL[g], lw=2.3
                )
        b.set_ylabel("Paired difference from C (cm)")
        for ax in (a, b):
            budgets(ax)
        save(
            fig,
            "seed_variation",
            "Shading spans five observed seed means. Dots show matched differences and ticks show their mean. These are descriptive ranges.",
        )

        fig, axes = page(
            "Training and validation through each epoch",
            "2,400 labeled positions    /    solid lines show fitting, dashed lines show validation    /    15 models per group",
            3,
            rows=2,
        )
        h = history[history.budget == max(PAIRED_BUDGETS)]
        lo = h[["train_m", "val_m"]].min().min() * 0.88
        hi = h[["train_m", "val_m"]].max().max() * 1.05
        for g, ax in zip(ARMS, axes[:-1], strict=True):
            for _, run in h[h.group == g].groupby(["seed", "fold"]):
                ax.plot(run.epoch, run.train_m, color=COL[g], lw=0.7, alpha=0.45)
                ax.plot(run.epoch, run.val_m, ls="--", color=COL[g], lw=0.7, alpha=0.65)
            ax.set_yscale("log")
            ticks = [v for v in (0.05, 0.1, 0.2, 0.5, 1, 2) if lo <= v <= hi]
            ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            ax.set_xlim(1, h.epoch.max())
            ax.set_ylim(lo, hi)
            ax.set_title(LABEL[g], color=COL[g], loc="left", size=10, weight="bold")
        axes[-1].axis("off")
        axes[-1].text(
            0.04,
            0.55,
            "Horizontal axis   /   epoch\nVertical axis   /   mean error (m)\nLog scale across all panels",
            transform=axes[-1].transAxes,
            linespacing=1.8,
        )
        save(
            fig,
            "training",
            "Each line traces one run. An epoch uses only the 1,600 fitting rows for model updates. The other 800 development rows guide stopping.",
        )

        motion = pd.read_csv(out / "motion.csv")
        fig, (a, b) = page(
            "Does the prediction follow the sound?",
            "2,400 labels    /    both positions of a sound are held out together    /    five validation predictions per position",
        )
        part = motion[motion.budget == max(PAIRED_BUDGETS)].set_index("group").loc[list(ARMS)]
        j = np.arange(5)
        a.bar(j - 0.17, part.second_position_error_m, 0.34, color=COL["E4"], label="Predict again")
        a.bar(
            j + 0.17,
            part.reused_first_prediction_error_m,
            0.34,
            color="#a4b4c1",
            label="Reuse first prediction",
        )
        a.legend(frameon=False, loc="upper center", ncol=2)
        a.set_ylim(0, part.reused_first_prediction_error_m.max() * 1.26)
        a.set_ylabel("Mean second-position error (m)")
        b.bar(j, part.displacement_error_m, color=[COL[g] for g in ARMS], width=0.55)
        b.set_ylabel("Mean displacement vector error (m)")
        for ax in (a, b):
            ax.set_xticks(j, ARMS)
            ax.set_xlabel("Training group")
        save(
            fig,
            "movement",
            "Displacement error measures how closely the predicted change in XYZ follows the true change. The panels use different scales.",
        )
