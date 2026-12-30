"""Matplotlib figures for exploratory development results. All computed from the run ledger."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch

from .audit import WORK
from .evaluation import ALL
from .protocol import ARMS, BUDGETS

INK = "#172d43"
MUTED = "#485f71"
LIGHT = "#d9e3e8"
COL = dict(zip(ALL, [INK, "#c06c10", "#426ec0", "#9361a2", "#007961", "#bd425b"], strict=True))
NAMES = [
    "C   Conventional",
    "E1   Energy",
    "E2   DRR",
    "E3   Rotation",
    "E4   Combined",
    "A   Augmentation",
]
LABEL = dict(zip(ALL, NAMES, strict=True))


def page(title, sub, n=2, ratio=None, rows=1):
    fig = plt.figure(figsize=(11, 6.45))
    fig.text(0.073, 0.929, title, fontsize=19, color=INK, weight="bold")
    fig.text(0.074, 0.872, sub, fontsize=10.4, color=MUTED)
    axes = fig.subplots(rows, n, squeeze=False, gridspec_kw={"width_ratios": ratio})
    fig.subplots_adjust(left=0.083, bottom=0.16, right=0.965, top=0.765, wspace=0.28, hspace=0.54)
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LIGHT, lw=0.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(LIGHT)
        ax.tick_params(length=0, pad=6)
    return fig, axes.ravel()


def key(fig, groups=ALL):
    for k, g in enumerate(groups):
        fig.text(0.076 + 0.148 * k, 0.807, LABEL[g], color=COL[g], weight="bold", fontsize=9.1)


def axis_labels(ax, labels):
    ax.set_xticks(np.arange(len(labels)), labels)


def confirmation_figure(out, results):
    """Only confirmed comparisons receive a number. Missing evidence is distinct from zero."""
    fig, (ax,) = page(
        "Label reduction at equivalent accuracy",
        "Independent familiar-room evaluation   /   reference C   /   positive values mean fewer labels",
        n=1,
    )
    values = [results[g]["reduction_pct"] for g in ARMS[1:]]
    finite = [v for v in values if v is not None]
    left, right = min([-10, *finite]), max([100, *finite])
    width = right - left
    ax.set_xlim(left - 0.1 * width, right + 0.1 * width)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks(range(4), ARMS[1:])
    ax.set_ylim(3.6, -0.6)
    ax.set_xlabel("Change in required labeled recordings (%)")
    for k, (g, value) in enumerate(zip(ARMS[1:], values, strict=True)):
        if value is None:
            ax.text(
                0.05,
                k,
                results[g]["status"],
                transform=ax.get_yaxis_transform(),
                va="center",
                color=MUTED,
                bbox=dict(fc="white", ec="none"),
            )
            continue
        ax.barh(k, value, height=0.42, color=COL[g])
        ax.annotate(
            f"{value:.1f}%",
            (value, k),
            xytext=(7 if value >= 0 else -7, 0),
            textcoords="offset points",
            va="center",
            ha="left" if value >= 0 else "right",
        )
    fig.text(
        0.075,
        0.043,
        "Budgets include validation. Development and tuning costs are reported separately.",
        color=MUTED,
        fontsize=9,
    )
    fig.savefig(out / "label_reduction.png", dpi=230)
    fig.savefig(out / "label_reduction.pdf")
    plt.close(fig)


def legend_line(ax, x, y, g):
    return ax.plot(
        x,
        y,
        lw=1.65,
        marker="o",
        ms=4,
        color=COL[g],
        linestyle="--" if g == "A" else "-",
        label=LABEL[g],
    )


def figures(out, m, hist, pred, runs, transfer, costs, probes, threshold, shuffled, crossing):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
            "text.color": INK,
            "axes.labelpad": 9,
            "axes.titlepad": 12,
        }
    )
    folder = out / "figures"
    folder.mkdir(exist_ok=True)
    with PdfPages(out / "pilot_figures.pdf") as book:

        def save(fig, name, note):
            if name == "room_transfer":
                context = "Separate room study   /   120 epochs"
            elif name in {"architecture", "physical_checks"}:
                context = "Shared methods   /   development data"
            else:
                context = f"Development pilot   /   {int(hist.epoch.max())} epoch limit"
            fig.text(0.965, 0.967, context, ha="right", color=MUTED, fontsize=8)
            fig.text(0.075, 0.043, note, color=MUTED, fontsize=9)
            fig.savefig(folder / (name + ".png"), dpi=230)
            fig.savefig(folder / (name + ".pdf"))
            book.savefig(fig)
            plt.close(fig)

        x = np.arange(len(BUDGETS))
        fig, (ax, b) = page(
            "How many labels reach the accuracy target?",
            "Three grouped validation folds per budget  /  one matched pilot seed  /  lower error is better",
            (2),
            [1.45, 1],
        )
        key(fig)
        ax.axhline(threshold, ls=(0, (4, 3)), color="#635a51", lw=1.2)
        ax.text(
            -0.04, threshold + 0.003, f"Target   {threshold:.2f} m", color="#635a51", fontsize=9
        )
        for g in ALL:
            df = m[m.group == g]
            legend_line(ax, x, df.mean_m, g)
        axis_labels(ax, BUDGETS)
        ax.set(xlabel="Labeled recordings, including validation", ylabel="Mean 3D error (m)")
        ax.set_ylim(min(m.mean_m.min(), threshold) - 0.012, m.mean_m.max() + 0.013)
        b.axhline(0, color=INK, lw=0.9)
        for g in ALL[1:]:
            df = m[m.group == g]
            legend_line(b, x, df.delta_m * 100, g)
        axis_labels(b, BUDGETS)
        b.set(ylabel="Difference from control (cm)", xlabel="Labeled recordings")
        save(
            fig,
            "learning_curves",
            "Budgets are equally spaced categories. A is a supplementary supervised control. No final test scores are shown.",
        )

        fig, (a, b) = page(
            "How large are the paired differences?",
            "Change in mean error relative to C, in centimetres  /  points below zero favour the variant",
        )
        for ax, n in zip((a, b), (60, 1200), strict=True):
            part = m[(m.budget == n) & (m.group != "C")]
            ax.axhline(0, color=INK, lw=1)
            for j, (_, r) in enumerate(part.iterrows()):
                val = r.delta_m * 100
                ax.errorbar(
                    j,
                    val,
                    yerr=[[val - 100 * r.delta_low], [100 * r.delta_high - val]],
                    color=COL[r.group],
                    marker="o",
                    ms=6,
                    capsize=5,
                    lw=1.8,
                )
            axis_labels(ax, ALL[1:])
            ax.set_title(f"{n:,} labels   /   {int(part.uploads.iloc[0])} original uploads")
            ax.set_ylabel("Paired difference (cm)")
            ax.margins(x=0.13, y=0.14)
        save(
            fig,
            "paired_effects",
            "95% descriptive intervals resample uploads within blocks. They condition on the trained models. Axis scales differ.",
        )

        fig, (a,) = page(
            "One network for all groups",
            "8,675 trainable parameters  /  the same two inputs and three outputs in every run",
            1,
        )
        a.axis("off")
        a.set(xlim=(0, 1), ylim=(0, 1))

        def node(x, y, w, title, text, c):
            a.add_patch(
                FancyBboxPatch(
                    (x, y), w, 0.215, boxstyle="round,pad=0.008,rounding_size=.015", fc=c, ec="none"
                )
            )
            a.text(
                x + w / 2, y + 0.146, title, ha="center", va="center", weight="bold", fontsize=10
            )
            a.text(x + w / 2, y + 0.063, text, ha="center", va="center", fontsize=9, color=MUTED)

        def arrow(x1, y1, x2, y2):
            a.annotate(
                "", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.15, color=MUTED)
            )

        node(0.01, 0.69, 0.21, "Eight microphone signals", "8 × 91,199 samples", "#e5eef3")
        node(0.285, 0.69, 0.2, "Shared gain + RMS", "8 × 160 frames", "#e5eef3")
        node(0.55, 0.69, 0.2, "Two 1D convolutions", "16 × 80  →  16 × 40", "#d0ebe5")
        node(0.816, 0.69, 0.17, "Time average", "16 features", "#d0ebe5")
        for u, v in [(0.23, 0.275), (0.495, 0.54), (0.76, 0.806)]:
            arrow(u, 0.793, v, 0.793)
        node(0.01, 0.26, 0.21, "GCC-PHAT", "28 measured delays", "#e5eef3")
        node(0.285, 0.26, 0.2, "Scale by c / 0.8 m", "28 features", "#e5eef3")
        node(0.55, 0.26, 0.2, "Concatenate + dense", "44  →  64  →  64", "#d0ebe5")
        node(0.816, 0.26, 0.17, "XYZ position", "3 outputs in m", "#f4e5ce")
        for u, v in [(0.23, 0.275), (0.495, 0.54), (0.76, 0.806)]:
            arrow(u, 0.364, v, 0.364)
        arrow(0.12, 0.68, 0.12, 0.49)
        arrow(0.90, 0.675, 0.69, 0.49)
        a.text(
            0.02,
            0.065,
            "C uses position loss alone. E1–E4 add constraints at training time. The prediction path stays the same.",
            fontsize=10.5,
        )
        save(
            fig,
            "architecture",
            "Shapes omit the batch axis. RMS uses one common scale. Center-relative outputs are shifted 1.5 m above the floor.",
        )

        fig, axes = page(
            "Fit and validation across training",
            "Position loss at each epoch  /  1,200 labels  /  solid lines show fitting, dashed lines show validation",
            3,
            rows=2,
        )
        for ax, g in zip(axes, ALL, strict=True):
            z = hist[(hist.group == g) & (hist.budget == 1200)]
            for _, df in z.groupby("fold"):
                ax.plot(df.epoch, df.train_loss, color=COL[g], lw=1.1, alpha=0.7)
                ax.plot(df.epoch, df.val_loss, color=COL[g], ls="--", lw=1.1, alpha=0.8)
            ax.set_yscale("log")
            ax.set_ylim(0.035, 0.6)
            ax.set_yticks([0.05, 0.1, 0.2, 0.5], [".05", ".1", ".2", ".5"])
            ax.minorticks_off()
            ax.set_title(LABEL[g], color=COL[g], pad=4)
            ax.set_xlim(1, hist.epoch.max())
        save(
            fig,
            "training",
            "Each line is one fold. The vertical scale shows smooth L1 position loss in metres on a log scale, excluding penalties.",
        )

        fig, axes = page(
            "Physics penalties during fitting",
            "Unweighted batch losses at 1,200 labels  /  individual constraints in colour, combined model in grey",
            3,
        )
        for ax, g, k, title in zip(
            axes,
            ARMS[1:4],
            ("energy", "drr", "rotation"),
            ("Energy ratios", "DRR differences", "Yaw consistency (m)"),
            strict=True,
        ):
            for arm, c in [("E4", "#88919e"), (g, COL[g])]:
                z = hist[(hist.group == arm) & (hist.budget == 1200)].groupby("epoch")[k].mean()
                ax.plot(z.index, z, color=c, lw=1.7, ls="--" if arm == "E4" else "-", label=arm)
            ax.set_title(title)
            ax.set_xlabel("Epoch")
            ax.legend(frameon=False)
        save(
            fig,
            "penalties",
            "Energy and DRR are robust losses on contrasts divided by 3 dB. The rotation term is a distance. Scales differ.",
        )

        fig, (a, b) = page(
            "Error distribution and overfitting",
            "Out-of-fold position errors and the gap between validation and fitting at the selected epoch",
        )
        key(fig)
        for g in ALL:
            v = np.sort(pred[(pred.budget == 1200) & (pred.group == g)].error_m)
            a.step(
                v,
                np.arange(1, len(v) + 1) / len(v),
                where="post",
                color=COL[g],
                lw=1.4,
                ls="--" if g == "A" else "-",
            )
            gap = runs[runs.group == g].groupby("budget").gap_m.mean()
            legend_line(b, x, gap * 100, g)
        a.set_xscale("log")
        a.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 3], [".01", ".03", ".1", ".3", "1", "3"])
        a.minorticks_off()
        a.set(xlabel="3D error at 1,200 labels (m, log scale)", ylabel="Cumulative fraction")
        b.axhline(0, color=INK, lw=0.8)
        axis_labels(b, BUDGETS)
        b.set(xlabel="Labeled recordings", ylabel="Validation minus fit error (cm)")
        save(
            fig,
            "error_distribution",
            "Positive gaps indicate higher errors outside the fitting subset. A small gap alone cannot establish generalization.",
        )

        fig, axes = page(
            "Do predicted positions follow the true coordinates?",
            "Out-of-fold predictions at 1,200 labels  /  C above and E4 below  /  diagonal indicates exact agreement",
            3,
            rows=2,
        )
        for ax, (g, k) in zip(axes, ((g, k) for g in ("C", "E4") for k in "xyz"), strict=True):
            z = pred[(pred.group == g) & (pred.budget == 1200)]
            limits = [min(z[k].min(), z["p" + k].min()), max(z[k].max(), z["p" + k].max())]
            ax.scatter(
                z[k], z["p" + k], s=5, alpha=0.28, c=COL[g], edgecolors="none", rasterized=True
            )
            ax.plot(limits, limits, lw=1, c="#ab5a3b")
            ax.set(xlim=limits, ylim=limits, ylabel="Predicted (m)")
            ax.set_title(f"{g}   /   true {k.upper()} (m)", pad=4)
        save(
            fig,
            "positions",
            "X and Y are measured from the array’s horizontal centre. Z is height above the floor.",
        )

        fig, (a, b) = page(
            "Transfer between the two development rooms",
            "Separate diagnostic  /  160 fitting recordings  /  40 positions per condition in each evaluation fold",
            2,
        )
        paired = transfer.groupby("group")[["familiar_m", "unseen_m"]].mean().loc[list(ARMS)]
        j = np.arange(5)
        for col, shift, c, title in [
            ("familiar_m", -0.17, INK, "Familiar"),
            ("unseen_m", 0.17, COL["E4"], "Held out"),
        ]:
            a.bar(j + shift, paired[col], width=0.32, color=c, label=title)
        axis_labels(a, ARMS)
        a.set(ylabel="Mean 3D error (m)", ylim=(0, 0.34), xlabel="Training group")
        a.legend(frameon=False, ncol=2, loc="upper center")
        b.axhline(0, color=MUTED, lw=0.8)
        for k, room in enumerate(sorted(transfer.room.unique())):
            r = (
                transfer[transfer.room == room]
                .groupby("group")
                .mean(numeric_only=True)
                .loc[list(ARMS)]
            )
            b.plot(
                j,
                100 * (r.unseen_m - r.familiar_m),
                "o-",
                color=[INK, COL["E4"]][k],
                label=f"Fit in room {k + 1}",
            )
        b.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
        b.set_ylim(-5.5, 4.8)
        b.set_ylabel("Held out minus familiar error (cm)")
        axis_labels(b, ARMS)
        b.set_xlabel("Training group")
        save(
            fig,
            "room_transfer",
            "The same evaluation recordings swap roles across directions. The two formal test sets are excluded.",
        )

        fig, (a, b) = page(
            "What happens when spatial information changes?",
            "First panel uses reassigned training labels. Second panel uses 150 alternative placements of held-out clips.",
        )
        j = np.arange(2)
        a.bar(
            j - 0.18,
            m[(m.group == "C") & m.budget.isin((60, 1200))].mean_m,
            0.35,
            color=INK,
            label="Correct labels",
        )
        a.bar(j + 0.18, shuffled, 0.35, color="#bb765a", label="Shuffled labels")
        a.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
        a.set(ylim=(0, 1.92), ylabel="Validation error (m)", xlabel="Label budget for C")
        axis_labels(a, ["60", "1,200"])
        j = np.arange(5)
        b.bar(
            j - 0.18,
            probes.loc[list(ARMS), "alternative_m"],
            0.35,
            color=COL["E4"],
            label="New prediction",
        )
        b.bar(
            j + 0.18,
            probes.loc[list(ARMS), "repeat_first_guess_m"],
            0.35,
            color=INK,
            label="First guess reused",
        )
        b.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
        b.set(ylim=(0, 2.35), ylabel="Second-position error (m)", xlabel="Group at 1,200 labels")
        axis_labels(b, ARMS)
        save(
            fig,
            "memorization",
            "All sound identities in each probe were unseen by the fitted model. The alternative placements also change acoustic conditions.",
        )

        fig, (a, b) = page(
            "Training cost by group",
            "Run durations include validation and checkpoint writes. Peak memory is a per-process high-water mark.",
        )
        key(fig)
        for g in ALL:
            r = runs[runs.group == g].groupby("budget").seconds.mean()
            legend_line(a, x, r, g)
        axis_labels(a, BUDGETS)
        a.set(ylabel="Mean run time (s)", xlabel="Labeled recordings")
        b.bar(
            np.arange(len(ALL)), costs.loc[list(ALL), "relative_time"], color=[COL[g] for g in ALL]
        )
        b.axhline(1, color=MUTED, ls="--", lw=1)
        axis_labels(b, ALL)
        b.set(ylabel="Total worker time relative to C", xlabel="Group")
        save(
            fig,
            "computing",
            "Concurrent CPU workers. Different stopping epochs and system load contribute to observed differences.",
        )

        fig, (a, b) = page(
            "How well do the physical measurements agree?",
            "Development recordings only  /  lower mean absolute discrepancy indicates closer agreement",
        )
        phys = pd.read_csv(WORK / "checks/physics_by_row.csv")
        for ax, k, title in [
            (a, "energy", "Energy with a fitted diffuse floor"),
            (b, "drr", "Recording-only DRR estimate"),
        ]:
            base = phys.groupby("rt").mean(numeric_only=True)
            j = np.arange(len(base))
            ax.bar(j - 0.18, base[k + "_truth_db"], 0.35, color=COL["E4"], label="Correct XYZ")
            ax.bar(
                j + 0.18, base[k + "_mismatch_db"], 0.35, color="#93a6b5", label="Mismatched XYZ"
            )
            ax.set_title(title)
            ax.set_ylabel("Mean pair discrepancy (dB)")
            ax.set_xlabel("Target decay time (s)")
            axis_labels(ax, base.index)
            ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9)
            ax.set_ylim(0, base[k + "_mismatch_db"].max() * 1.32)
        save(
            fig,
            "physical_checks",
            "Different vertical scales. These are agreement checks against geometry. They do not measure CNN accuracy.",
        )

        fig, (a, b) = page(
            "Which budgets met the validation target?",
            "Selection uses the first tested budget at or below the target. A percentage requires independent confirmation.",
        )
        j = np.arange(6)
        minimum = m.groupby("group").mean_m.min().loc[list(ALL)]
        a.bar(j, 100 * minimum, color=[COL[g] for g in ALL])
        a.axhline(threshold * 100, ls="--", color="#9b513e", lw=1.25)
        axis_labels(a, ALL)
        a.set(ylabel="Lowest validation mean (cm)", xlabel="Group")
        a.set_ylim(0, max(100 * minimum.max(), 100 * threshold) * 1.18)
        b.axis("off")
        for pos, txt in [(0.01, "Group"), (0.45, "First budget"), (0.76, "Reduction")]:
            b.text(pos, 0.94, txt, weight="bold", fontsize=10, transform=b.transAxes)
        for idx, row in crossing.iterrows():
            y = 0.82 - idx * 0.132
            b.text(
                0.01,
                y,
                LABEL[row.group],
                weight="bold",
                color=COL[row.group],
                transform=b.transAxes,
            )
            result = "Not reached" if pd.isna(row.min_budget) else f"{int(row.min_budget):,}"
            b.text(0.45, y, result, transform=b.transAxes)
            b.text(0.76, y, "Unconfirmed" if row.group in ARMS[1:] else "—", transform=b.transAxes)
        save(
            fig,
            "label_efficiency",
            "No percentage is inferred from validation alone. C is the reference and A is supplementary.",
        )
