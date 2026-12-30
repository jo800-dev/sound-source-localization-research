"""Headless pilot figures. All panels are descriptive, including the test partitions."""

from pathlib import Path

import numpy as np
import soundfile as sf

from .localization import gcc_curves
from .rooms import MAX_RADIUS_M, MICROPHONES_M, MIN_RADIUS_M, SPEED_M_S

INK, MUTED = "#193247", "#506879"
BLUE, TEAL, RUST, PLUM = "#2768a3", "#007c75", "#c25325", "#825398"
SPLITS = {
    "train": ("Training", BLUE, "o"),
    "validation": ("Validation", TEAL, "s"),
    "test": ("Familiar test", RUST, "^"),
    "unseen_test": ("Unseen test", PLUM, "D"),
}
METHODS = (("multilateration", "Multilateration", BLUE), ("srp", "SRP-PHAT", RUST))


def _page(title, subtitle, width=11.2, height=4.9):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    fig.get_layout_engine().set(
        rect=(0.012, 0.02, 0.976, 1 - 0.95 / height), wspace=0.045, hspace=0.04
    )
    fig.text(0.035, 1 - 0.17 / height, title, size=17, weight="bold", va="top")
    fig.text(0.035, 1 - 0.54 / height, subtitle, color=MUTED, size=10, va="top")
    return fig


def _snr(value):
    return "No added noise" if value is None else f"{value:g} dB"


def _description(row):
    category = row["category"].replace("_", " ")
    return (
        f"{row['recording_id']}   /   {category}   /   target RT60 {row['target_rt60_s']:g} s"
        f"   /   {_snr(row['snr_db'])}   /   {row['sample_rate_hz'] / 1000:g} kHz"
    )


def _geometry(row, scenes):
    from matplotlib.patches import Circle, Rectangle

    length, width, height = row["dimensions_m"]
    fig = _page(
        "Room geometry and source coverage",
        f"Example room {length:.2f} × {width:.2f} × {height:.2f} m   /   "
        f"0.8 m cube · source height {row['source_xyz_m'][2]:.2f} m   /   {len(scenes)} distinct scenes",
        13.1,
        5.3,
    )
    plan = fig.add_subplot(131)
    room = fig.add_subplot(132, projection="3d")
    positions = fig.add_subplot(133)
    src = row["source_xyz_m"]
    square = MICROPHONES_M[[0, 1, 2, 3, 0]]
    for ax in (plan, positions):
        ax.set(aspect="equal", xlabel="x (m)", ylabel="y (m)")
        for radius in (MIN_RADIUS_M, MAX_RADIUS_M):
            ax.add_patch(Circle((0, 0), radius, fill=False, ls="--", lw=1, ec=MUTED))
        ax.plot(*square[:, :2].T, "o-", color=INK, ms=4, lw=1)
    plan.set_title("A   Lower / upper mic pairs")
    plan.add_patch(Rectangle((-length / 2, -width / 2), length, width, fill=False, ec=BLUE, lw=2))
    plan.set_xlim(-length / 2 - 0.1, length / 2 + 0.1)
    plan.set_ylim(-width / 2 - 0.1, width / 2 + 0.1)
    plan.scatter(*src[:2], s=150, marker="*", color=RUST, zorder=4)
    for i, (x, y, _) in enumerate(MICROPHONES_M[:4]):
        plan.annotate(
            f"{i + 1}/{i + 5}",
            (x, y),
            xytext=(16 * x, 16 * y),
            textcoords="offset points",
            ha="left" if x > 0 else "right",
            va="bottom" if y > 0 else "top",
            fontsize=8,
            weight="bold",
        )
    room.set_title("B   Microphones and source")
    room.set(
        xlim=(-length / 2, length / 2),
        ylim=(-width / 2, width / 2),
        zlim=(0, height),
        xlabel="x (m)",
        ylabel="y (m)",
        zlabel="z (m)",
    )
    room.set_box_aspect((length, width, height), zoom=0.85)
    room.view_init(elev=27, azim=-50)
    room.tick_params(pad=0)
    for offset in (0, 0.8):
        room.plot(*(square + np.array([0, 0, offset])).T, "o-", color=INK, ms=4)
    for x, y, z in MICROPHONES_M[:4]:
        room.plot([x, x], [y, y], [z, z + 0.8], color=INK, lw=1)
    room.scatter(*src, s=130, marker="*", color=RUST)
    for x, y, z in MICROPHONES_M:
        room.plot([x, src[0]], [y, src[1]], [z, src[2]], color=RUST, alpha=0.4, lw=0.9)
    positions.set(title="C   Array-centred sources", xlim=(-2.3, 2.3), ylim=(-2.3, 2.3))
    for code, (label, color, marker) in SPLITS.items():
        points = [s["source_xyz_m"][:2] for s in scenes if s["split"] == code]
        if points:
            positions.scatter(
                *np.asarray(points).T,
                label=label,
                color=color,
                marker=marker,
                s=11,
                lw=0.4,
                edgecolors="white",
                alpha=0.68,
                zorder=3,
            )
    positions.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    return fig


def _design(rows, scenes, targets, snrs):
    rooms = sorted({(r["shape_id"], tuple(r["dimensions_m"])) for r in rows})
    responses = {(r["scene_id"], r["target_rt60_s"]): r["measured_rt60_s"] for r in rows}
    fig = _page(
        "Pilot sampling and acoustic conditions",
        f"{len(rooms)} room shapes   /   {len(scenes)} scenes   /   "
        f"{len(responses)} source–room responses   /   {len(rows)} recordings",
        height=7.7,
    )
    (dims, radial), (reverb, noise) = fig.subplots(2, 2)
    coords = np.asarray([d for _, d in rooms])
    x = np.arange(len(rooms))
    for k, (label, color) in enumerate(
        zip(["Length", "Width", "Height"], [BLUE, TEAL, PLUM], strict=True)
    ):
        dims.bar(x + (k - 1) * 0.25, coords[:, k], width=0.23, label=label, color=color)
    dims.set(
        xticks=x,
        xticklabels=[name for name, _ in rooms],
        ylabel="Dimension (m)",
        title="A   Room dimensions",
        ylim=(0, 1.28 * coords.max()),
    )
    dims.legend(ncol=3, loc="upper left")
    edges = np.sqrt(np.linspace(MIN_RADIUS_M**2, MAX_RADIUS_M**2, 6))
    radii = np.linalg.norm([s["source_xyz_m"][:2] for s in scenes], axis=1)
    counts, _ = np.histogram(np.clip(radii, MIN_RADIUS_M, MAX_RADIUS_M), bins=edges)
    radial.bar(np.arange(5), counts, color=TEAL, width=0.72)
    radial.axhline(len(scenes) / 5, ls="--", color=INK, label="Expected under area uniformity")
    radial.set(
        xticks=np.arange(5),
        xticklabels=[f"{a:.2f}–{b:.2f}" for a, b in zip(edges[:-1], edges[1:], strict=True)],
        ylabel="Scenes",
        xlabel="Radius (m)",
        title="B   Five rings of equal area",
        ylim=(0, max(counts) * 1.35),
    )
    radial.legend(loc="upper left")
    for i, t in enumerate(targets):
        values = [v for (_, rt), v in responses.items() if rt == t and v is not None]
        reverb.hlines(
            t, i - 0.38, i + 0.38, lw=1.8, ls="--", color=RUST, label="Target" if i == 0 else None
        )
        if values:
            reverb.scatter(
                i + np.random.default_rng(i).uniform(-0.21, 0.21, len(values)),
                values,
                color=BLUE,
                s=18,
                alpha=0.6,
                lw=0,
            )
    reverb.set(
        xticks=range(len(targets)),
        xticklabels=[f"{v:g}" for v in targets],
        title="C   Measured decay by target",
        xlabel="Target RT60 (s)",
        ylabel="Measured RT60 (s)",
    )
    reverb.legend(loc="upper left")
    left = np.zeros(len(snrs))
    for code, (label, color, _) in SPLITS.items():
        counts = [sum(r["snr_db"] == v and r["split"] == code for r in rows) for v in snrs]
        if sum(counts):
            noise.barh(
                np.arange(len(snrs)), counts, left=left, color=color, height=0.52, label=label
            )
            left += counts
    labels = []
    for s in snrs:
        values = [
            r["achieved_snr_db"]
            for r in rows
            if r["snr_db"] == s and r.get("achieved_snr_db") is not None
        ]
        labels.append(
            "No added noise" if s is None else f"{np.mean(values) if values else s:.1f} dB"
        )
    noise.set(
        yticks=range(len(snrs)),
        yticklabels=labels,
        xlabel="Recordings",
        title="D   Mean achieved SNR by noise level",
        ylim=(-0.6, len(snrs) + 0.45),
    )
    noise.legend(ncol=2, loc="upper left")
    return fig


def _waveforms(row, audio, rir):
    fig = _page("Synchronized microphone recordings and room response", _description(row), 12, 11.5)
    axes = fig.subplots(8, 3, sharex="col", sharey="col", width_ratios=[1.3, 1, 1])
    rate = row["sample_rate_hz"]
    t = np.arange(audio.shape[1]) / rate
    tr = np.arange(rir.shape[1]) / rate
    stop = min(len(tr), round(0.08 * rate))
    for i, (wave, impulse, energy) in enumerate(axes):
        wave.plot(t, audio[i], color=BLUE, lw=0.4)
        wave.set_ylabel(f"M{i + 1}", rotation=0, labelpad=15, weight="bold")
        impulse.plot(1000 * tr[:stop], rir[i, :stop], color=TEAL, lw=0.75)
        decay = np.cumsum(rir[i, ::-1] ** 2, dtype=float)[::-1]
        db = 10 * np.log10(np.maximum(decay / decay[0], 1e-12))
        energy.axhspan(-25, -5, color=RUST, alpha=0.1, lw=0)
        energy.plot(tr, db, color=RUST, lw=1.25)
        energy.set_ylim(-65, 2)
        for ax in axes[i]:
            ax.margins(x=0)
    for ax, title in zip(
        axes[0],
        ["A   Audio amplitude", "B   Early impulse response", "C   Remaining energy (dB)"],
        strict=True,
    ):
        ax.set_title(title)
    for ax, label in zip(
        axes[-1], ["Time (s)", "Time (ms)", "Time (s)  ·  shaded T20 fit"], strict=True
    ):
        ax.set_xlabel(label)
    return fig


def _gcc(row, audio):
    fig = _page("GCC-PHAT and expected arrival differences", _description(row), 14, 13)
    pairs, lags, curves = gcc_curves(
        audio, row["sample_rate_hz"], MICROPHONES_M, interpolation=row["interpolation"]
    )
    axes = fig.subplots(7, 4, sharex=True)
    for k, (ax, (i, j)) in enumerate(zip(axes.flat, pairs, strict=True)):
        bound = 1000 * np.linalg.norm(MICROPHONES_M[j] - MICROPHONES_M[i]) / SPEED_M_S
        ax.axvspan(lags[0] * 1000, -bound, color=MUTED, alpha=0.1, lw=0)
        ax.axvspan(bound, lags[-1] * 1000, color=MUTED, alpha=0.1, lw=0)
        ax.plot(1000 * lags, curves[k], color=BLUE, lw=1)
        ax.axvline(row["reference_s"][k] * 1000, ls="--", lw=1.6, color=RUST, label="Geometry")
        if row["tdoas_s"] is not None:
            peak = row["tdoas_s"][k]
            ax.scatter(
                peak * 1000,
                np.interp(peak, lags, curves[k]),
                color=TEAL,
                edgecolors="white",
                lw=0.7,
                s=42,
                label="Measured",
                zorder=3,
            )
        ax.set_title(f"M{i + 1} – M{j + 1}", fontsize=10)
        ax.set_xlim(lags[[0, -1]] * 1000)
        ax.margins(y=0.22)
        if k % 4 == 0:
            ax.set_ylabel("GCC-PHAT")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.97, 0.981))
    for ax in axes[-1]:
        ax.set_xlabel("Arrival j − arrival i (ms)")
    return fig


def _ecdf(ax, values, label, color, style):
    valid = np.sort(values[np.isfinite(values)])
    if len(valid):
        ax.step(
            valid,
            100 * np.arange(1, len(valid) + 1) / len(valid),
            where="post",
            label=f"{label}  (n = {len(valid):,})",
            lw=2,
            ls=style,
            color=color,
        )


def _errors(delay, errors):
    fig = _page(
        "Empirical error distributions",
        "All pilot partitions pooled   /   valid observations only   /   each source vector is counted once",
    )
    left, right = fig.subplots(1, 2, sharey=True)
    i, j = np.triu_indices(8, 1)
    axes = np.count_nonzero(MICROPHONES_M[i] != MICROPHONES_M[j], axis=1)
    for d, label, color, style in [
        (1, "Edge", BLUE, "-"),
        (2, "Face diagonal", RUST, "--"),
        (3, "Body diagonal", TEAL, ":"),
    ]:
        _ecdf(left, delay[:, axes == d], label, color, style)
    left.set(
        title="A   Per-pair delay error",
        xlabel="Absolute delay error (µs)  ·  log scale above 10 µs",
        ylabel="Cumulative proportion (%)",
    )
    for i, (_, label, color) in enumerate(METHODS):
        _ecdf(right, errors[:, i], label, color, ["-", "--"][i])
    right.set(
        title="B   Per-recording position error",
        xlabel="Euclidean distance (m)  ·  log scale above 0.02 m",
    )
    for ax, threshold in [(left, 10), (right, 0.02)]:
        ax.set_xscale("symlog", linthresh=threshold)
        end = max(ax.get_xlim()[1], threshold * 1.05)
        steps = [
            0,
            threshold / 2,
            *[
                threshold * x
                for x in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
                if threshold * x < end
            ],
        ]
        ax.set(ylim=(0, 102), xticks=steps, xticklabels=[f"{s:g}" for s in steps], xlim=(0, end))
        if ax.lines:
            ax.legend(loc="lower right")
        else:
            ax.text(0.5, 0.5, "No valid estimates", transform=ax.transAxes, ha="center")
    return fig


def _conditions(rows, targets, snrs, delay, errors):
    from matplotlib.colors import LinearSegmentedColormap

    fig = _page(
        "Mean errors by target reverberation and noise",
        "All partitions pooled   /   each cell shows the mean over valid recordings   /   "
        "panels B and C share one scale",
        12.5,
        4.5,
    )
    panels = fig.subplots(1, 3, sharey=True)
    cmap = LinearSegmentedColormap.from_list("pilot", ["#edf5f4", "#8acdc0", "#00665e", "#153c50"])
    cells = np.full((3, len(snrs), len(targets)), np.nan)
    values = np.column_stack([delay.mean(axis=1), errors])
    for y, snr in enumerate(snrs):
        for x, rt in enumerate(targets):
            mask = [r["target_rt60_s"] == rt and r["snr_db"] == snr for r in rows]
            for k, series in enumerate(values[mask].T):
                valid = series[np.isfinite(series)]
                if len(valid):
                    cells[k, y, x] = valid.mean()
    for k, ax in enumerate(panels):
        maximum = np.max(np.nan_to_num(cells[0] if not k else cells[1:]))
        vmax = max(maximum, 1e-9)
        ax.imshow(cells[k], cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.grid(False)
        ax.set(
            xticks=range(len(targets)),
            xticklabels=[f"{v:g}" for v in targets],
            yticks=range(len(snrs)),
            yticklabels=[_snr(s) for s in snrs],
            xlabel="Target RT60 (s)",
            title=["A   Delay error (µs)", "B   Multilateration (m)", "C   SRP-PHAT (m)"][k],
        )
        for (y, x), value in np.ndenumerate(cells[k]):
            text = "—" if not np.isfinite(value) else (f"{value:.1f}" if k == 0 else f"{value:.3f}")
            ax.text(
                x,
                y,
                text,
                ha="center",
                va="center",
                color="white" if value > vmax * 0.48 else INK,
                weight="bold",
                fontsize=11,
            )
    return fig


def plot_pilot(rows: list[dict], output: Path) -> list[Path]:
    """Write six PNGs. Pick one example deterministically without using estimation errors."""
    import matplotlib as mpl

    if not rows:
        raise ValueError("No pilot rows to plot")
    dest = output / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    targets = sorted({r["target_rt60_s"] for r in rows})
    snrs = sorted({r["snr_db"] for r in rows}, key=lambda x: -np.inf if x is None else -x)
    scenes = list({r["scene_id"]: r for r in rows}.values())
    example = min(
        rows,
        key=lambda r: (
            r["target_rt60_s"] != targets[len(targets) // 2],
            r["snr_db"] != snrs[len(snrs) // 2],
            r["recording_id"],
        ),
    )
    audio, rate = sf.read(output / example["audio_path"], always_2d=True)
    rir = np.load(output / example["rir_path"], allow_pickle=False).astype(float)
    if rate != example["sample_rate_hz"] or audio.shape[1] != 8 or rir.ndim != 2 or len(rir) != 8:
        raise ValueError("Pilot example audio or response has unexpected shape or rate")
    delay = np.full((len(rows), 28), np.nan)
    for i, r in enumerate(rows):
        if r["tdoas_s"] is not None:
            delay[i] = 1e6 * np.abs(np.asarray(r["tdoas_s"]) - r["reference_s"])
    errors = np.array([[r[f"{name}_error_m"] for name, _, _ in METHODS] for r in rows], dtype=float)
    style = {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.edgecolor": "#b6c8cf",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#e1e9ed",
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
    paths = []
    with mpl.rc_context(style):
        for name, make, args in [
            ("geometry", _geometry, (example, scenes)),
            ("design", _design, (rows, scenes, targets, snrs)),
            ("waveforms", _waveforms, (example, audio.T, rir)),
            ("gcc", _gcc, (example, audio.T)),
            ("errors", _errors, (delay, errors)),
            ("conditions", _conditions, (rows, targets, snrs, delay, errors)),
        ]:
            fig = make(*args)
            path = dest / f"{name}.png"
            fig.savefig(path, dpi=180)
            fig.clear()
            paths.append(path)
    return paths


def plot_comparison(schedule, output):
    """A design diagram generated from one exact matched trial, with no accuracy claims."""
    from matplotlib.patches import FancyBboxPatch

    trial = schedule["matched_trials"][0]
    fig = _page(
        "Same accuracy, fewer labeled positions",
        "Future CNN comparison   /   one matched trial   /   no network has been trained",
        13.5,
        6.3,
    )
    ax = fig.subplots()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, title, detail, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.007,rounding_size=0.014",
                edgecolor=color,
                facecolor=color + "0c",
                lw=1.3,
            )
        )
        ax.text(
            x + w / 2,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            weight="bold",
            color=color,
            fontsize=11,
        )
        ax.text(
            x + w / 2,
            y + h * 0.31,
            detail,
            ha="center",
            va="center",
            color=INK,
            fontsize=9.5,
            linespacing=1.45,
        )

    ax.text(0.013, 0.95, "01    Select once", weight="bold", color=INK, fontsize=12)
    ax.text(0.365, 0.95, "02    Change only the loss", weight="bold", color=INK, fontsize=12)
    ax.text(0.725, 0.95, "03    Compare label budgets", weight="bold", color=INK, fontsize=12)
    box(
        0.02,
        0.30,
        0.245,
        0.38,
        f"{trial['unique_label_budget']} labeled positions",
        f"{len(trial['fit_ids'])} fit · {len(trial['validation_ids'])} validate\nSame waveforms, delays,\ninitial weights and batch order",
        BLUE,
    )
    arms = [
        ("Control", "Position loss only", INK),
        ("Travel time", "Position + time consistency", TEAL),
        ("Spreading", "Position + amplitude consistency", PLUM),
        ("Combined", "Position + both penalties", RUST),
    ]
    for y, (name, detail, color) in zip([0.79, 0.59, 0.39, 0.19], arms, strict=True):
        box(0.36, y - 0.074, 0.275, 0.148, name, detail, color)
        ax.plot([0.275, 0.31, 0.31], [0.49, 0.49, y], color=MUTED, lw=1)
        ax.annotate(
            "", xy=(0.352, y), xytext=(0.307, y), arrowprops={"arrowstyle": "->", "color": MUTED}
        )
        ax.plot([0.644, 0.68, 0.68], [y, y, 0.49], lw=1, color=MUTED)
    ax.annotate(
        "", xy=(0.72, 0.49), xytext=(0.68, 0.49), arrowprops={"arrowstyle": "->", "color": MUTED}
    )
    box(
        0.731,
        0.30,
        0.245,
        0.38,
        "One shared criterion",
        "Find the first budget meeting\nthe validation target. Confirm\nonce on held-out sounds.",
        TEAL,
    )
    budgets = sorted({t["unique_label_budget"] for t in schedule["matched_trials"]})
    ax.text(
        0.5,
        0.02,
        "Nested position budgets     " + "    →    ".join(map(str, budgets)),
        ha="center",
        va="center",
        fontsize=11,
        weight="bold",
        color=INK,
    )
    fig.savefig(output / "figures/comparison.png", dpi=160)


def plot_heights(frame, output):
    fig = _page(
        "3D source distribution and height estimates",
        "All pilot examples   /   coordinates in metres   /   diagonal marks an exact height estimate",
        13,
        5.35,
    )
    cloud = fig.add_subplot(131, projection="3d")
    cloud.set(title="A   Source locations", xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
    cloud.view_init(elev=20, azim=-60)
    cloud.set_box_aspect((1, 1, 0.58), zoom=0.74)
    cloud.tick_params(pad=0)
    cloud.set_zticks([0.7, 1.1, 1.5, 1.9, 2.1])
    for code, (_, color, marker) in SPLITS.items():
        part = frame[frame.split == code]
        if len(part):
            cloud.scatter(part.x_m, part.y_m, part.z_m, c=color, marker=marker, s=8, alpha=0.55)
    cloud.scatter(*MICROPHONES_M.T, c=INK, s=27, marker="s")
    for i, (key, name, _) in enumerate(METHODS):
        ax = fig.add_subplot(1, 3, 2 + i)
        ax.plot([0.7, 2.1], [0.7, 2.1], color=MUTED, linestyle="--", lw=1)
        for code, (label, color, marker) in SPLITS.items():
            part = frame[frame.split == code]
            if len(part):
                ax.scatter(
                    part.z_m,
                    part[f"{key}_z_m"],
                    label=label,
                    c=color,
                    marker=marker,
                    s=12,
                    alpha=0.5,
                    lw=0,
                )
        ax.set(
            title=f"{'BC'[i]}   {name}",
            xlabel="True height (m)",
            ylabel="Estimated height (m)",
            xlim=(0.65, 2.15),
            ylim=(0.65, 2.15),
            aspect="equal",
        )
        if i == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(1.1, -0.17), ncol=3, frameon=False)
    fig.savefig(output / "figures/heights.png", dpi=170)
