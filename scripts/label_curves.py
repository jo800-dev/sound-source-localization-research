"""Build label learning curves from the completed development predictions only."""

import io
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path("runs/stage3/two-positions")
OUT = ROOT / "validation"
STYLES = {
    "C": ("Conventional", "#192f49", "o", "-"),
    "E1": ("Energy", "#c85a0b", "s", "--"),
    "E2": ("DRR", "#2468c4", "^", ":"),
    "E3": ("Rotation", "#8842a3", "D", "-."),
    "E4": ("Combined", "#00806b", "v", "-"),
}


def measurements():
    design = json.loads((ROOT / "formal/study.json").read_text())["settings"]["design"]
    p = pd.read_csv(OUT / "predictions.csv")
    d = np.linalg.norm(p[["x", "y", "z"]].values - p[["px", "py", "pz"]].values, axis=1)
    np.testing.assert_allclose(d, p.error_m, atol=1e-6)
    keys = ["budget", "group", "seed"]
    counts = p.groupby(keys + ["fold"]).size()
    expected = pd.MultiIndex.from_product(
        [design["budgets"], list(STYLES), design["formal_seeds"], [1, 2, 3]],
        names=counts.index.names,
    )
    if (
        not counts.index.equals(expected)
        or not (counts.values * 3 == expected.get_level_values("budget")).all()
        or p.duplicated(keys + ["recording_id"]).any()
    ):
        raise ValueError("Expected 525 complete folds with unique held-out recordings")
    p["within_20cm_pct"] = 100 * (p.error_m <= design["threshold_m"])
    means = (
        p.groupby(keys)[["error_m", "within_20cm_pct"]].mean().groupby(["budget", "group"]).mean()
    )
    reference = pd.read_csv(ROOT / "formal/validation_grid.csv").set_index(["budget", "group"])
    np.testing.assert_allclose(means.error_m, reference.mean_m.reindex(means.index))
    means.to_csv(OUT / "label_curves.csv")
    return means


def chart(data, rate):
    values = data["within_20cm_pct" if rate else "error_m"].unstack()
    x = values.index.to_numpy()
    diff = values.sub(values.C, axis=0) * (1 if rate else 1000)
    fig, (main, detail) = plt.subplots(2, 1, figsize=(11.5, 8), sharex=True, height_ratios=[2, 1])
    fig.subplots_adjust(left=0.105, right=0.962, top=0.79, bottom=0.14, hspace=0.18)
    ink = "#192f49"
    fig.text(
        0.062,
        0.921,
        "How often is the prediction within 20 cm?"
        if rate
        else "Localization error by label budget",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.064,
        0.873,
        "Development validation    /    Five seeds and three grouped folds    /    "
        + ("Higher is better" if rate else "Lower is better"),
        color="#445970",
        fontsize=11,
    )
    for ax in (main, detail):
        ax.grid(axis="y", color="#dce5eb", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#becdd7")
        ax.tick_params(length=0, pad=8, colors=ink)
        ax.set_xlim(60, 2460)
    for k, (label, color, marker, style) in STYLES.items():
        for ax, y in ((main, values), (detail, diff)):
            (line,) = ax.plot(
                x,
                y[k],
                label=f"{k}  {label}",
                color=color,
                marker=marker,
                ms=5.5,
                lw=2,
                ls=style,
                mfc="white" if k != "E4" else color,
                mew=1.4,
            )
            line.set_gid(f"{k}-{'main' if ax is main else 'detail'}")
    main.legend(
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=10,
        frameon=False,
        handlelength=3,
    )
    main.set_ylabel("Within 20 cm (%)" if rate else "Mean 3D error (m)", labelpad=11)
    main.margins(y=0.12)
    if not rate:
        main.axhline(0.2, color="#6c7984", ls=(0, (4, 4)), lw=1.2, zorder=0)
        main.text(2410, 0.203, "20 cm target", ha="right", color="#50616f")
    detail.margins(y=0.16)
    detail.set_ylabel(
        "Change from C\n(percentage points)" if rate else "Error minus C (mm)", labelpad=12
    )
    detail.set_xticks(x, [f"{n:,}" for n in x])
    detail.set_xlabel("Labeled positions used for fitting and validation", labelpad=11)
    fig.text(
        0.065,
        0.03,
        "Each prediction counts once per seed. This percentage is a supplementary metric."
        if rate
        else "The lower panel magnifies the differences. Negative values mean less error than the conventional CNN.",
        color="#445970",
        fontsize=10,
    )
    return fig


def main():
    data = measurements()
    plt.rcParams.update({"font.size": 10.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
    panels = []
    with PdfPages(OUT / "label_curves.pdf") as pdf:
        for rate in (False, True):
            fig = chart(data, rate)
            fig.savefig(OUT / ("labels_within_20cm.png" if rate else "labels_error.png"), dpi=200)
            pdf.savefig(fig)
            buf = io.StringIO()
            fig.savefig(buf, format="svg")
            svg = buf.getvalue()
            panels.append(svg[svg.index("<svg ") :])
            plt.close(fig)
    buttons = "".join(
        f'<label style="color:{c}"><input type="checkbox" checked value="{g}"> {g} {name}</label>'
        for g, (name, c, *_) in STYLES.items()
    )
    html = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Development learning curves</title><style>body{font:16px system-ui;color:#192f49;max-width:1100px;margin:24px auto;padding:0 14px}nav{display:flex;flex-wrap:wrap;gap:15px;padding:16px;background:#f1f6fa;border-radius:10px}label,select{cursor:pointer;font-weight:600}svg{width:100%;height:auto}</style>
    <nav><select aria-label="Metric"><option>Mean error</option><option>Within 20 cm</option></select>"""
        + buttons
        + """</nav><main></main>
    <script>const charts="""
        + json.dumps(panels)
        + """;
    function refresh(){document.querySelector('main').innerHTML=charts[document.querySelector('select').selectedIndex];
    document.querySelectorAll('input').forEach(box=>{for(const key of ['main','detail'])document.getElementById(box.value+'-'+key).style.display=box.checked?'':'none'})}
    document.querySelector('nav').onchange=refresh;refresh()</script></html>"""
    )
    (OUT / "label_curves.html").write_text(html)


if __name__ == "__main__":
    main()
