"""Plot original development histories only. No model or optimizer is created."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

base = Path("runs/stage3/two-positions")
out = base / "validation"
study = base / "formal"
ledger = pd.read_csv(study / "formal.csv")
assert len(ledger) == 525
weights = json.loads((study / "study.json").read_text())["settings"]["physics"]
terms = ["position", "energy", "drr", "rotation"]
names = ["Position", "Energy", "DRR", "Rotation"]
colors = ["#17364e", "#bd6315", "#2166aa", "#794796"]
rows = []
for r in ledger[ledger.group == "E4"].itertuples():
    folder = study / f"s{r.seed}-n{r.budget:04d}-f{r.fold}-E4"
    h = pd.read_csv(folder / "history.csv").iloc[r.best_epoch - 1]
    parts = {k: h[k] * weights.get(k, 1.0) for k in terms}
    assert np.isclose(sum(parts.values()), h.total, rtol=1e-5)
    rows.append(dict(budget=r.budget, **parts))
v = pd.DataFrame(rows)
assert len(v) == 105 and (v.groupby("budget").size() == 15).all()
v = v.groupby("budget").mean()
v["total"] = v.sum(axis=1)
v.to_csv(out / "combined_terms.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), gridspec_kw={"width_ratios": [1, 1.2]})
fig.subplots_adjust(left=0.086, right=0.97, top=0.74, bottom=0.21, wspace=0.28)
fig.text(
    0.058,
    0.91,
    "What goes into the combined CNN’s loss?",
    fontsize=20,
    weight="bold",
    color=colors[0],
)
fig.text(
    0.06,
    0.845,
    "Original development study    /    E4    /    15 runs per budget    /    training averages at each selected epoch",
    fontsize=10,
    color="#425975",
)
x = np.arange(len(v))
bottom = np.zeros(len(x))
for i, k in enumerate(terms):
    axes[0].bar(x, v[k], bottom=bottom, color=colors[i], width=0.61, label=names[i])
    bottom += v[k].to_numpy()
    if i:
        axes[1].plot(x, v[k] * 1000, "o-", color=colors[i], label=names[i])
for ax in axes:
    ax.set_xticks(x, [str(n) for n in v.index], fontsize=9)
    ax.set_xlabel("Labeled positions", labelpad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe4ec")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1),
        ncol=4,
        frameon=False,
        fontsize=9,
        columnspacing=1,
    )
axes[0].set_ylabel("Weighted training loss (m)")
axes[1].set_ylabel("Physics penalties only (mm equivalent)")
axes[1].set_ylim(bottom=0)
fig.text(
    0.06,
    0.047,
    "The bar height is the sum of four weighted terms. The size of a penalty does not measure its effect on localization accuracy.",
    fontsize=9,
    color="#425975",
)
for ext in ("png", "pdf"):
    fig.savefig(out / f"combined_terms.{ext}", dpi=210)
