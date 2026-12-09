"""Figures for the 2026-12-06 seed comparison: A3-t-noinv vs A3-noinv vs A0-noinv, seeds 0-5, N=7, 1e8.

Run from the repo root: python logistics/results/2026-12-06_seeds_0-5/plot_figures.py
"""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOTS = ["results_local/runpod_2026-12-04/runs", "results_local/runpod_2026-12-05/runs",
         "results_local/runpod_2026-12-06/runs"]
OUT = "logistics/results/2026-12-06_seeds_0-5"
CONDS = [("A3-t-noinv", "#257de0"), ("A3-noinv", "#f47230"), ("A0-noinv", "#00b894")]  # fixed order
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def load(cond, s):
    d = [d for r in ROOTS for d in glob.glob(f"{r}/*_{cond}_s{s}_start042_1e8_*")][0]
    rows = [json.loads(l) for l in open(f"{d}/metrics.jsonl") if l.strip()]
    return [r for r in rows if "env_step" in r]


def smooth(y, k=5):
    y = np.asarray(y, float)
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


late = lambda r: np.mean([r[f"pollution_bin_{i}"] for i in range(5, 10)])
apples = lambda r: r["collective_return"] * 1000 / 7

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ci, (cond, c) in enumerate(CONDS):
    finals = []
    for s in range(6):
        rows = load(cond, s)
        x = np.array([r["env_step"] for r in rows]) / 1e6
        axes[0].plot(x, smooth([late(r) for r in rows]), color=c, lw=1.5, alpha=0.9, label=cond if s == 0 else None)
        axes[1].plot(x, smooth([apples(r) for r in rows]), color=c, lw=1.5, alpha=0.9)
        finals.append(np.mean([apples(r) for r in rows[-10:]]))
    xs = ci + np.linspace(-0.15, 0.15, 6)
    axes[2].scatter(xs, finals, s=64, color=c, edgecolor="white", linewidth=2, zorder=3)
    for s, (xx, v) in enumerate(zip(xs, finals)):
        if cond == "A3-noinv":  # the only condition whose seeds split
            axes[2].text(xx + 0.06, v, f"s{s}", fontsize=7.5, color=TXT2, va="center")
axes[0].axhline(0.4, color=TXT2, lw=1, ls="--", label="0.4: apple growth stops")
axes[0].set_title("Late-episode pollution (tenths 6-10)", color=TXT, loc="left", fontsize=11)
axes[1].set_title("Apples per episode, all 7 agents", color=TXT, loc="left", fontsize=11)
axes[2].set_title("Apples per episode at the end (last 10 updates)", color=TXT, loc="left", fontsize=11)
for ax in axes[:2]:
    ax.set_xlabel("env steps (millions)")
axes[2].set_xticks(range(3), [c for c, _ in CONDS])
axes[2].set_xlim(-0.5, 2.5)
for ax in axes:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4, fontsize=10)
fig.suptitle("N=7, start pollution 0.42, 1e8 steps, seeds 0-5 (5-update moving average)", color=TXT, x=0.01,
             ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(f"{OUT}/seeds_0-5_three_conditions.png", dpi=150)
print("ok")
