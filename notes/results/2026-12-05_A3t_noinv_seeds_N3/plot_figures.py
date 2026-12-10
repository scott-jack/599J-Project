"""Training curves and per-agent rewards for the 2026-12-05 A3-t-noinv runs (N=7 seeds 0-2, N=3 seed 0)."""
import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = "results_local/runpod_2026-12-05/runs"
OUT = sys.argv[1]
SERIES = [  # (label, glob, num_agents, color) - fixed categorical order
    ("N=7 seed 0", "*A3-t-noinv_s0_start042_1e8_*", 7, "#257de0"),
    ("N=7 seed 1", "*A3-t-noinv_s1_start042_1e8_*", 7, "#f47230"),
    ("N=7 seed 2", "*A3-t-noinv_s2_start042_1e8_*", 7, "#00b894"),
    ("N=3 seed 0", "*A3-t-noinv_s0_n3_start042_1e8_*", 3, "#f2a600"),
]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})


def load(pattern):
    d = glob.glob(f"{RUNS}/{pattern}")[0]
    rows = [json.loads(l) for l in open(f"{d}/metrics.jsonl") if l.strip()]
    return [r for r in rows if "env_step" in r]


def smooth(y, k=5):
    y = np.asarray(y, float)
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


data = [(lab, load(g), n, c) for lab, g, n, c in SERIES]

# Figure 1: curves
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
panels = [
    ("Apples per agent per episode", lambda r, n: r["collective_return"] * 1000 / n / n),
    ("Late-episode pollution (tenths 6-10)", lambda r, n: np.mean([r[f"pollution_bin_{i}"] for i in range(5, 10)])),
    ("Effective clean shots per episode (all agents)", lambda r, n: r["effective_clean_shots_per_agent"] * n),
]
for ax, (title, f) in zip(axes, panels):
    for lab, rows, n, c in data:
        x = np.array([r["env_step"] for r in rows]) / 1e6
        y = smooth([f(r, n) for r in rows])
        ax.plot(x, y, color=c, lw=2, label=lab)
    ax.set_title(title, color=TXT, loc="left", fontsize=11)
    ax.set_xlabel("env steps (millions)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
axes[1].axhline(0.4, color=TXT2, lw=1, ls="--")
axes[1].text(55, 0.41, "apple growth stops at 0.4", color=TXT2, fontsize=9)
axes[0].legend(frameon=False, loc="upper left", fontsize=9)
fig.suptitle("A3-t-noinv, start pollution 0.42, 1e8 steps (5-update moving average). N=7: 3 seeds; N=3: 1 seed",
             color=TXT, x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/curves_A3t_noinv_N7_N3_1e8.png", dpi=150)

# Figure 2: per-agent apples, last 10 updates
fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
for ax, (lab, rows, n, c) in zip(axes, data):
    last = rows[-10:]
    v = [np.mean([r[f"return_agent_{k}"] for r in last]) / n for k in range(n)]
    cleaner = int(np.argmin(v))
    bars = ax.bar(range(n), v, color=[c] * n, width=0.8, edgecolor="white", linewidth=2)
    for k, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{v[k]:.0f}", ha="center", color=TXT, fontsize=8.5)
    names = {cleaner: "\ncleaner"}
    if n == 3:
        names = {2: "\nmain cleaner", 1: "\npart-time cleaner"}
    ax.set_xticks(range(n), [f"a{k}" + names.get(k, "") for k in range(n)])
    ax.set_title(lab, color=TXT, loc="left", fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
axes[0].set_ylabel("apples per episode")
fig.suptitle("Apples per agent per episode at the end of training (mean of the last 10 updates)", color=TXT, x=0.01,
             ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/per_agent_apples_A3t_noinv_1e8.png", dpi=150)
print("ok")
