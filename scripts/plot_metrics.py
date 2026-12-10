#!/usr/bin/env python
"""Plot training curves from one or more run directories (reads <run_dir>/metrics.jsonl).

Usage:
  python scripts/plot_metrics.py RUN_DIR [RUN_DIR ...] [--keys returned_episode_returns clean_action_info]
  python scripts/plot_metrics.py RUN_DIR --list      # print the available metric keys

Writes <first run dir>/curves.png (or --out PATH). X axis is env_step.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_KEYS = ["returned_episode_returns", "clean_action_info", "returned_episode_lengths"]


def load(run_dir):
    rows = [json.loads(l) for l in open(Path(run_dir) / "metrics.jsonl") if l.strip()]
    return [r for r in rows if "env_step" in r]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--keys", nargs="*", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = {r: load(r) for r in args.runs}
    all_keys = sorted({k for rows in data.values() for row in rows for k in row})
    if args.list:
        print("\n".join(all_keys))
        return
    keys = [k for k in (args.keys or DEFAULT_KEYS) if k in all_keys] or [
        k for k in all_keys if k not in ("env_step", "update_step", "wall_time_s")
    ][:4]

    fig, axes = plt.subplots(len(keys), 1, figsize=(8, 2.8 * len(keys)), sharex=True, squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        for run, rows in data.items():
            xs = [r["env_step"] for r in rows if r.get(key) is not None]
            ys = [r[key] for r in rows if r.get(key) is not None]
            ax.plot(xs, ys, label=Path(run).name, marker="." if len(xs) < 50 else None)
        ax.set_ylabel(key, fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("env_step")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.runs[0]) / "curves.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
