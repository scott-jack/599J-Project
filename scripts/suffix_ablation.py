"""Which shared input carries the effect? Per-input ablations on trained shared-information runs (A3-t).

  PYTHONPATH=. python scripts/suffix_ablation.py <run_dir> [<run_dir> ...] [--episodes 128] [--json out.json]

The shared information is three numbers: river pollution, the orchard's apple level, and the share of agents
at the river. Each ablation holds one of them (or all three) at its average value from the unablated rollout,
for every agent and every step. The input keeps a typical value but carries no information about the episode.
All rollouts reuse the same random keys. Reported per rollout: river held (share of steps 500-999 with
pollution below 0.4), late pollution (steps 900-999), apples per agent per episode, and the clean hits of
the agent that cleans most.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

INPUTS = (("pollution", 0, "pollution"), ("apples", 1, "apples_gs"), ("agents_at_river", 2, "at_river"))


def summary(o):
    p = np.asarray(o["pollution"])
    clean = np.asarray(o["clean_agent"]).sum(1).mean(0)
    return dict(held=float((p[:, 500:] < 0.4).mean()), late_pollution=float(p[:, 900:].mean()),
                apples_per_agent=float(np.asarray(o["eaten_agent"]).sum(1).mean()),
                top_cleaner_hits=float(clean.max()), clean_hits_total=float(clean.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = {}
    for run_dir in args.run_dirs:
        name = os.path.basename(os.path.normpath(run_dir))
        cond, env, params = load_run(run_dir)
        base = rollout(cond, env, params, args.episodes)
        means = {k: float(np.asarray(base[key]).mean()) for k, _, key in INPUTS}
        res = {"means": means, "none": summary(base)}
        for k, idx, _ in INPUTS:
            o = rollout(cond, env, params, args.episodes, suffix_hook=lambda i, s, idx=idx, v=means[k]: s.at[idx].set(v))
            res[k] = summary(o)
        def all_fixed(i, s):
            for k, idx, _ in INPUTS:
                s = s.at[idx].set(means[k])
            return s
        res["all"] = summary(rollout(cond, env, params, args.episodes, suffix_hook=all_fixed))
        out[name] = res
        print(f"ABL {name}  means {({k: round(v, 3) for k, v in means.items()})}")
        for k in ("none", "pollution", "apples", "agents_at_river", "all"):
            r = res[k]
            print(f"    {k:16s} held {r['held']:.2f}  late pollution {r['late_pollution']:.2f}  "
                  f"apples/agent {r['apples_per_agent']:6.1f}  top cleaner hits {r['top_cleaner_hits']:6.1f}", flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
