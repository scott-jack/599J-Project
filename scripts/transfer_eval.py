"""Transfer test: evaluate trained policies at fixed start pollution levels they were not trained on.

  PYTHONPATH=. python scripts/transfer_eval.py <run_dir> [...] [--levels 0.2 0.25 ... 0.6] [--episodes 32]
         [--json out.json]

For each run and each start level (the episode starts with that fraction of the river polluted, every
episode), runs the trained agents unchanged and reports:
  held       share of steps from step 500 on with pollution below the apple growth threshold (0.4)
  late       mean pollution over the last 100 steps
  apples     apples eaten per agent per episode
  top_clean  cleaning hits per episode of the agent that cleans most
Question: policies trained with the orchard dead at the start (0.40-0.50) learn to keep the river clean;
policies trained with it healthy (0.25-0.35) do not. Is the difference in what was learned, or in what the
information is worth? If the first group still keeps the river clean from a healthy start, the behaviour
transfers and the failure is one of learning.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

THR = 0.4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6])
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = json.load(open(args.json)) if args.json and os.path.exists(args.json) else {}
    for run_dir in args.run_dirs:
        name = os.path.basename(os.path.normpath(run_dir))
        out.setdefault(name, {})
        for lv in args.levels:
            key = f"{lv:.2f}"
            if key in out[name]:
                continue
            cond, env, params = load_run(run_dir, dirt_override=lv)
            o = rollout(cond, env, params, args.episodes)
            p = o["pollution"]
            clean = o["clean_agent"].sum(1)  # [E, N]
            r = dict(start=float(p[:, 0].mean()), held=float((p[:, 500:] < THR).mean()),
                     late=float(p[:, -100:].mean()), apples=float(o["eaten_agent"].sum(1).mean()),
                     top_clean=float(clean.mean(0).max()), all_clean=float(clean.sum(1).mean()))
            out[name][key] = r
            print(f"TRANSFER {cond:5s} {name[16:70]} level {key} start {r['start']:.2f}  held {r['held']:.2f}  "
                  f"late {r['late']:.2f}  apples {r['apples']:6.1f}  top_clean {r['top_clean']:5.0f}", flush=True)
            if args.json:  # save as we go, so a long run can be resumed
                json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
