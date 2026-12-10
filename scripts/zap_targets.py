"""Who gets zapped? Per-agent zap analysis from evaluation rollouts (reputation block).

  PYTHONPATH=. python scripts/zap_targets.py <run_dir> [<run_dir> ...] [--episodes 64] [--json out.json]

For each run (any feedforward Cleanup run; reputation conditions show reputations, others do not):
  by role     agents that clean (>= 10 clean hits per episode) vs the rest: times zapped and zaps fired
              per agent per episode.
  by reputation  per step, the chance an agent is hit by a zap when its true clean reputation is zero
              vs above zero, split by whether it stands in the river zone (location confounds role:
              cleaners stand at the river, eaters in the orchard).
Free-riders being targeted would show as non-cleaners zapped more, and a higher hit rate at zero
reputation within the same zone, in real-reputation runs but not in the shuffled controls.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

CLEANER_HITS = 10.0
REP_ON = 1e-3


def analyse(o):
    zapped = o["zapped_agent"].astype(float)   # [E, T, N]
    fired = o["zap_agent"].astype(float)
    clean = o["clean_agent"].astype(float)
    rep = o["rep_agent"]
    river = o["river_agent"].astype(bool)
    cleaner = clean.sum(1).mean(0) >= CLEANER_HITS  # [N], role over all episodes
    per_ep = lambda x: x.sum(1).mean(0)  # [N] per agent per episode
    z, f = per_ep(zapped), per_ep(fired)
    res = {
        "cleaners": int(cleaner.sum()),
        "zapped_per_ep_cleaner": float(z[cleaner].mean()) if cleaner.any() else None,
        "zapped_per_ep_other": float(z[~cleaner].mean()) if (~cleaner).any() else None,
        "fired_per_ep_cleaner": float(f[cleaner].mean()) if cleaner.any() else None,
        "fired_per_ep_other": float(f[~cleaner].mean()) if (~cleaner).any() else None,
    }
    for zone_name, m in (("river", river), ("away", ~river)):
        for rep_name, r in (("rep0", rep <= REP_ON), ("rep_pos", rep > REP_ON)):
            sel = m & r
            res[f"hit_rate_{zone_name}_{rep_name}"] = float(zapped[sel].mean()) if sel.sum() >= 200 else None
            res[f"steps_{zone_name}_{rep_name}"] = int(sel.sum())
    return res


def fmt(x, d=3):
    return "  -  " if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = {}
    for run_dir in args.run_dirs:
        cond, env, params = load_run(run_dir)
        name = os.path.basename(os.path.normpath(run_dir))
        r = analyse(rollout(cond, env, params, args.episodes))
        r["condition"] = cond
        out[name] = r
        print(f"ZAP {cond:7s} {name[16:70]}")
        print(f"    cleaners {r['cleaners']}; zapped/agent/ep: cleaner {fmt(r['zapped_per_ep_cleaner'], 1)} "
              f"other {fmt(r['zapped_per_ep_other'], 1)}; zaps fired/agent/ep: cleaner {fmt(r['fired_per_ep_cleaner'], 1)} "
              f"other {fmt(r['fired_per_ep_other'], 1)}")
        print(f"    hit rate per step  river: rep 0 {fmt(r['hit_rate_river_rep0'], 4)}, rep>0 {fmt(r['hit_rate_river_rep_pos'], 4)}"
              f"   away: rep 0 {fmt(r['hit_rate_away_rep0'], 4)}, rep>0 {fmt(r['hit_rate_away_rep_pos'], 4)}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
