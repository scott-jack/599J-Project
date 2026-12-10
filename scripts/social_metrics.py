"""Social outcome metrics of Perolat et al. (2017, Sec. 2.3), as also reported by Hughes et al. (2018),
from evaluation rollouts of trained Cleanup runs.

  PYTHONPATH=. python scripts/social_metrics.py <run_dir> [<run_dir> ...] [--episodes 128] [--json out.json]

Per episode, with R_i the return of agent i over the episode of T steps:
  U  efficiency     sum_i R_i / T
  E  equality       1 - sum_i sum_j |R_i - R_j| / (2 N sum_i R_i)   (1 - Gini; undefined when sum_i R_i = 0)
  S  sustainability (1/N) sum_i t_i, with t_i the mean step at which agent i receives a reward
                    (averaged over the agents that receive any reward; undefined if none does)
  P  peace          (N T - number of tagged agent-steps) / T
Choices for this environment (state them in the paper):
  - R_i counts apples eaten (the environment's +1 per apple), not the training reward. Under a shared
    group reward every agent is trained on the group's total; the metrics still use apples eaten, so
    they describe who actually ate, which is what Perolat et al. measure with individual rewards.
  - Cleanup in SocialJax has no time-out: a zapped agent is moved to a spawn point on the next step.
    P counts each zap hit as one tagged agent-step (the original counts time-out steps).
Each metric is averaged over the episodes where it is defined. Same random keys as the other rollouts.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402


def episode_metrics(eaten, zapped):
    """eaten, zapped: [T, N] per-agent apples eaten / zap hits at each step of one episode."""
    T, N = eaten.shape
    R = eaten.sum(0)
    total = R.sum()
    U = total / T
    E = 1 - np.abs(R[:, None] - R[None, :]).sum() / (2 * N * total) if total > 0 else np.nan
    t = np.arange(1, T + 1)[:, None]
    has = R > 0
    S = ((eaten * t).sum(0)[has] / R[has]).mean() if has.any() else np.nan
    P = (N * T - zapped.sum()) / T
    return U, E, S, P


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
        o = rollout(cond, env, params, args.episodes)
        eaten, zapped = np.asarray(o["eaten_agent"], float), np.asarray(o["zapped_agent"], float)
        m = np.array([episode_metrics(eaten[e], zapped[e]) for e in range(eaten.shape[0])])  # [E, 4]
        res = {k: (float(np.nanmean(m[:, i])) if np.isfinite(m[:, i]).any() else None)
               for i, k in enumerate(("U", "E", "S", "P"))}
        res.update(condition=cond, n_agents=int(env.num_agents), T=int(eaten.shape[1]),
                   episodes_with_reward=int(np.isfinite(m[:, 1]).sum()))
        out[name] = res
        print(f"SOCIAL {cond:7s} {name[16:72]}  U {res['U']:.3f}  E {res['E'] if res['E'] is None else round(res['E'], 3)}  "
              f"S {res['S'] if res['S'] is None else round(res['S'], 1)}  P {res['P']:.3f}", flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
