"""Per-episode rollouts for Fig. 2 (the equilibrium), saved as .npz for scripts/paper_figures.py.

  PYTHONPATH=. python scripts/fig2_rollouts.py <run_dir> [<run_dir> ...] [--episodes 128] [--out eval/fig2]

Per run (shared-information runs; same random keys in every rollout, as in probe_runs.py):
  base        per-episode apples and clean hits of every agent [E, N]; roles as in probe_runs.py
              (cleaner = most clean hits, eater = non-cleaner with the most apples)
  shirk       cleaner's body runs the eater's network: per-episode apples of the cleaner's body [E]
  volunteer   eater's body runs the cleaner's network: per-episode apples of the eater's body [E]
  told_clean  the river pollution in the cleaner's shared information is fixed at TOLD for the whole
              episode (the true river, its view and the other agents are unchanged)
  For base and told_clean: true river pollution per step [E, T] and the cleaner's clean hits per step [E, T].
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

TOLD = 0.1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--out", default="eval/fig2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    E = args.episodes
    for run_dir in args.run_dirs:
        name = os.path.basename(os.path.normpath(run_dir))
        cond, env, params = load_run(run_dir)
        base = rollout(cond, env, params, E)
        apples = np.asarray(base["eaten_agent"]).sum(1)  # [E, N]
        clean = np.asarray(base["clean_agent"]).sum(1)
        c = int(np.argmax(clean.mean(0)))
        others = [i for i in range(env.num_agents) if i != c]
        e = int(others[int(np.argmax(apples.mean(0)[others]))])
        dev = {}
        for key, body, src in (("shirk", c, e), ("volunteer", e, c)):
            p2 = list(params)
            p2[body] = params[src]
            dev[key] = np.asarray(rollout(cond, env, p2, E)["eaten_agent"]).sum(1)[:, body]
        told = rollout(cond, env, params, E, suffix_hook=lambda i, s: s.at[0].set(TOLD) if i == c else s)
        np.savez_compressed(
            os.path.join(args.out, f"{name}.npz"),
            cleaner=c, eater=e, told_value=TOLD,
            apples=apples, clean=clean, shirk=dev["shirk"], volunteer=dev["volunteer"],
            pollution_base=np.asarray(base["pollution"], np.float32),
            pollution_told=np.asarray(told["pollution"], np.float32),
            cleaner_clean_base=np.asarray(base["clean_agent"])[..., c].astype(np.int16),
            cleaner_clean_told=np.asarray(told["clean_agent"])[..., c].astype(np.int16),
            apples_told=np.asarray(told["eaten_agent"]).sum(1),
        )
        print(f"FIG2 {name}: cleaner {c} ({clean.mean(0)[c]:.0f} hits, {apples.mean(0)[c]:.0f} apples), "
              f"eater {e}; shirk {apples.mean(0)[c]:.0f}->{dev['shirk'].mean():.0f}, "
              f"volunteer {apples.mean(0)[e]:.0f}->{dev['volunteer'].mean():.0f}; "
              f"told clean: cleaner hits {clean.mean(0)[c]:.0f}->{np.asarray(told['clean_agent'])[..., c].sum(1).mean():.0f}, "
              f"late pollution {np.asarray(base['pollution'])[:, 900:].mean():.2f}->{np.asarray(told['pollution'])[:, 900:].mean():.2f}",
              flush=True)


if __name__ == "__main__":
    main()
