"""Probes on trained feedforward Cleanup runs (validation plan row 2), e.g. A3-t-noinv checkpoints.

  PYTHONPATH=. python scripts/probe_runs.py <run_dir> [<run_dir> ...] [--episodes 128]

Roles come from a baseline rollout: the cleaner is the agent with the most clean hits, the eater the
non-cleaner with the most apples. All probes reuse the baseline's random keys (common random numbers).
  1. Forced deviations (is the role split an equilibrium?)
     shirk      the cleaner's body runs the eater's network: does the ex-cleaner get fewer apples?
     volunteer  the eater's body runs the cleaner's network: does the ex-eater get fewer apples?
     "Holds if" both lower the deviator's apples.
  2. What the cleaner reads (suffix conditions only for the first)
     suffix_clean   the cleaner's suffix shows pollution 0.20 (a clean river) and everything else unchanged
     view_no_dirt   dirt is hidden in the cleaner's view (dirt cells shown as clean river bed)
     Clean hits of the cleaner and river held, against the baseline.
  3. Trigger sweeps (what makes the cleaner clean?)
     pollution sweep: the cleaner's suffix pollution fixed at each value -> its clean-action rate
     apple-count sweep (counter-visible runs): the cleaner's own apple-count channels fixed at each
     value -> its clean-action rate. A routine keyed to its own count reacts to this sweep; a
     cleaner that tracks the river reacts to the pollution sweep.
Observation channels (Cleanup, 19): 0-8 item one-hot without "empty" (channel = item id - 1: 5 river,
6 potential dirt, 7 dirt), 9 self, 10 other agent, 11-14 orientation, 15 picked up, 16-17 apple counts,
18 frozen (checked in tests/test_validation.py).
"""
import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402
from suffix.conditions import uses_suffix  # noqa: E402

CH_POT_DIRT, CH_DIRT, CH_SELF, CH_COUNT = 6, 7, 9, (16, 17)
THR = 0.4
HELD_FROM = 500


def summary(o):
    eaten = o["eaten_agent"].sum(1)  # [E, N]
    clean = o["clean_agent"].sum(1)
    held = float((o["pollution"][:, HELD_FROM:] < THR).mean())
    return eaten.mean(0), clean.mean(0), held


def clean_rate(o, agent):
    """Share of the agent's steps with a clean-beam hit (clean hits > 0)."""
    return float((o["clean_agent"][..., agent] > 0).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=128)
    args = ap.parse_args()
    E = args.episodes

    for run_dir in args.run_dirs:
        cond, env, params = load_run(run_dir)
        name = f"{os.path.basename(os.path.normpath(run_dir))} [{cond}]"
        base = rollout(cond, env, params, E)
        eaten, clean, held = summary(base)
        c = int(np.argmax(clean))
        others = [i for i in range(env.num_agents) if i != c]
        e = int(others[int(np.argmax(eaten[others]))])
        print(f"\n== {name}")
        print(f"  baseline: apples/agent {np.round(eaten, 1).tolist()}, clean hits/agent {np.round(clean, 1).tolist()}, "
              f"river held {held:.2f}; cleaner = agent {c}, eater = agent {e}")

        print("  1. forced deviations (deviator's apples per episode, baseline -> deviation; river held)")
        for label, dev, src in [("shirk: cleaner runs the eater's network", c, e),
                                ("volunteer: eater runs the cleaner's network", e, c)]:
            p2 = list(params)
            p2[dev] = params[src]
            d_eaten, d_clean, d_held = summary(rollout(cond, env, p2, E))
            print(f"     {label}: agent {dev} {eaten[dev]:.1f} -> {d_eaten[dev]:.1f} "
                  f"({'lower' if d_eaten[dev] < eaten[dev] else 'NOT lower'}); river held {held:.2f} -> {d_held:.2f}")

        print("  2. what the cleaner reads (cleaner clean hits per episode; river held)")
        probes = []
        if uses_suffix(cond):
            probes.append(("suffix_clean (pollution shown 0.20)",
                           dict(suffix_hook=lambda i, s: s.at[0].set(0.20) if i == c else s)))

        def hide_dirt(i, o):
            if i != c:
                return o
            return o.at[..., CH_POT_DIRT].add(o[..., CH_DIRT]).at[..., CH_DIRT].set(0)
        probes.append(("view_no_dirt (dirt hidden in its view)", dict(obs_hook=hide_dirt)))
        for label, hooks in probes:
            _, p_clean, p_held = summary(rollout(cond, env, params, E, **hooks))
            print(f"     {label}: clean hits {clean[c]:.1f} -> {p_clean[c]:.1f}; river held {held:.2f} -> {p_held:.2f}")

        print("  3. trigger sweeps (cleaner's share of steps with a clean hit)")
        print(f"     baseline: {clean_rate(base, c):.3f}")
        if uses_suffix(cond):
            row = []
            for v in (0.1, 0.3, 0.4, 0.5, 0.7):
                o = rollout(cond, env, params, E, suffix_hook=lambda i, s, v=v: s.at[0].set(v) if i == c else s)
                row.append(f"{v}: {clean_rate(o, c):.3f}")
            print("     suffix pollution fixed at  " + "; ".join(row))
        if not getattr(env, "remove_apple_counter", False):
            row = []
            for k in (0, 5, 10, 20, 40):
                def set_count(i, o, k=k):
                    if i != c:
                        return o
                    own = o[..., CH_SELF] > 0
                    for ch in CH_COUNT:
                        o = o.at[..., ch].set(jnp.where(own, k, o[..., ch]))
                    return o
                o = rollout(cond, env, params, E, obs_hook=set_count)
                row.append(f"{k}: {clean_rate(o, c):.3f}")
            print("     own apple count fixed at   " + "; ".join(row))
        else:
            print("     apple-count sweep skipped: the counter is hidden in this run")


if __name__ == "__main__":
    main()
