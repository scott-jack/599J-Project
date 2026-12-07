"""Evaluation for the validation block (logistics/plans/2026-12-07_validation.md): per seed, then per condition.

  PYTHONPATH=. python scripts/eval_runs.py <run_dir> [<run_dir> ...] [--episodes 256] [--json out.json]
         [--compare LABEL_A LABEL_B]

Runs are grouped by a label read from each run's config:
  <condition>[-noinv][-<reward>] N<agents> start<start> v<view>   e.g. "A3-t-noinv N7 start0.42 v7"
(reward = common / svo / ia when shaped). Each run is rolled out for --episodes episodes with its own env
settings (scripts/diag_rollout.py), and reports, per seed:
  apples         apples eaten per agent per episode (the unit proposed for every table)
  lowest         apples of the lowest-earning agent per episode
  gini           Gini of the agents' apples per episode (0 = equal)
  river_held     1 if the seed holds the river, as in the earlier N=2 / N=7 write-ups: from TRAINING
                 metrics, the mean of pollution_bin_9 (pollution in the last tenth of the episode) over the
                 last --held-updates (10) updates is <= --held-max (0.5). The write-ups give no exact cutoff:
                 held seeds there sit at 0.41-0.46 and unheld ones at 0.77-0.87, so any cutoff in 0.47-0.76
                 gives the same calls.
  bin9_pollution that training value
  held_frac      evaluation: share of steps in [--held-from, end) with pollution below 0.4 (extra detail)
  clean_hits     dirt cells cleaned per agent per episode
  cleaners       agents averaging >= --cleaner-hits clean hits per episode (role structure)
Per label: IQM over seeds with a 95% percentile bootstrap CI (10,000 resamples of seeds), and the count of
seeds holding the river. --compare runs an exact two-sided rank-sum (Mann-Whitney) test on per-seed apples.

All other numbers come from evaluation rollouts.
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

THR = 0.4


def label_of(run_dir):
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "hydra", ".hydra", "config.yaml")))
    kw = cfg["ENV_KWARGS"]
    lab = cfg.get("CONDITION", "A0")
    if kw.get("remove_apple_counter"):
        lab += "-noinv"
    if kw.get("shared_rewards"):
        lab += "-common"
    elif kw.get("svo"):
        lab += "-svo"
    elif kw.get("inequity_aversion"):
        lab += "-ia"
    start = kw.get("initial_dirt_fraction")
    rng = kw.get("initial_dirt_fraction_range")
    start_s = f"U{rng[0]}-{rng[1]}" if rng else ("map" if start is None else f"{start}")
    if "RNN_HIDDEN" in cfg:
        lab = "LSTM-" + lab
    return f"{lab} N{kw.get('num_agents')} start{start_s} v{kw.get('obs_size')} g{cfg.get('GAMMA')} " \
           f"{float(cfg.get('TOTAL_TIMESTEPS', 0)):.0e}", cfg.get("SEED")


def gini_rows(x):
    """x: [E, N] non-negative -> Gini per row."""
    x = np.sort(x, axis=1)
    n = x.shape[1]
    cum = np.cumsum(x, axis=1)
    tot = cum[:, -1]
    g = (n + 1 - 2 * cum.sum(1) / np.maximum(tot, 1e-8)) / n
    return np.where(tot > 0, g, 0.0)


def training_bin9(run_dir, last):
    """Mean pollution_bin_9 over the last `last` training updates (None if not logged)."""
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "metrics.jsonl"))]
    v = [r["pollution_bin_9"] for r in rows[-last:] if r.get("pollution_bin_9") is not None]
    return float(np.mean(v)) if v else None


def seed_metrics(o, held_from, held_share, cleaner_hits):
    eaten = o["eaten_agent"].sum(1)  # [E, N] apples per agent per episode
    clean = o["clean_agent"].sum(1)
    p = o["pollution"]
    held_frac = float((p[:, held_from:] < THR).mean())
    return {
        "apples": float(eaten.mean()),
        "lowest": float(eaten.min(1).mean()),
        "gini": float(gini_rows(eaten).mean()),
        "held_frac": held_frac,
        "clean_hits": float(clean.mean()),
        "cleaners": int((clean.mean(0) >= cleaner_hits).sum()),
    }


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    k = int(np.floor(0.25 * n))
    return float(x[k:n - k].mean()) if n - 2 * k > 0 else float(x.mean())


def bootstrap_ci(x, stat=iqm, n=10000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    r = np.random.default_rng(seed)
    s = [stat(x[r.integers(0, len(x), len(x))]) for _ in range(n)]
    return (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)))


def exact_ranksum_p(a, b):
    """Exact two-sided p of the rank-sum statistic (all splits of the pooled values; ties get mid-ranks)."""
    pooled = np.concatenate([a, b])
    ranks = np.argsort(np.argsort(pooled, kind="stable"), kind="stable").astype(float) + 1
    for v in np.unique(pooled):  # mid-ranks for ties
        m = pooled == v
        ranks[m] = ranks[m].mean()
    obs = ranks[:len(a)].sum()
    mean = len(a) * (len(pooled) + 1) / 2
    stats = [ranks[list(c)].sum() for c in itertools.combinations(range(len(pooled)), len(a))]
    stats = np.asarray(stats)
    return float(np.mean(np.abs(stats - mean) >= abs(obs - mean) - 1e-9))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--held-from", type=int, default=500, help="first step counted for river held")
    ap.add_argument("--held-share", type=float, default=0.5, help="(unused; kept for older calls)")
    ap.add_argument("--held-updates", type=int, default=10, help="last training updates for river held")
    ap.add_argument("--held-max", type=float, default=0.5, help="bin-9 pollution at or below = river held")
    ap.add_argument("--cleaner-hits", type=float, default=10.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--compare", nargs=2, default=None, metavar=("LABEL_A", "LABEL_B"))
    args = ap.parse_args()

    per_seed = {}
    for run_dir in args.run_dirs:
        label, seed = label_of(run_dir)
        cond, env, params = load_run(run_dir)
        m = seed_metrics(rollout(cond, env, params, args.episodes, seed=0), args.held_from, args.held_share,
                         args.cleaner_hits)
        b9 = training_bin9(run_dir, args.held_updates)
        m.update(bin9_pollution=b9, river_held=None if b9 is None else int(b9 <= args.held_max),
                 seed=seed, run=os.path.basename(os.path.normpath(run_dir)))
        per_seed.setdefault(label, []).append(m)
        print(f"{label} s{seed}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                               for k, v in m.items() if k not in ("seed", "run")), flush=True)

    summary = {}
    print("\n== per condition (IQM over seeds, 95% bootstrap CI)")
    for label, rows in per_seed.items():
        s = {"seeds": len(rows), "river_held": f"{sum(r['river_held'] or 0 for r in rows)} of {len(rows)}"}
        for k in ("apples", "lowest", "gini", "held_frac", "clean_hits", "bin9_pollution"):
            v = [r[k] for r in rows if r[k] is not None]
            s[k] = {"iqm": iqm(v), "ci95": bootstrap_ci(v), "per_seed": v}
        summary[label] = s
        print(f"{label}: seeds {s['seeds']}, river held {s['river_held']}; " + "; ".join(
            f"{k} {s[k]['iqm']:.3g} [{s[k]['ci95'][0]:.3g}, {s[k]['ci95'][1]:.3g}]"
            for k in ("apples", "lowest", "gini", "held_frac")))
    if args.compare:
        a, b = ([r["apples"] for r in per_seed[lab]] for lab in args.compare)
        p = exact_ranksum_p(np.asarray(a), np.asarray(b))
        summary["compare"] = {"a": args.compare[0], "b": args.compare[1], "exact_ranksum_p_two_sided": p}
        print(f"\nexact rank-sum test on apples, {args.compare[0]} vs {args.compare[1]}: p = {p:.4f} (two-sided)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"per_seed": per_seed, "summary": summary, "settings": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
