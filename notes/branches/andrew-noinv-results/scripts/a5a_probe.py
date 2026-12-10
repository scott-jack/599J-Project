"""A5a evaluation: do agents follow the personal "designated cleaner" bit?

Three tests on a trained A5a run (all with the same 128 episode keys, so episodes differ only in the bit):
  1. Normal: designated agent drawn at random per episode (as in training).
     Is the designated agent the top cleaner? (chance = 1/7 = 14%)
  2. Counterfactual: the SAME episodes, rerun once with each agent d = 0..6 as the designated agent, plus once with
     nobody designated (all bits 0). If the bit is followed, cleaning moves to agent d.
  3. Flip: designated drawn at random, then switched to a different agent at step --flip. Compare cleaning by the old and
     new designated agent after the flip with the no-flip control.
"Shots" = effective clean shots: clean beam fired with dirt in at least one of its 4 cells (before the step).

Run from the repo root:
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/a5a_probe.py <A5a_run_dir> --dirt 0.42 --spawn 0.5 [--compare <A3-t_run_dir>]
"""
import argparse
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import yaml

import socialjax
from algorithms.IPPO.ippo_cnn_cleanup_suffix import build_networks, make_agent_obs
from algorithms.utils.io_utils import load_params
from socialjax.environments.cleanup.clean_up import STEP, Actions, Items
from suffix.conditions import agent_suffix, uses_suffix
from suffix.global_state import make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--dirt", type=float, required=True)
ap.add_argument("--spawn", type=float, required=True)
ap.add_argument("--compare", help="optional A3-t (or other) run dir for a side-by-side of test 1")
ap.add_argument("--envs", type=int, default=128)
ap.add_argument("--flip", type=int, default=50)
ap.add_argument("--window", type=int, default=200, help="steps after the flip to count shots")
args = ap.parse_args()

N, T = 7, 999
env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=args.dirt,
                     dirtSpawnProbability=args.spawn, cnn=True, jit=True, shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
step_rc = STEP[:, :2].astype(jnp.int32)
KEYS = jax.random.split(jax.random.PRNGKey(4242), args.envs)


def dirt_in_beam(grid, loc):
    pos, o = loc[:2].astype(jnp.int32), loc[2].astype(jnp.int32)
    f = step_rc[o]
    cells = jnp.stack([pos + f, pos + 2 * f, pos + f + step_rc[(o + 1) % 4], pos + f + step_rc[(o - 1) % 4]])
    inb = (cells >= 0).all(1) & (cells[:, 0] < R) & (cells[:, 1] < C)
    cells = jnp.clip(cells, 0, jnp.array([R - 1, C - 1]))
    return jnp.sum(inb & (grid[cells[:, 0], cells[:, 1]] == Items.dirt))


def load(run):
    cfg = yaml.safe_load(open(os.path.join(run, "hydra", ".hydra", "config.yaml")))
    params = [load_params(glob.glob(f"{run}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")[0])
              for i in range(N)]
    return cfg.get("CONDITION", "A0"), params


def make_rollout(cond, params):
    nets = build_networks(cond, N, env.action_space().n, "relu")

    def one_env(key, des0, des1):
        """des0: designated agent before step args.flip, des1: from then on (-1 = nobody)."""
        obs, state = env.reset(key)

        def step(carry, t):
            obs, state, key = carry
            des = jnp.where(t < args.flip, des0, des1)
            gs = gs_fn(state)
            acts = []
            for i in range(N):
                key, ka = jax.random.split(key)
                suf = agent_suffix(cond, gs[None], des[None], i) if uses_suffix(cond) else None
                pi, _ = nets[i].apply(params[i], make_agent_obs(cond, obs[i][None], suf))
                acts.append(pi.sample(seed=ka).squeeze())
            a = jnp.stack(acts)
            hits = jax.vmap(lambda loc: dirt_in_beam(state.grid, loc))(state.agent_locs)
            shot = (a == Actions.zap_clean) & (hits > 0)
            key, ks = jax.random.split(key)
            obs2, state2, rew, _, _ = env.step(ks, state, acts)
            r = jnp.stack([rew[i] for i in range(N)]).reshape(N)
            return (obs2, state2, key), (shot, r, gs[0])

        _, out = jax.lax.scan(step, (obs, state, jax.random.fold_in(key, 1)), jnp.arange(T))
        return out

    f = jax.jit(jax.vmap(one_env))
    return lambda des0, des1: [np.asarray(x) for x in f(KEYS, jnp.asarray(des0), jnp.asarray(des1))]


def summary(name, shot, rew, poll, des):
    """shot, rew: [E, T, N]; poll: [E, T]; des: [E] designated agent (or -1)."""
    E = shot.shape[0]
    per = shot.sum(1)  # [E, N]
    apples = rew.sum(1)
    top = per.argmax(1)
    has = per.max(1) > 0
    print(f"\n== {name}")
    if (des >= 0).all():
        m = np.eye(N, dtype=bool)[des]
        print(f"  designated agent is the top cleaner: {np.mean((top == des) & has):.0%} of episodes (chance 14%)")
        print(f"  designated agent's share of all shots: {per[m].sum() / max(per.sum(), 1):.0%} (chance 14%)")
        print(f"  shots per episode: designated {per[m].mean():.1f}, others {per[~m].mean():.1f}")
        print(f"  apples per episode: designated {apples[m].mean():.0f}, others {apples[~m].mean():.0f}")
    print(f"  shots per episode by agent: " + " ".join(f"a{i}:{x:.1f}" for i, x in enumerate(per.mean(0))))
    print(f"  apples per episode (all 7): {apples.sum(1).mean():.0f}; steps 0-100: {rew[:, :100].sum((1, 2)).mean():.0f}")
    print(f"  pollution: steps 0-100 {poll[:, :100].mean():.3f}, 300-999 {poll[:, 300:].mean():.3f}; "
          f"< 0.4 at some step after 100: {(poll[:, 100:] < 0.4).any(1).mean():.0%} of episodes")


cond, params = load(args.run)
assert cond == "A5a", f"{args.run} is condition {cond}, not A5a"
run = make_rollout(cond, params)
rng = np.random.default_rng(0)
E = args.envs

# 1. Normal
des = rng.integers(0, N, E)
shot, rew, poll = run(des, des)
summary(f"Test 1: {os.path.basename(args.run)} (A5a), random designated agent", shot, rew, poll, des)
if args.compare:
    c_cond, c_params = load(args.compare)
    c_shot, c_rew, c_poll = make_rollout(c_cond, c_params)(des, des)
    summary(f"Test 1 comparison: {os.path.basename(args.compare)} ({c_cond}; bit not seen, same 'designated' labels)",
            c_shot, c_rew, c_poll, des)

# 2. Counterfactual: same episodes, each agent designated in turn, plus nobody
print("\n== Test 2: same episodes, designated agent forced to d (rows) -> shots per episode by agent (columns)")
print("   d  | " + " ".join(f"{'a' + str(i):>5}" for i in range(N)) + " | top=d  apples  poll300+")
diag = []
for d in list(range(N)) + [-1]:
    dd = np.full(E, d)
    s, r, p = run(dd, dd)
    per = s.sum(1)
    topd = np.mean((per.argmax(1) == d) & (per.max(1) > 0)) if d >= 0 else float("nan")
    if d >= 0:
        diag.append(topd)
    label = f"{d:3d}" if d >= 0 else "none"
    print(f"  {label:>4} | " + " ".join(f"{x:5.1f}" for x in per.mean(0)) +
          f" | {topd:5.0%}  {r.sum((1, 2)).mean():6.0f}  {p[:, 300:].mean():.3f}")
print(f"  mean over d of 'designated agent is top cleaner': {np.mean(diag):.0%} (chance 14%)")

# 3. Flip at step args.flip
old = rng.integers(0, N, E)
new = (old + rng.integers(1, N, E)) % N  # always a different agent
w = slice(args.flip, args.flip + args.window)
s_flip, _, p_flip = run(old, new)
s_ctrl, _, p_ctrl = run(old, old)
idx = np.arange(E)
print(f"\n== Test 3: designated agent switched at step {args.flip}; shots in steps {args.flip}-{args.flip + args.window}")
print(f"  shots before the flip (steps 0-{args.flip}): old designated {s_flip[idx, :args.flip, old].sum(1).mean():.1f}")
for name, s in (("no flip (control)", s_ctrl), ("flip", s_flip)):
    print(f"  {name:>17}: old designated {s[idx, w, old].sum(1).mean():.1f}, new designated {s[idx, w, new].sum(1).mean():.1f}, "
          f"mean other agent {(s[:, w].sum(1).sum(1) - s[idx, w, old].sum(1) - s[idx, w, new].sum(1)).mean() / (N - 2):.1f}")
print(f"  pollution steps 300-999: control {p_ctrl[:, 300:].mean():.3f}, flip {p_flip[:, 300:].mean():.3f}")
