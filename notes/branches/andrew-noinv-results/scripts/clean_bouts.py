"""Cleaning bouts per agent: does any agent clean in two or more separate bouts per episode, and does a later bout
follow a respawn (getting zapped sends the agent back to a spawn point, like the start of an episode)?

An "effective shot" = the agent fires the clean beam and at least one of the 4 beam cells holds dirt before the step.
A "bout" = a run of effective shots with gaps shorter than --gap steps. A bout "follows a respawn" if the agent
respawned (position jump > 1 cell) within --after steps before the bout's first shot.

Run from the repo root (seed and condition come from each run's config):
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/clean_bouts.py --dirt 0.42 --spawn 0.5 <run_dir> [<run_dir> ...]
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
from suffix.conditions import apply_condition, uses_suffix
from suffix.global_state import make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--dirt", type=float, required=True)
ap.add_argument("--spawn", type=float, required=True)
ap.add_argument("--envs", type=int, default=128)
ap.add_argument("--gap", type=int, default=30)
ap.add_argument("--after", type=int, default=50)
args = ap.parse_args()

N, T = 7, 999
env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=args.dirt,
                     dirtSpawnProbability=args.spawn, cnn=True, jit=True, shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
step_rc = STEP[:, :2].astype(jnp.int32)


def dirt_in_beam(grid, loc):
    pos, o = loc[:2].astype(jnp.int32), loc[2].astype(jnp.int32)
    f = step_rc[o]
    cells = jnp.stack([pos + f, pos + 2 * f, pos + f + step_rc[(o + 1) % 4], pos + f + step_rc[(o - 1) % 4]])
    inb = (cells >= 0).all(1) & (cells[:, 0] < R) & (cells[:, 1] < C)
    cells = jnp.clip(cells, 0, jnp.array([R - 1, C - 1]))
    return jnp.sum(inb & (grid[cells[:, 0], cells[:, 1]] == Items.dirt))


def rollout(cond, params):
    nets = build_networks(cond, N, env.action_space().n, "relu")

    def one_env(key):
        key, k0 = jax.random.split(key)
        obs, state = env.reset(k0)

        def step(carry, _):
            obs, state, key = carry
            suf = apply_condition(cond, gs_fn(state)) if uses_suffix(cond) else None
            acts = []
            for i in range(N):
                key, ka = jax.random.split(key)
                o = make_agent_obs(cond, obs[i][None], suf[None] if suf is not None else None)
                pi, _ = nets[i].apply(params[i], o)
                acts.append(pi.sample(seed=ka).squeeze())
            a = jnp.stack(acts)
            hits = jax.vmap(lambda loc: dirt_in_beam(state.grid, loc))(state.agent_locs)
            eff = (a == Actions.zap_clean) & (hits > 0)
            key, ks = jax.random.split(key)
            obs2, state2, rew, _, _ = env.step(ks, state, acts)
            jump = jnp.abs(state2.agent_locs[:, :2].astype(jnp.int32) - state.agent_locs[:, :2].astype(jnp.int32)).sum(1) > 1
            r = jnp.stack([rew[i] for i in range(N)]).reshape(N)
            return (obs2, state2, key), (eff, jump, r)

        _, out = jax.lax.scan(step, (obs, state, key), None, length=T)
        return out

    keys = jax.random.split(jax.random.PRNGKey(2024), args.envs)
    return [np.asarray(x) for x in jax.jit(jax.vmap(one_env))(keys)]  # each [E, T, N]


def bouts(shots):
    """shots: bool[T] -> list of (start, end) of runs of shots with gaps < args.gap."""
    t = np.flatnonzero(shots)
    if len(t) == 0:
        return []
    out, s, prev = [], t[0], t[0]
    for x in t[1:]:
        if x - prev >= args.gap:
            out.append((s, prev)); s = x
        prev = x
    out.append((s, prev))
    return out


for run in args.runs:
    cfg = yaml.safe_load(open(os.path.join(run, "hydra", ".hydra", "config.yaml")))
    cond = cfg.get("CONDITION", "A0")
    params = [load_params(glob.glob(f"{run}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")[0])
              for i in range(N)]
    eff, jump, rew = rollout(cond, params)
    E = eff.shape[0]
    shots_per_agent = eff.sum((0, 1)) / E
    cleaner = int(np.argmax(shots_per_agent))
    n_bouts = np.zeros((E, N), int)
    later, later_resp, later_start = 0, 0, []
    for e in range(E):
        for i in range(N):
            b = bouts(eff[e, :, i])
            n_bouts[e, i] = len(b)
            for (s, _) in b[1:]:
                later += 1
                later_start.append(s)
                later_resp += bool(jump[e, max(0, s - args.after):s, i].any())
    print(f"\n== {os.path.basename(run)}  (condition {cond}, {E} episodes, gap {args.gap}, respawn window {args.after})")
    print("  effective clean shots per episode, by agent: " + " ".join(f"a{i}:{x:.1f}" for i, x in enumerate(shots_per_agent)))
    print("  apples per episode, by agent:                " + " ".join(f"a{i}:{x:.0f}" for i, x in enumerate(rew.sum(1).mean(0))))
    print("  respawns per episode, by agent:              " + " ".join(f"a{i}:{x:.1f}" for i, x in enumerate(jump.sum(1).mean(0))))
    print(f"  main cleaner: agent {cleaner}. Its bouts per episode: mean {n_bouts[:, cleaner].mean():.2f}; "
          f"episodes with >= 2 bouts: {(n_bouts[:, cleaner] >= 2).mean():.0%}, >= 3: {(n_bouts[:, cleaner] >= 3).mean():.0%}")
    print(f"  episodes where ANY agent has >= 2 bouts: {(n_bouts >= 2).any(1).mean():.0%}")
    if later:
        ls = np.array(later_start)
        print(f"  later bouts (2nd, 3rd, ...; all agents): {later / E:.2f} per episode; {later_resp / later:.0%} start within "
              f"{args.after} steps after that agent respawned; start step median {np.median(ls):.0f} "
              f"(25-75%: {np.percentile(ls, 25):.0f}-{np.percentile(ls, 75):.0f})")
    else:
        print("  later bouts: none")
