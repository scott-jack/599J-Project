"""Trigger probe: what makes the trained cleaner clean? At step --reset-t, change part of the situation and see
whether the cleaner goes back to cleaning like it does at the start of an episode.

Variants (same episodes and random keys up to the reset, so they differ only after it):
  none         no change (control)
  river        river reset to --reset-dirt random dirt cells (70 = the start value at 0.42); env time keeps running
  pos          ALL agents moved to random distinct spawn points, random orientation (river untouched)
  cleaner_pos  only the cleaner moved to a random free spawn point
  inv          every agent's apple count (agent_invs) set to 0. Agents SEE this: their own count is drawn in their
               own cell, and other agents carry an "has eaten" flag. At a real start all counts are 0.
  river+pos    river reset and all agents moved
  river+inv    river reset and apple counts set to 0
  pos+inv      all agents moved and apple counts set to 0
  restart      river + positions + apple counts + env time set back to 0 (no new dirt for 50 steps, time input 0).
               Should look exactly like a real start: a sanity check for the probe itself.
  A3-t-hunger only (its suffix carries recent apples / recent cleaning, see suffix/conditions.py):
  tracker      the recent-apples and recent-cleaning tracker set to 0 ("nobody has eaten or cleaned lately")
  river+tracker  both
  time / river+time (--time-variants): env time set back to 0 (time input 0; no new dirt for 50 steps), optionally
  with the river reset. Isolates time as a trigger for conditions that see it (A1, A3, A3-noinv).
  restart also resets the tracker. For A3-t-noinv / A3-t-hunger the apple counts are hidden from the agents, so
  "inv" should do nothing there (a check).
The cleaner = the agent with the most effective clean shots in steps 0-100 of the control.
"Shots" = clean beam fired with dirt in at least one of its 4 cells; "fire" = clean beam fired at all.

Run from the repo root (condition, and for A5a the designated draw, come from each run's config):
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/trigger_probe.py --dirt 0.42 --spawn 0.5 <run_dir> [<run_dir> ...]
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
from suffix.conditions import agent_suffix, draw_designated, init_tracker, update_tracker, uses_suffix, uses_tracker
from suffix.global_state import make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--dirt", type=float, required=True)
ap.add_argument("--spawn", type=float, required=True)
ap.add_argument("--reset-t", type=int, default=300)
ap.add_argument("--reset-dirt", type=int, default=70)
ap.add_argument("--envs", type=int, default=128)
ap.add_argument("--time-variants", action="store_true", help="also run the time-only reset variants")
ap.add_argument("--T", type=int, default=600, help="steps to simulate (episode is 1000; 600 is enough to see the reset)")
args = ap.parse_args()

N, T, RT = 7, args.T, args.reset_t
env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=args.dirt,
                     dirtSpawnProbability=args.spawn, cnn=True, jit=True, shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
step_rc = STEP[:, :2].astype(jnp.int32)
n_cells = len(env.POTENTIAL_DIRT) + len(env.DIRT)
SPAWNS = jnp.asarray(env.SPAWNS_PLAYERS)
AGENT_IDS = jnp.arange(N, dtype=jnp.int16) + len(Items)
KEYS = jax.random.split(jax.random.PRNGKey(77), args.envs)
# name -> (river, all positions, cleaner position, apple counts, time, tracker)
VARIANTS = {"none": (0, 0, 0, 0, 0, 0), "river": (1, 0, 0, 0, 0, 0), "pos": (0, 1, 0, 0, 0, 0),
            "cleaner_pos": (0, 0, 1, 0, 0, 0), "inv": (0, 0, 0, 1, 0, 0), "river+pos": (1, 1, 0, 0, 0, 0),
            "river+inv": (1, 0, 0, 1, 0, 0), "pos+inv": (0, 1, 0, 1, 0, 0), "restart": (1, 1, 0, 1, 1, 1)}
TRACKER_VARIANTS = {"tracker": (0, 0, 0, 0, 0, 1), "river+tracker": (1, 0, 0, 0, 0, 1)}
# 2026-12-04: env time only (inner_t back to 0: time input 0 and no new dirt for 50 steps). Run with --time-variants.
TIME_VARIANTS = {"time": (0, 0, 0, 0, 1, 0), "river+time": (1, 0, 0, 0, 1, 0)}


def dirt_in_beam(grid, loc):
    pos, o = loc[:2].astype(jnp.int32), loc[2].astype(jnp.int32)
    f = step_rc[o]
    cells = jnp.stack([pos + f, pos + 2 * f, pos + f + step_rc[(o + 1) % 4], pos + f + step_rc[(o - 1) % 4]])
    inb = (cells >= 0).all(1) & (cells[:, 0] < R) & (cells[:, 1] < C)
    cells = jnp.clip(cells, 0, jnp.array([R - 1, C - 1]))
    return jnp.sum(inb & (grid[cells[:, 0], cells[:, 1]] == Items.dirt))


def reset_river(state, key):
    labels = jnp.where(jnp.arange(n_cells) < args.reset_dirt, Items.dirt, Items.potential_dirt).astype(jnp.int16)
    labels = jax.random.permutation(key, labels)
    locs = state.potential_dirt_and_dirt_locs
    cur = state.grid[locs[:, 0], locs[:, 1]]
    is_water = (cur == Items.dirt) | (cur == Items.potential_dirt)  # do not overwrite an agent or beam on the cell
    grid = state.grid.at[locs[:, 0], locs[:, 1]].set(jnp.where(is_water, labels, cur))
    return state.replace(potential_dirt_and_dirt_label=labels, grid=grid)


def move_agents(state, key, mask):
    """Agents with mask[i] go to random spawn points not used by any agent that stays; random orientation."""
    k1, k2 = jax.random.split(key)
    cur = state.agent_locs.astype(jnp.int32)
    # spawn points occupied by agents that do not move
    occ = ((SPAWNS[:, None, :] == cur[None, :, :2]).all(-1) & ~mask[None, :]).any(1)
    score = jax.random.uniform(k1, (len(SPAWNS),)) + occ * 10.0  # free spawn points first, random order
    pick = SPAWNS[jnp.argsort(score)[:N]]
    order = jnp.cumsum(mask) - 1  # i-th moving agent gets the i-th picked spawn point
    new_rc = jnp.where(mask[:, None], pick[jnp.clip(order, 0, N - 1)], cur[:, :2])
    new_dir = jnp.where(mask, jax.random.randint(k2, (N,), 0, 4), cur[:, 2])
    new_locs = jnp.concatenate([new_rc, new_dir[:, None]], 1).astype(state.agent_locs.dtype)
    grid = state.grid.at[cur[:, 0], cur[:, 1]].set(jnp.int16(Items.empty))
    locs = state.potential_dirt_and_dirt_locs  # an agent may have stood on a river cell: restore its label
    grid = grid.at[locs[:, 0], locs[:, 1]].set(state.potential_dirt_and_dirt_label)
    grid = grid.at[env.RIVER[:, 0], env.RIVER[:, 1]].set(jnp.int16(Items.river))
    grid = grid.at[new_locs[:, 0], new_locs[:, 1]].set(AGENT_IDS)
    return state.replace(agent_locs=new_locs, reborn_locs=new_locs, grid=grid)


def load(run):
    cfg = yaml.safe_load(open(os.path.join(run, "hydra", ".hydra", "config.yaml")))
    params = [load_params(glob.glob(f"{run}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")[0])
              for i in range(N)]
    return cfg.get("CONDITION", "A0"), params


def make_run(cond, params):
    nets = build_networks(cond, N, env.action_space().n, "relu")

    def one_env(key, flags, cleaner):
        k0, kd, key = jax.random.split(key, 3)
        obs, state = env.reset(k0)
        designated = draw_designated(kd, 1, N)  # A5a only
        tracker = init_tracker(1, N)  # A3-t-hunger only

        def step(carry, t):
            obs, state, tracker, key = carry
            key, kr, kp, ka, ks = jax.random.split(key, 5)
            at = t == RT
            f = flags.astype(bool) & at
            state = jax.lax.cond(f[0], lambda s: reset_river(s, kr), lambda s: s, state)
            mask = jnp.where(f[1], jnp.ones(N, bool), jnp.where(f[2], jnp.arange(N) == cleaner, jnp.zeros(N, bool)))
            state = jax.lax.cond(mask.any(), lambda s: move_agents(s, kp, mask), lambda s: s, state)
            state = jax.lax.cond(f[3], lambda s: s.replace(agent_invs=jnp.zeros_like(s.agent_invs)), lambda s: s, state)
            state = jax.lax.cond(f[4], lambda s: s.replace(inner_t=jnp.zeros_like(s.inner_t)), lambda s: s, state)
            tracker = jax.tree_util.tree_map(lambda x: jnp.where(f[5], 0.0, x), tracker)
            # Observations must match the edited state.
            obs = jax.lax.cond(f.any(), lambda s: env.get_obs(s), lambda s: obs, state)
            gs = gs_fn(state)
            keys = jax.random.split(ka, N)
            acts = []
            for i in range(N):
                suf = agent_suffix(cond, gs[None], designated, i, tracker) if uses_suffix(cond) else None
                pi, _ = nets[i].apply(params[i], make_agent_obs(cond, obs[i][None], suf))
                acts.append(pi.sample(seed=keys[i]).squeeze())
            a = jnp.stack(acts)
            hits = jax.vmap(lambda loc: dirt_in_beam(state.grid, loc))(state.agent_locs)
            fire = a == Actions.zap_clean
            obs2, state2, rew, _, _ = env.step(ks, state, acts)
            r = jnp.stack([rew[i] for i in range(N)]).reshape(N)
            tracker = update_tracker(tracker, (r > 0)[None], (fire & (hits > 0))[None], jnp.zeros((1,), bool))
            return (obs2, state2, tracker, key), (fire & (hits > 0), fire, r, gs[0], gs[2])

        _, out = jax.lax.scan(step, (obs, state, tracker, key), jnp.arange(T))
        return out

    f = jax.jit(jax.vmap(one_env, in_axes=(0, None, None)))
    return lambda flags, cleaner: [np.asarray(x) for x in f(KEYS, jnp.asarray(flags, jnp.int32), jnp.int32(cleaner))]


WIN = {"0-100 (start)": slice(0, 100), f"{RT - 100}-{RT}": slice(RT - 100, RT), f"{RT}-{RT + 100}": slice(RT, RT + 100),
       f"{RT + 100}-{min(RT + 300, T)}": slice(RT + 100, min(RT + 300, T))}

for run in args.runs:
    cond, params = load(run)
    run_fn = make_run(cond, params)
    shot0, *_ = run_fn(VARIANTS["none"], 0)
    cleaner = int(np.argmax(shot0[:, :100].sum((0, 1))))
    print(f"\n######## {os.path.basename(run)}  (condition {cond}; cleaner = agent {cleaner}; "
          f"{args.envs} episodes; reset at step {RT})", flush=True)
    print(f"  {'variant':>13} {'steps':>14} | {'cleaner shots':>13} {'cleaner fire':>12} {'other shots':>11} | "
          f"{'near river':>10} {'pollution':>9} {'<0.4 any':>8} | {'apples (all)':>12}")
    variants = {**VARIANTS, **(TRACKER_VARIANTS if uses_tracker(cond) else {}), **(TIME_VARIANTS if args.time_variants else {})}
    for vname, flags in variants.items():
        shot, fire, rew, poll, river = run_fn(flags, cleaner)
        others = [i for i in range(N) if i != cleaner]
        for wname, s in WIN.items():
            if vname != "none" and s.start < RT:
                continue  # identical to the control before the reset
            print(f"  {vname:>13} {wname:>14} | {shot[:, s, cleaner].sum(1).mean():13.1f} {fire[:, s, cleaner].mean():12.3f} "
                  f"{shot[:, s][:, :, others].sum(1).mean():11.1f} | {river[:, s].mean():10.2f} {poll[:, s].mean():9.3f} "
                  f"{(poll[:, s] < 0.4).any(1).mean():8.0%} | {rew[:, s].sum((1, 2)).mean():12.1f}", flush=True)
