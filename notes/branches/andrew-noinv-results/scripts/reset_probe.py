"""River-reset probe: does the trained cleaner go back to cleaning when the river is made fixable again?

At step RESET_T the river is set back to exactly --reset-dirt dirt cells (random cells), like a fresh start.
Variants (same episodes and same random keys up to RESET_T, so they differ only after it):
  none        no change (control)
  river       river reset at RESET_T; env time keeps running
  river+time  (A3 only) river reset, and the A3 time input is shifted so it reads (t - RESET_T)/1000,
              i.e. the policy is told "early episode". The env itself is unchanged.

Prints per-variant stats over many episodes, with the cleaner (agent with most clean actions in steps 0-100
of the control) reported separately, and renders one GIF per variant around the reset.

Run from the repo root:
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/reset_probe.py --a0 <A0_run_dir> --a3 <A3_run_dir> --dirt 0.42 --out <dir>
"""
import argparse
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

import socialjax
from algorithms.utils.io_utils import load_params
from algorithms.IPPO.ippo_cnn_cleanup_suffix import build_networks, make_agent_obs
from socialjax.environments.cleanup.clean_up import Actions, Items
from suffix.global_state import TIME_INDEX, make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("--a0", required=True)
ap.add_argument("--a3", required=True)
ap.add_argument("--dirt", type=float, required=True, help="initial_dirt_fraction used in training")
ap.add_argument("--spawn", type=float, required=True, help="dirtSpawnProbability used in training (0.5 before 2026-12-04, then 0.7)")
ap.add_argument("--reset-t", type=int, default=300)
ap.add_argument("--reset-dirt", type=int, default=70, help="dirt cells after the reset (70 = start value at 0.42)")
ap.add_argument("--envs", type=int, default=128)
ap.add_argument("--gif-from", type=int, default=280)
ap.add_argument("--gif-frames", type=int, default=160)
ap.add_argument("--out", default="reset_probe_out")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

N, T, RT = 7, 999, args.reset_t
env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7,
                     initial_dirt_fraction=args.dirt, dirtSpawnProbability=args.spawn, cnn=True, jit=True,
                     shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
n_cells = len(env.POTENTIAL_DIRT) + len(env.DIRT)


def load(run_dir):
    out = []
    for i in range(N):
        f = glob.glob(f"{run_dir}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")
        assert len(f) == 1, f
        out.append(load_params(f[0]))
    return out


def reset_river(state, key):
    """Exactly reset_dirt random dirt-capable cells become dirt, the rest clean; grid updated to match."""
    labels = jnp.where(jnp.arange(n_cells) < args.reset_dirt, Items.dirt, Items.potential_dirt).astype(jnp.int16)
    labels = jax.random.permutation(key, labels)
    locs = state.potential_dirt_and_dirt_locs
    cur = state.grid[locs[:, 0], locs[:, 1]]
    is_water = (cur == Items.dirt) | (cur == Items.potential_dirt)  # do not overwrite an agent or beam on the cell
    grid = state.grid.at[locs[:, 0], locs[:, 1]].set(jnp.where(is_water, labels, cur))
    return state.replace(potential_dirt_and_dirt_label=labels, grid=grid)


def make_policy(cond, params, fake_time):
    nets = build_networks(cond, N, env.action_space().n, "relu")

    def act(obs, state, key):
        suf = gs_fn(state)
        if fake_time:
            t = state.inner_t
            shifted = jnp.where(t >= RT, (t - RT) / 1000.0, t / 1000.0)
            suf = suf.at[TIME_INDEX].set(shifted.astype(jnp.float32))
        keys = jax.random.split(key, N)
        acts = []
        for i in range(N):
            pi, _ = nets[i].apply(params[i], make_agent_obs(cond, obs[i][None], suf[None] if cond == "A3" else None))
            acts.append(pi.sample(seed=keys[i]).squeeze())
        return jnp.stack(acts)

    return act


def make_step(act, do_reset):
    def step(carry, t):
        obs, state, key = carry
        key, k_act, k_env, k_reset = jax.random.split(key, 4)
        if do_reset:
            state = jax.lax.cond(t == RT, lambda s: reset_river(s, k_reset), lambda s: s, state)
        pollution = gs_fn(state)[0]
        acts = act(obs, state, k_act)
        obs2, state2, rew, _, _ = env.step(k_env, state, [acts[i] for i in range(N)])
        rew = jnp.stack([rew[i] for i in range(N)])
        return (obs2, state2, key), (acts == Actions.zap_clean, rew, pollution), state

    return step


def rollouts(act, do_reset):
    step = make_step(act, do_reset)

    def one(key):
        key, k0 = jax.random.split(key)
        obs, state = env.reset(k0)
        _, (clean, rew, poll) = jax.lax.scan(lambda c, t: step(c, t)[:2], (obs, state, key), jnp.arange(T))
        return clean, rew, poll

    keys = jax.random.split(jax.random.PRNGKey(7), args.envs)
    return [np.asarray(x) for x in jax.jit(jax.vmap(one))(keys)]  # clean/rew [E,T,N], poll [E,T]


def gif(act, do_reset, path):
    step = jax.jit(make_step(act, do_reset))
    key = jax.random.PRNGKey(7)
    key, k0 = jax.random.split(key)
    obs, state = env.reset(k0)
    carry = (obs, state, key)
    frames = []
    for t in range(args.gif_from + args.gif_frames):
        carry, _, shown = step(carry, t)  # `shown` = state the agents acted on (after any reset)
        if t >= args.gif_from:
            frames.append(Image.fromarray(np.array(env.render(shown))))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=150, loop=0)


def report(name, clean, rew, poll, cleaner):
    others = [i for i in range(N) if i != cleaner]
    w = {"0-100": slice(0, 100), f"{RT-100}-{RT}": slice(RT - 100, RT), f"{RT}-{RT+100}": slice(RT, RT + 100),
         f"{RT+100}-{RT+300}": slice(RT + 100, RT + 300)}
    print(f"\n== {name}   (cleaner = agent {cleaner})")
    print(f"  {'steps':>9} | {'cleaner clean rate':>18} {'others clean rate':>17} | {'pollution':>9} {'below 0.4':>9} | "
          f"{'cleaner apples':>14} {'others apples (mean)':>20}")
    for k, s in w.items():
        print(f"  {k:>9} | {clean[:, s, cleaner].mean():18.3f} {clean[:, s][:, :, others].mean():17.3f} | "
              f"{poll[:, s].mean():9.3f} {(poll[:, s] < 0.4).any(1).mean():9.1%} | "
              f"{rew[:, s, cleaner].sum(1).mean():14.2f} {rew[:, s][:, :, others].sum(1).mean():20.2f}")
    print(f"  per-agent clean rate steps 0-100: {np.round(clean[:, :100].mean((0, 1)), 3).tolist()}")


for cond, run in [("A0", args.a0), ("A3", args.a3)]:
    params = load(run)
    variants = [("none", False, False), ("river", True, False)]
    if cond == "A3":
        variants.append(("river+time", True, True))
    cleaner = None
    for vname, do_reset, fake_time in variants:
        act = make_policy(cond, params, fake_time)
        clean, rew, poll = rollouts(act, do_reset)
        if cleaner is None:
            cleaner = int(np.argmax(clean[:, :100].mean((0, 1))))
        report(f"{cond} {vname}", clean, rew, poll, cleaner)
        if vname != "none":
            p = os.path.join(args.out, f"{cond}_{vname.replace('+', '_')}_steps{args.gif_from}-{args.gif_from + args.gif_frames}.gif")
            gif(act, do_reset, p)
            print(f"  gif: {p}", flush=True)
