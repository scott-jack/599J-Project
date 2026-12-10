"""GIF for the trigger probe: the same episode side by side, left = no change (control), right = every agent's apple
count (agent_invs) set to 0 at step --reset-t (optionally the river too, --river). Same random keys throughout, so
the two panels are identical until the reset and differ only because of it.

The episode is picked from --candidates keys as the one where the reset adds the most cleaner shots in the 150 steps
after it (a typical episode is less dramatic; see trigger_probe_output.txt for averages).

Run from the repo root:
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/trigger_gif.py <run_dir> --dirt 0.42 --spawn 0.5 [--river] [--out x.gif]
"""
import argparse
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from PIL import Image, ImageDraw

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
ap.add_argument("--reset-t", type=int, default=300)
ap.add_argument("--reset-dirt", type=int, default=70)
ap.add_argument("--river", action="store_true", help="also reset the river to --reset-dirt dirt cells")
ap.add_argument("--start", type=int, default=270, help="first step shown")
ap.add_argument("--end", type=int, default=480, help="last step shown")
ap.add_argument("--candidates", type=int, default=16)
ap.add_argument("--out", default=None)
args = ap.parse_args()

N, RT, T = 7, args.reset_t, args.end
env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=args.dirt,
                     dirtSpawnProbability=args.spawn, cnn=True, jit=True, shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
step_rc = STEP[:, :2].astype(jnp.int32)
n_cells = len(env.POTENTIAL_DIRT) + len(env.DIRT)

cfg = yaml.safe_load(open(os.path.join(args.run, "hydra", ".hydra", "config.yaml")))
cond = cfg.get("CONDITION", "A0")
params = [load_params(glob.glob(f"{args.run}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")[0])
          for i in range(N)]
nets = build_networks(cond, N, env.action_space().n, "relu")
designated = jnp.zeros((1,), jnp.int32)  # only used by A5a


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
    is_water = (cur == Items.dirt) | (cur == Items.potential_dirt)
    grid = state.grid.at[locs[:, 0], locs[:, 1]].set(jnp.where(is_water, labels, cur))
    return state.replace(potential_dirt_and_dirt_label=labels, grid=grid)


def rollout(key, do_reset):
    """Returns per-step states (for rendering), effective shots [T, N] and pollution [T]."""
    k0, key = jax.random.split(key)
    obs, state = env.reset(k0)

    def step(carry, t):
        obs, state, key = carry
        key, kr, ka, ks = jax.random.split(key, 4)
        at = do_reset & (t == RT)
        if args.river:
            state = jax.lax.cond(at, lambda s: reset_river(s, kr), lambda s: s, state)
        state = jax.lax.cond(at, lambda s: s.replace(agent_invs=jnp.zeros_like(s.agent_invs)), lambda s: s, state)
        obs = jax.lax.cond(at, lambda s: env.get_obs(s), lambda s: obs, state)
        gs = gs_fn(state)
        keys = jax.random.split(ka, N)
        acts = []
        for i in range(N):
            suf = agent_suffix(cond, gs[None], designated, i) if uses_suffix(cond) else None
            pi, _ = nets[i].apply(params[i], make_agent_obs(cond, obs[i][None], suf))
            acts.append(pi.sample(seed=keys[i]).squeeze())
        a = jnp.stack(acts)
        hits = jax.vmap(lambda loc: dirt_in_beam(state.grid, loc))(state.agent_locs)
        obs2, state2, _, _, _ = env.step(ks, state, acts)
        # state2 is what gets rendered (it shows this step's beams); counts are this step's agent_invs
        return (obs2, state2, key), (state2, (a == Actions.zap_clean) & (hits > 0), gs[0], state.agent_invs[:, 0])

    _, out = jax.lax.scan(step, (obs, state, key), jnp.arange(T))
    return out


keys = jax.random.split(jax.random.PRNGKey(2026), args.candidates)
roll = jax.jit(jax.vmap(rollout, in_axes=(0, None)))
_, shot_c, _, _ = roll(keys, False)
_, shot_r, _, _ = roll(keys, True)
shot_c, shot_r = np.asarray(shot_c), np.asarray(shot_r)
cleaner = int(np.argmax(shot_c[:, :100].sum((0, 1))))
w = slice(RT, RT + 150)
gain = shot_r[:, w, cleaner].sum(1) - shot_c[:, w, cleaner].sum(1)
e = int(np.argmax(gain))
print(f"condition {cond}; cleaner = agent {cleaner}; cleaner shots in steps {RT}-{RT + 150} per candidate:")
print("  control:", shot_c[:, w, cleaner].sum(1).tolist())
print("  reset:  ", shot_r[:, w, cleaner].sum(1).tolist())
print(f"  picked episode {e} (gain {gain[e]}; mean gain {gain.mean():.1f})")

one = jax.jit(rollout, static_argnums=1)
sc, shc, pc, invc = jax.tree_util.tree_map(np.asarray, one(keys[e], False))
sr, shr, pr, invr = jax.tree_util.tree_map(np.asarray, one(keys[e], True))
color = tuple(int(c) for c in env.PLAYER_COLOURS[cleaner])


def panel(states, t, title, shots, poll, inv, flash):
    s = jax.tree_util.tree_map(lambda x: x[t], states)
    img = Image.fromarray(np.array(env.render(s)))
    W = img.width
    head = Image.new("RGB", (W, 74), (255, 255, 255))
    d = ImageDraw.Draw(head)
    d.text((6, 4), title, fill=(0, 0, 0))
    d.text((6, 20), f"step {t + 1}   pollution {poll[t]:.2f} {'(apples grow)' if poll[t] < 0.4 else '(no apples)'}",
           fill=(0, 120, 0) if poll[t] < 0.4 else (160, 0, 0))
    d.rectangle((6, 38, 18, 50), fill=color)
    d.text((24, 38), f"cleaner (agent {cleaner}): apple count {inv[t, cleaner]}, "
                     f"clean shots since step {RT}: {shots[RT:t + 1, cleaner].sum() if t >= RT else 0}", fill=(0, 0, 0))
    if flash:
        d.text((6, 56), "APPLE COUNTS RESET TO 0" + (" + RIVER RESET" if args.river else ""), fill=(200, 0, 200))
    out = Image.new("RGB", (W, img.height + 74), (255, 255, 255))
    out.paste(head, (0, 0))
    out.paste(img, (0, 74))
    return out


frames = []
for t in range(args.start, args.end):
    left = panel(sc, t, "control: no change", shc, pc, invc, False)
    right = panel(sr, t, f"reset at step {RT}", shr, pr, invr, RT <= t < RT + 30)
    f = Image.new("RGB", (left.width * 2 + 12, left.height), (255, 255, 255))
    f.paste(left, (0, 0))
    f.paste(right, (left.width + 12, 0))
    frames.append(f)

out = args.out or os.path.join(args.run, f"trigger_{'river+' if args.river else ''}inv_reset{RT}.gif")
frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:], duration=150, loop=0, optimize=True)
print("wrote", out)
