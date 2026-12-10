"""Scripted spawn-rate test (plan 2026-12-04, step 1): for each dirt spawn probability, how many always-on
scripted cleaners does it take to hold pollution below the 0.4 apple threshold for the whole episode?

Goal: pick a spawn rate where 1 cleaner fails and a small group (2-3) succeeds.

Policies (no learning):
- Cleaner: owns a column strip of the dirt area (strip j of k). If the clean beam from the current cell and
  orientation would hit dirt, fire. Else, if another orientation would hit dirt, turn toward it. Else walk toward the
  nearest dirt cell in its strip (any dirt cell if its strip is clean; the strip centre if there is no dirt at all).
- Eater: walk toward the nearest apple (the nearest apple cell if there is none). Eating is by stepping on an apple.
- All scripted agents take a random move 5% of the time to break deadlocks. Nobody uses zap_forward.
- Rotation variant: k agents on duty at a time; the duty set shifts by k agents every `shift` steps, so every agent
  takes turns. Off-duty agents eat.

Run from the repo root:
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/spawn_rate_test.py [--spawns 0.1 0.2 0.3 0.4 0.5] [--start 0.42] [--envs 128]
Env config matches ippo_cnn_cleanup_suffix.yaml (7 agents, 1000-step episodes, 7x7 view).
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import socialjax
from socialjax.environments.cleanup.clean_up import Items, STEP
from suffix.global_state import make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("--spawns", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
ap.add_argument("--start", type=float, default=0.42)
ap.add_argument("--envs", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ks", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 7])
ap.add_argument("--rot-ks", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--shift", type=int, default=100)
args = ap.parse_args()

N = 7
T = 999  # one step short of the episode end, so the env does not auto-reset inside the scan
THRESH = 0.4
EPS = 0.05
# Action ids (clean_up.Actions); movement is in fixed map directions, see STEP_MOVE in clean_up.py.
TURN_L, TURN_R, COL_PLUS, COL_MINUS, ROW_PLUS, ROW_MINUS, STAY, ZAP_CLEAN = 0, 1, 2, 3, 4, 5, 6, 8


def build(env):
    R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    dirt_cells = jnp.concatenate([env.POTENTIAL_DIRT, env.DIRT])          # (D, 2)
    apple_cells = env.POTENTIAL_APPLE                                     # (A, 2)
    step_rc = STEP[:, :2].astype(jnp.int32)                               # (4, 2), orientation o -> (drow, dcol)

    def footprint(pos, o):
        f = step_rc[o]
        cells = jnp.stack([pos + f, pos + 2 * f, pos + f + step_rc[(o + 1) % 4], pos + f + step_rc[(o - 1) % 4]])
        return jnp.clip(cells, 0, jnp.array([R - 1, C - 1]))

    def dirt_hits(grid, pos, o):
        cells = footprint(pos, o)
        return jnp.sum(grid[cells[:, 0], cells[:, 1]] == Items.dirt)

    def move_toward(pos, tgt):
        d = tgt - pos
        row_first = jnp.abs(d[0]) >= jnp.abs(d[1])
        a_row = jnp.where(d[0] > 0, ROW_PLUS, ROW_MINUS)
        a_col = jnp.where(d[1] > 0, COL_PLUS, COL_MINUS)
        a = jnp.where(row_first, a_row, a_col)
        return jnp.where(jnp.all(d == 0), STAY, a)

    def cleaner_act(grid, loc, strip, k):
        pos, o = loc[:2].astype(jnp.int32), loc[2].astype(jnp.int32)
        hits = jax.vmap(lambda oo: dirt_hits(grid, pos, oo))(jnp.arange(4))
        best_o = jnp.argmax(hits)
        # turn_left: o -> o+1, turn_right: o -> o-1
        turn = jnp.where((best_o - o) % 4 == 3, TURN_R, TURN_L)
        is_dirt = grid[dirt_cells[:, 0], dirt_cells[:, 1]] == Items.dirt
        kk = jnp.maximum(k, 1)
        lo, hi = strip * C // kk, (strip + 1) * C // kk
        in_strip = (dirt_cells[:, 1] >= lo) & (dirt_cells[:, 1] < hi)
        dist = jnp.abs(dirt_cells - pos).sum(1) + jnp.where(in_strip, 0, 1000)
        dist = jnp.where(is_dirt, dist, 10**6)
        tgt = jnp.where(is_dirt.any(), dirt_cells[jnp.argmin(dist)], jnp.array([2, (lo + hi) // 2]))
        return jnp.where(hits[o] > 0, ZAP_CLEAN, jnp.where(hits[best_o] > 0, turn, move_toward(pos, tgt)))

    def eater_act(grid, loc):
        pos = loc[:2].astype(jnp.int32)
        is_apple = grid[apple_cells[:, 0], apple_cells[:, 1]] == Items.apple
        dist = jnp.abs(apple_cells - pos).sum(1)
        tgt = apple_cells[jnp.argmin(jnp.where(is_apple, dist, dist + 10**6))]
        return move_toward(pos, tgt)

    return cleaner_act, eater_act


def make_runner(spawn):
    env = socialjax.make("clean_up", num_agents=N, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=args.start,
                         dirtSpawnProbability=spawn, cnn=True, jit=True, shared_rewards=False)
    assert env.dirtSpawnProbability == spawn
    gs_fn = make_cleanup_global_state(env)
    cleaner_act, eater_act = build(env)

    def one_env(key, k, rot):
        key, k0 = jax.random.split(key)
        _, state = env.reset(k0)
        idx = jnp.arange(N)

        def step(carry, _):
            state, key = carry
            key, ke, km, ks = jax.random.split(key, 4)
            t = state.inner_t
            # Duty set: agents 0..k-1 (fixed) or the rotating window starting at shift_no * k.
            slot = jnp.where(rot, (idx - (t // args.shift) * k) % N, idx)
            on_duty = slot < k
            acts = jax.vmap(lambda loc, s, d: jnp.where(d, cleaner_act(state.grid, loc, s, k), eater_act(state.grid, loc)))(
                state.agent_locs, slot, on_duty)
            rand_move = jax.random.randint(km, (N,), COL_PLUS, ROW_MINUS + 1)
            acts = jnp.where(jax.random.uniform(ke, (N,)) < EPS, rand_move, acts)
            pollution = gs_fn(state)[0]
            _, state, rew, _, _ = env.step(ks, state, list(acts))
            r = jnp.stack([rew[i] for i in range(N)]).reshape(N)
            return (state, key), (pollution, r, on_duty)

        _, (p, r, duty) = jax.lax.scan(step, (state, key), None, length=T)
        return p, r, duty

    return jax.jit(jax.vmap(one_env, in_axes=(0, None, None)))


print(f"start pollution {args.start} ({int(round(args.start * 167))} dirt cells), {args.envs} episodes per row, "
      f"rotation shift {args.shift} steps, eps {EPS}")
print("held = pollution < 0.4 at every step 100-999. frac<0.4 = share of steps 100-999 below 0.4.")
print("apples/cleaner and /eater are per agent per episode (rotation: apples eaten while on/off duty, per agent).")
hdr = (f"{'spawn':>5} {'mode':>5} {'k':>2} | {'held':>6} {'frac<0.4':>8} {'poll 300+':>9} | "
       f"{'apples/ep':>9} {'/cleaner':>8} {'/eater':>7}")
for spawn in args.spawns:
    run = make_runner(spawn)
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.envs)
    print("-" * len(hdr))
    print(hdr, flush=True)
    t0 = time.time()
    configs = [(k, False) for k in args.ks] + [(k, True) for k in args.rot_ks]
    for k, rot in configs:
        p, r, duty = run(keys, jnp.int32(k), jnp.bool_(rot))
        p, r, duty = np.asarray(p), np.asarray(r), np.asarray(duty)
        late = p[:, 100:]
        held = (late < THRESH).all(1).mean()
        frac = (late < THRESH).mean()
        tot = r.sum((1, 2)).mean()
        n_on = duty.sum((1, 2)).clip(min=1) / T     # agent-equivalents on duty
        n_off = (~duty).sum((1, 2)).clip(min=1) / T
        per_c = ((r * duty).sum((1, 2)) / n_on).mean() if k > 0 else float("nan")
        per_e = ((r * ~duty).sum((1, 2)) / n_off).mean() if k < N else float("nan")
        print(f"{spawn:5.2f} {'rot' if rot else 'fixed':>5} {k:2d} | {held:6.1%} {frac:8.1%} {p[:, 300:].mean():9.3f} | "
              f"{tot:9.1f} {per_c:8.1f} {per_e:7.1f}", flush=True)
    print(f"  ({time.time() - t0:.0f}s for spawn {spawn})", flush=True)
