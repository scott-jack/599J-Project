"""True global state of a Cleanup episode, as a short vector (the "suffix").

All functions are pure JAX and work under jit and vmap.

Cleanup vector, in this order (SUFFIX_NAMES):
  0 pollution        dirt cells / (dirt-capable cells + river cells).
                     This is the same quantity the env uses for apple growth
                     (clean_up.py step(): dirtFraction). Apples grow only while it
                     is below thresholdDepletion (0.4). Range [0, 147/167 = 0.88]
                     (147 dirt-capable cells, 20 river-only cells).
  1 apples           apples on the map / apple-capable cells. Range [0, 1].
  2 agents_at_river  fraction of agents within RIVER_RADIUS cells (Chebyshev
                     distance) of any river or dirt-capable cell. The clean beam
                     reaches 2 cells ahead, so radius 2 = "can reach the river
                     with the beam after at most a turn". Range [0, 1].
  3 time             inner_t / num_inner_steps. Range [0, 1).
  -- threshold features, used only by condition A3T (option 3: "how far from the payoff") --
  4 clean_gap        dirt cells to remove before apples can grow again, / its max.
                     Apples grow only while pollution < thresholdDepletion (0.4), i.e. while
                     dirt <= 66 cells. max(0, dirt - 66) / (147 - 66). 0 = apples can grow.
  5 growth           current apple growth chance per empty apple cell, / its max (0.05):
                     clip((0.4 - pollution) / 0.4, 0, 1). The env's own regrowth formula.
The A0-A3 conditions use only the first BASE_DIM = 4 values, so their networks are unchanged.
"""
import jax.numpy as jnp
import numpy as np

from socialjax.environments.cleanup.clean_up import Items

SUFFIX_NAMES = ("pollution", "apples", "agents_at_river", "time", "clean_gap", "growth")
SUFFIX_DIM = len(SUFFIX_NAMES)  # full vector; most conditions use the first BASE_DIM
BASE_DIM = 4
TIME_INDEX = 3
RIVER_RADIUS = 2


def river_zone_mask(env, radius=RIVER_RADIUS):
    """Boolean (rows, cols) mask of cells within `radius` of a river or dirt-capable cell."""
    rows, cols = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    water = np.concatenate(
        [np.asarray(env.RIVER), np.asarray(env.POTENTIAL_DIRT), np.asarray(env.DIRT)]
    ).reshape(-1, 2)
    water_mask = np.zeros((rows, cols), dtype=bool)
    water_mask[water[:, 0], water[:, 1]] = True
    zone = np.zeros_like(water_mask)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            src = water_mask[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
            zone[max(0, dr):rows - max(0, -dr), max(0, dc):cols - max(0, -dc)] |= src
    return zone


def make_cleanup_global_state(env):
    """Return global_state(env_state) -> float32[SUFFIX_DIM] for a raw (unwrapped) Cleanup env."""
    n_dirt_capable = len(env.POTENTIAL_DIRT) + len(env.DIRT)
    pollution_denom = float(n_dirt_capable + len(env.RIVER))
    apple_locs = jnp.asarray(env.POTENTIAL_APPLE)
    n_apple_cells = float(len(env.POTENTIAL_APPLE))
    zone = jnp.asarray(river_zone_mask(env))
    episode_len = float(env.num_inner_steps)
    thr = float(env.thresholdDepletion)
    # Largest dirt count at which apples still grow: dirt / denom < thr.
    max_ok_dirt = int(np.ceil(thr * pollution_denom) - 1)
    gap_denom = float(max(n_dirt_capable - max_ok_dirt, 1))

    def global_state(state):
        dirt = jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt)
        pollution = dirt / pollution_denom
        apples = jnp.sum(state.grid[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple) / n_apple_cells
        at_river = jnp.mean(zone[state.agent_locs[:, 0], state.agent_locs[:, 1]].astype(jnp.float32))
        t = state.inner_t / episode_len
        clean_gap = jnp.maximum(dirt - max_ok_dirt, 0) / gap_denom
        growth = jnp.clip((thr - pollution) / thr, 0.0, 1.0)
        return jnp.stack([pollution, apples, at_river, t, clean_gap, growth]).astype(jnp.float32)

    return global_state
