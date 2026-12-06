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
  -- observed-only estimates ("o" conditions: the orchestrator knows only what the agents saw) --
  Built from the env's orchestrator memory (state.seen_item / seen_t: the union of the agents'
  views, last-seen contents per cell). A cell counts as current if seen in the last
  env.orchestrator_recent_steps (K = 50) steps. agents_at_river and time need no estimate:
  agents report their own positions, and the clock is shared.
  6 o_pollution      share of recently seen dirt-capable cells that are dirty, * 147/167
                     (same scale as pollution). 0 when none was seen recently.
  7 o_apples         share of recently seen apple-capable cells holding an apple. 0 if none seen.
  8 o_river_cov      share of dirt-capable cells seen in the last K steps (reliability of 6).
  9 o_orchard_cov    share of apple-capable cells seen in the last K steps (reliability of 7).
  10 o_clean_gap     like clean_gap, from o_pollution.
  11 o_growth        like growth, from o_pollution.
The A0-A3 conditions use only the first BASE_DIM = 4 values, so their networks are unchanged.
"""
import jax.numpy as jnp
import numpy as np

from socialjax.environments.cleanup.clean_up import Items

SUFFIX_NAMES = ("pollution", "apples", "agents_at_river", "time", "clean_gap", "growth",
                "o_pollution", "o_apples", "o_river_cov", "o_orchard_cov", "o_clean_gap", "o_growth")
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
    dirt_cells = jnp.asarray(np.concatenate([np.asarray(env.POTENTIAL_DIRT), np.asarray(env.DIRT)]).reshape(-1, 2))
    K = int(env.orchestrator_recent_steps)

    def global_state(state):
        dirt = jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt)
        pollution = dirt / pollution_denom
        apples = jnp.sum(state.grid[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple) / n_apple_cells
        at_river = jnp.mean(zone[state.agent_locs[:, 0], state.agent_locs[:, 1]].astype(jnp.float32))
        t = state.inner_t / episode_len
        clean_gap = jnp.maximum(dirt - max_ok_dirt, 0) / gap_denom
        growth = jnp.clip((thr - pollution) / thr, 0.0, 1.0)
        # observed-only estimates (orchestrator memory)
        recent = state.seen_t >= state.inner_t - K
        d_rec = recent[dirt_cells[:, 0], dirt_cells[:, 1]]
        d_dirty = d_rec & (state.seen_item[dirt_cells[:, 0], dirt_cells[:, 1]] == Items.dirt)
        a_rec = recent[apple_locs[:, 0], apple_locs[:, 1]]
        a_apple = a_rec & (state.seen_item[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple)
        o_pollution = d_dirty.sum() / jnp.maximum(d_rec.sum(), 1) * (n_dirt_capable / pollution_denom)
        o_apples = a_apple.sum() / jnp.maximum(a_rec.sum(), 1)
        o_river_cov = d_rec.mean()
        o_orchard_cov = a_rec.mean()
        o_clean_gap = jnp.maximum(o_pollution * pollution_denom - max_ok_dirt, 0) / gap_denom
        o_growth = jnp.clip((thr - o_pollution) / thr, 0.0, 1.0)
        return jnp.stack([pollution, apples, at_river, t, clean_gap, growth,
                          o_pollution, o_apples, o_river_cov, o_orchard_cov, o_clean_gap, o_growth]).astype(jnp.float32)

    return global_state


# ---------------------------------------------------------------------------------------------
# 599J: Harvest (harvest_common_open). Observed-only suffix from the orchestrator memory
# (env state seen_item / seen_t), same rules as Cleanup's o_* values.
HARVEST_NAMES = ("apples", "agents_in_orchard", "time", "o_apples", "o_orchard_cov")
ORCHARD_RADIUS = 2


def orchard_zone_mask(env, radius=ORCHARD_RADIUS):
    """Boolean (rows, cols) mask of cells within `radius` (Chebyshev) of an apple-capable cell."""
    rows, cols = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    cells = np.asarray(env.SPAWNS_APPLE).reshape(-1, 2)
    m = np.zeros((rows, cols), dtype=bool)
    for r, c in cells:
        m[max(0, r - radius):r + radius + 1, max(0, c - radius):c + radius + 1] = True
    return m


def make_harvest_global_state(env):
    """global_state(env_state) -> float32[len(HARVEST_NAMES)] for a raw Harvest env.
      apples             apples on the map / apple-capable cells (true; logged only)
      agents_in_orchard  share of agents within ORCHARD_RADIUS of an apple-capable cell (reported positions)
      time               inner_t / num_inner_steps
      o_apples           share of recently seen apple-capable cells holding an apple (0 if none seen)
      o_orchard_cov      share of apple-capable cells seen in the last K steps"""
    cells = jnp.asarray(env.SPAWNS_APPLE)
    zone = jnp.asarray(orchard_zone_mask(env))
    K = int(env.orchestrator_recent_steps)
    episode_len = float(env.num_inner_steps)
    apple = 3  # Items.apple in harvest_open

    def global_state(state):
        apples = jnp.mean(state.grid[cells[:, 0], cells[:, 1]] == apple)
        in_orchard = jnp.mean(zone[state.agent_locs[:, 0], state.agent_locs[:, 1]].astype(jnp.float32))
        t = state.inner_t / episode_len
        rec = (state.seen_t >= state.inner_t - K)[cells[:, 0], cells[:, 1]]
        seen_apple = rec & (state.seen_item[cells[:, 0], cells[:, 1]] == apple)
        o_apples = seen_apple.sum() / jnp.maximum(rec.sum(), 1)
        return jnp.stack([apples, in_orchard, t, o_apples, rec.mean()]).astype(jnp.float32)

    return global_state


def global_state_spec(env):
    """(global_state_fn, names) for a raw Cleanup or Harvest env."""
    if hasattr(env, "POTENTIAL_DIRT"):
        return make_cleanup_global_state(env), SUFFIX_NAMES
    if hasattr(env, "SPAWNS_APPLE"):
        return make_harvest_global_state(env), HARVEST_NAMES
    raise NotImplementedError(f"no global state for {type(env).__name__}")
