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
                     With spawn-rate enabled, entry 3 is normalized spawn rate
                     and time moves to entry 4.
With history enabled (spawn-rate is incompatible), the layout is
  [pollution, apples, agents_at_river, time, own_recent, group_recent].
Recent-apples counts are EMA * history_window, divided by history_cap and
clipped to [0, 1]; history_cap is measured in apples per history window.
The EMA update uses alpha = 1 / history_window, so the scaled EMA approximates
the number of apples eaten over one history window.
"""
import jax.numpy as jnp
import numpy as np

from socialjax.environments.cleanup.clean_up import Items

SUFFIX_NAMES = ("pollution", "apples", "agents_at_river", "time")
SUFFIX_DIM = len(SUFFIX_NAMES)
TIME_INDEX = 3
TIME_INDEX_WITH_SPAWN = 4
RIVER_RADIUS = 2
SUFFIX_NAMES_WITH_SPAWN = ("pollution", "apples", "agents_at_river", "spawn_rate", "time")
SUFFIX_NAMES_WITH_HISTORY = (
    "pollution",
    "apples",
    "agents_at_river",
    "time",
    "own_recent",
    "group_recent",
)


def cleanup_history_counts(state, history_window):
    """Return unclipped approximate recent-apples counts for each agent and the group."""
    own_recent = state.own_apple_ema * float(history_window)
    group_recent = jnp.mean(own_recent)
    return own_recent.astype(jnp.float32), group_recent.astype(jnp.float32)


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


def make_cleanup_global_state(
    env,
    include_spawn_rate=False,
    include_history=False,
    history_window=50,
    history_cap=40.0,
):
    """Return the true Cleanup suffix; history mode returns one row per agent."""
    if include_spawn_rate and include_history:
        raise ValueError("suffix_include_spawn_rate cannot be combined with suffix_include_history")
    if history_window < 1:
        raise ValueError("history_window must be at least 1")
    if history_cap <= 0:
        raise ValueError("history_cap must be greater than 0")

    n_dirt_capable = len(env.POTENTIAL_DIRT) + len(env.DIRT)
    pollution_denom = float(n_dirt_capable + len(env.RIVER))
    apple_locs = jnp.asarray(env.POTENTIAL_APPLE)
    n_apple_cells = float(len(env.POTENTIAL_APPLE))
    zone = jnp.asarray(river_zone_mask(env))
    episode_len = float(env.num_inner_steps)

    def global_state(state):
        dirt = jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt)
        pollution = dirt / pollution_denom
        apples = jnp.sum(state.grid[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple) / n_apple_cells
        at_river = jnp.mean(zone[state.agent_locs[:, 0], state.agent_locs[:, 1]].astype(jnp.float32))
        t = state.inner_t / episode_len
        if include_history:
            own_recent, group_recent = cleanup_history_counts(state, history_window)
            history = jnp.stack(
                [
                    jnp.minimum(own_recent / history_cap, 1.0),
                    jnp.broadcast_to(jnp.minimum(group_recent / history_cap, 1.0), own_recent.shape),
                ],
                axis=-1,
            )
            shared = jnp.broadcast_to(
                jnp.stack([pollution, apples, at_river, t]).astype(jnp.float32),
                (env.num_agents, 4),
            )
            return jnp.concatenate([shared, history], axis=-1).astype(jnp.float32)
        if include_spawn_rate:
            interpolation = (pollution - env.thresholdDepletion) / (
                env.thresholdRestoration - env.thresholdDepletion
            )
            spawn_probability = env.maxAppleGrowthRate * jnp.clip(interpolation, -jnp.inf, 1.0)
            spawn_rate = jnp.where(
                env.maxAppleGrowthRate > 0,
                jnp.clip(spawn_probability / env.maxAppleGrowthRate, 0.0, 1.0),
                0.0,
            )
            return jnp.stack([pollution, apples, at_river, spawn_rate, t]).astype(jnp.float32)
        return jnp.stack([pollution, apples, at_river, t]).astype(jnp.float32)

    return global_state
