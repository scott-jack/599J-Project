"""Condition transforms: true global-state vector -> the suffix an agent sees.

  A0  no suffix at all (stock network). apply_condition is not called.
  A1  zeros, except the real time component.
  A3  true values.
  A3-t  true values, but the time component is always 0 (same network shape as A3, no time information).
        Added 2026-12-04: time had the largest effect in every A3 probe and may enable a start-only cleaning routine.
  A5a  A3-t's suffix plus one PERSONAL bit: 1 for this episode's designated agent, 0 for the others.
       The designated agent is drawn uniformly at each reset and fixed for the episode (a fixed per-agent flag would
       be a constant input, indistinguishable from a bias). Added 2026-12-04: "one cleans, the rest eat" is already a
       stable outcome; the bit only says who. Suffix width SUFFIX_DIM + 1, so A5a networks differ in input size.
  A3-t-noinv  A3-t, and the apple-count channels of the image observation are zeroed (INVENTORY_CHANNELS: the
       "has eaten" flag on other agents and the agent's own apple count). Added 2026-12-04: the trigger probe found the
       trained cleaner cleans while its own count is low, a shortcut that only works at the episode start.
  A3-t-hunger  A3-t-noinv plus 3 suffix entries from a running tracker (see init_tracker / update_tracker):
       own_recent    apples this agent ate recently (decaying sum, window HUNGER_W steps) / 10
       group_recent  apples all agents ate recently (same window) / 50
       clean_recent  effective clean shots by all agents recently (window CLEAN_W steps) / 10
       "Recent" instead of "this episode", so "I have not eaten lately" can come back late in an episode, and
       agents can see whether others are cleaning (one late cleaner is not enough at spawn rate 0.5).
  A0-noinv  A0 (no suffix, stock network) with the apple-count channels hidden. Added 2026-12-04: is the suffix
       needed at all once the count is hidden?
  A3-noinv  A3 (true values, time included) with the apple-count channels hidden. Added 2026-12-04: does time take
       over as the clock once the count is hidden?
  A2, C1-C3: not implemented yet (Phase 3 continues).

Per-agent suffix: always build it with agent_suffix(condition, gs, designated, i, tracker). For A0-A3-t-noinv it equals
apply_condition(condition, gs) and ignores `designated` and `tracker`.
Image observation: always pass it through mask_obs(condition, image) (make_agent_obs in the training script does).
"""
import jax
import jax.numpy as jnp

from suffix.global_state import SUFFIX_DIM, TIME_INDEX

IMPLEMENTED = ("A0", "A1", "A3", "A3-t", "A5a", "A3-t-noinv", "A3-t-hunger", "A0-noinv", "A3-noinv")

# Channels of the Cleanup CNN observation (7x7x19) that carry apple counts: 15 = other agent's "has eaten" flag,
# 16-17 = inventory (the agent's own count is drawn in its own cell). Checked against clean_up.py combine_channels.
INVENTORY_CHANNELS = (15, 16, 17)
HUNGER_W, CLEAN_W = 50, 20
TRACKER_NAMES = ("own_recent", "group_recent", "clean_recent")


def check_condition(condition):
    if condition not in IMPLEMENTED:
        raise NotImplementedError(f"condition {condition!r} is not implemented. Implemented: {IMPLEMENTED}")


def uses_suffix(condition):
    return condition not in ("A0", "A0-noinv")


def uses_designated(condition):
    return condition == "A5a"


def hides_inventory(condition):
    return condition in ("A3-t-noinv", "A3-t-hunger", "A0-noinv", "A3-noinv")


def uses_tracker(condition):
    return condition == "A3-t-hunger"


def suffix_dim(condition):
    if uses_designated(condition):
        return SUFFIX_DIM + 1
    if uses_tracker(condition):
        return SUFFIX_DIM + len(TRACKER_NAMES)
    return SUFFIX_DIM


def mask_obs(condition, image):
    """image: [..., H, W, C]. Zeroes the apple-count channels for conditions that hide them."""
    if not hides_inventory(condition):
        return image
    keep = jnp.ones(image.shape[-1], dtype=image.dtype).at[jnp.asarray(INVENTORY_CHANNELS)].set(0)
    return image * keep


def apply_condition(condition, gs):
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the shared part of the suffix, same shape."""
    if condition in ("A3", "A3-noinv"):
        return gs
    if condition == "A1":
        keep = jnp.zeros(gs.shape[-1], dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(keep, gs, 0.0)
    if condition in ("A3-t", "A5a", "A3-t-noinv", "A3-t-hunger"):
        drop = jnp.zeros(gs.shape[-1], dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(drop, 0.0, gs)
    raise NotImplementedError(f"apply_condition: {condition!r}")


def agent_suffix(condition, gs, designated, agent, tracker=None):
    """Suffix agent `agent` sees. gs: [..., SUFFIX_DIM]; designated: int[...] (A5a only);
    tracker: dict from init_tracker with leading dims matching gs (A3-t-hunger only)."""
    shared = apply_condition(condition, gs)
    if uses_designated(condition):
        bit = (designated == agent).astype(shared.dtype)[..., None]
        return jnp.concatenate([shared, bit], axis=-1)
    if uses_tracker(condition):
        return jnp.concatenate([shared, tracker_features(tracker, agent).astype(shared.dtype)], axis=-1)
    return shared


def init_tracker(n_envs, n_agents):
    return {"own": jnp.zeros((n_envs, n_agents), jnp.float32), "clean": jnp.zeros((n_envs,), jnp.float32)}


def update_tracker(tracker, ate, shots, done):
    """ate, shots: bool/float [n_envs, n_agents] for this step; done: bool [n_envs] (episode ended this step; the
    env auto-resets, so the tracker starts again from 0 for the next episode)."""
    own = tracker["own"] * (1.0 - 1.0 / HUNGER_W) + ate.astype(jnp.float32)
    clean = tracker["clean"] * (1.0 - 1.0 / CLEAN_W) + shots.astype(jnp.float32).sum(-1)
    return {"own": jnp.where(done[:, None], 0.0, own), "clean": jnp.where(done, 0.0, clean)}


def tracker_features(tracker, agent):
    """[n_envs, 3]: own_recent, group_recent, clean_recent (scaled to roughly [0, 1])."""
    return jnp.stack([tracker["own"][:, agent] / 10.0, tracker["own"].sum(-1) / 50.0, tracker["clean"] / 10.0], -1)


def draw_designated(key, n_envs, n_agents):
    return jax.random.randint(key, (n_envs,), 0, n_agents)


def redraw_designated(key, designated, done, n_agents):
    """New uniform draw for envs whose episode just ended (done[e]); unchanged elsewhere."""
    return jnp.where(done, draw_designated(key, designated.shape[0], n_agents), designated)
