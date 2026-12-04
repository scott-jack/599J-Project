"""Condition transforms: true global-state vector -> the suffix an agent sees,
plus the env options (extra observation planes) each condition switches on.

  A0    no suffix at all (stock network). apply_condition is not called.
  A1    zeros, except the real time component.
  AZ    all zeros, time included. Same network as A3: controls for "bigger input" alone.
  A3    true values.
  A3I   A3 + identity planes (one image plane per agent ID).
  A3R   A3 + identity + 2 reputation planes (each agent's clean / eat EMA on its cell).
  A3Rs  like A3R, but reputations are shown on a randomly permuted body (control).
  A3T   A3 + threshold features (clean_gap, growth): how far the river is from paying off. (option 3)
  A3V   A3 + view gating: the visible window grows with the agent's own recent cleaning,
        from ENV_KWARGS view_size_min (default 5) up to obs_size. Run with obs_size > 5. (option 1)
  A3Vs  like A3V, but the window follows another agent's cleaning (control).
  A3C   A3 + role recommendation: 2 agents told "clean now", rotating every 100 steps. (option 2)
  A3CV  A3C + A3V together.
  A2, C1-C3: not implemented yet.

Randomized start pollution is an env setting, not a condition:
ENV_KWARGS.initial_dirt_fraction_range=[lo,hi].
"""
import jax.numpy as jnp

from suffix.global_state import BASE_DIM, TIME_INDEX

IMPLEMENTED = ("A0", "A1", "AZ", "A3", "A3I", "A3R", "A3Rs", "A3T", "A3V", "A3Vs", "A3C", "A3CV")

# Env kwargs (socialjax clean_up options) per condition. Missing = all off.
_ENV_KWARGS = {
    "A3I": {"identity_channels": True},
    "A3R": {"identity_channels": True, "reputation_channels": True},
    "A3Rs": {"identity_channels": True, "reputation_channels": True, "reputation_shuffle": True},
    "A3V": {"view_gating": True},
    "A3Vs": {"view_gating": True, "view_gating_shuffle": True},
    "A3C": {"role_recommendation": True},
    "A3CV": {"role_recommendation": True, "view_gating": True},
}
_ENV_KEYS = ("identity_channels", "reputation_channels", "reputation_shuffle",
             "view_gating", "view_gating_shuffle", "role_recommendation")


def check_condition(condition):
    if condition not in IMPLEMENTED:
        raise NotImplementedError(f"condition {condition!r} is not implemented. Implemented: {IMPLEMENTED}")


def uses_suffix(condition):
    return condition != "A0"


def condition_env_kwargs(condition):
    """Env options the condition sets. Every key is always given, so a stale value can't leak in."""
    check_condition(condition)
    on = _ENV_KWARGS.get(condition, {})
    return {k: bool(on.get(k, False)) for k in _ENV_KEYS}


def apply_condition(condition, gs):
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the suffix:
    [..., SUFFIX_DIM] for A3T, else the first BASE_DIM values ([..., BASE_DIM])."""
    if condition == "A3T":
        return gs
    base = gs[..., :BASE_DIM]
    if condition in ("A3", "A3I", "A3R", "A3Rs", "A3V", "A3Vs", "A3C", "A3CV"):
        return base
    if condition == "AZ":
        return jnp.zeros_like(base)
    if condition == "A1":
        keep = jnp.zeros(BASE_DIM, dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(keep, base, 0.0)
    raise NotImplementedError(f"apply_condition: {condition!r}")
