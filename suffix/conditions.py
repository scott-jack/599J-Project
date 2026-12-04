"""Condition transforms: true global-state vector -> the suffix an agent sees,
plus the env options (extra observation planes) each condition switches on.

  A0    no suffix at all (stock network). apply_condition is not called.
  A1    zeros, except the real time component.
  AZ    all zeros, time included. Same network as A3: controls for "bigger input" alone.
  A3    true values.
  A3I   A3 + identity planes (one image plane per agent ID).
  A3R   A3 + identity + 2 reputation planes (each agent's clean / eat EMA on its cell).
  A3Rs  like A3R, but reputations are shown on a randomly permuted body (control).
  A2, C1-C3: not implemented yet.

Randomized start pollution is an env setting, not a condition:
ENV_KWARGS.initial_dirt_fraction_range=[lo,hi].
"""
import jax.numpy as jnp

from suffix.global_state import TIME_INDEX

IMPLEMENTED = ("A0", "A1", "AZ", "A3", "A3I", "A3R", "A3Rs")

# Env kwargs (socialjax clean_up options) per condition. Missing = all off.
_ENV_KWARGS = {
    "A3I": {"identity_channels": True},
    "A3R": {"identity_channels": True, "reputation_channels": True},
    "A3Rs": {"identity_channels": True, "reputation_channels": True, "reputation_shuffle": True},
}
_ENV_KEYS = ("identity_channels", "reputation_channels", "reputation_shuffle")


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
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the suffix, same shape."""
    if condition in ("A3", "A3I", "A3R", "A3Rs"):
        return gs
    if condition == "AZ":
        return jnp.zeros_like(gs)
    if condition == "A1":
        keep = jnp.zeros(gs.shape[-1], dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(keep, gs, 0.0)
    raise NotImplementedError(f"apply_condition: {condition!r}")
