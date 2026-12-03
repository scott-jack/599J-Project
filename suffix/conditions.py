"""Condition transforms: true global-state vector -> the suffix an agent sees.

  A0  no suffix at all (stock network). apply_condition is not called.
  A1  zeros, except the real time component.
  A3  true values.
  A2, C1-C3: not implemented yet (Phase 3 continues).
"""
import jax.numpy as jnp

from suffix.global_state import TIME_INDEX

IMPLEMENTED = ("A0", "A1", "A3")


def check_condition(condition):
    if condition not in IMPLEMENTED:
        raise NotImplementedError(f"condition {condition!r} is not implemented. Implemented: {IMPLEMENTED}")


def uses_suffix(condition):
    return condition != "A0"


def apply_condition(condition, gs):
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the suffix, same shape."""
    if condition == "A3":
        return gs
    if condition == "A1":
        keep = jnp.zeros(gs.shape[-1], dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(keep, gs, 0.0)
    raise NotImplementedError(f"apply_condition: {condition!r}")
