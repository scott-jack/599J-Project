"""Condition transforms: true global-state vector -> the suffix an agent sees.

  A0  no suffix at all (stock network). apply_condition is not called.
  A1  zeros, except the real time component.
  A3  true values.
  A2, C1-C3: not implemented yet (Phase 3 continues).
"""
import jax.numpy as jnp

from suffix.global_state import TIME_INDEX, TIME_INDEX_WITH_SPAWN

IMPLEMENTED = ("A0", "A1", "A3", "B", "A3B")


def check_condition(condition, include_history=False):
    if condition not in IMPLEMENTED:
        raise NotImplementedError(f"condition {condition!r} is not implemented. Implemented: {IMPLEMENTED}")
    if condition in ("B", "A3B") and not include_history:
        raise ValueError(
            f"condition {condition} requires suffix_include_history=true"
        )


def uses_suffix(condition):
    return condition != "A0"


def apply_condition(condition, gs):
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the suffix, same shape."""
    if condition == "A3B":
        return gs
    if condition == "A1":
        time_index = TIME_INDEX_WITH_SPAWN if gs.shape[-1] == 5 else TIME_INDEX
        keep = jnp.zeros(gs.shape[-1], dtype=bool).at[time_index].set(True)
        return jnp.where(keep, gs, 0.0)
    if condition == "A3":
        if gs.shape[-1] == 6:
            return gs.at[..., 4:].set(0.0)
        return gs
    if condition == "B":
        if gs.shape[-1] != 6:
            raise ValueError("condition B requires a 6-slot history suffix")
        return gs.at[..., :3].set(0.0)
    raise NotImplementedError(f"apply_condition: {condition!r}")
