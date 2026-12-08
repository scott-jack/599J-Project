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
  -- observed-only ("o"): the orchestrator knows only what the agents saw (union of their views,
     with a last-seen memory), plus their reported positions and the clock. Suffix (6 values):
     o_pollution, o_apples, agents_at_river, time, o_river_cov, o_orchard_cov. --
  A3o    observed suffix.
  A3oP   + apple pointer to every agent (nearest recently seen apple, egocentric offset).
  A3oPg  + apple pointer only while the agent's own cleaning EMA >= pointer_tau (information as reward).
  A3oPgs like A3oPg, access set by another agent's cleaning (control).
  A3oC   + role recommendation.
  A3oT   + o_clean_gap, o_growth (8 values).
  A3oG   + o_clean_gap only (7 values): distance to the tipping point alone.
  A3oF   + the orchestrator's learned forecast of the group's reward over the next FORECAST_HORIZON
         steps (7 values; suffix/forecast.py). No task knowledge built in. Cleanup and Harvest.
  Harvest (env harvest_common_open) supports A0, A3o, A3oF. Its observed suffix (4 values) is
  o_apples, agents_in_orchard, time, o_orchard_cov (suffix/global_state.py HARVEST_NAMES).
  -- learned two-phase orchestrator (recurrent trainer only: --env cleanup_rnn_suffix; suffix/orchestrator.py).
     Agents see only the orchestrator's message (one of ORCH_CODES, one-hot), zero during the watch phase. --
  OLg    message learned to predict the group's reward over the next ORCH_HORIZON steps.
  OLs    message learned to predict each agent's surprise G_i - V_i (its return beyond its own estimate).
  -- validation block (logistics/plans/2026-12-07_validation.md); run with ENV_KWARGS.remove_apple_counter=true for "noinv" --
  A3-t   A3 without time: pollution, apples, agents_at_river (3 values). No clock in the suffix.
  A2     shuffled control: the first 3 values come from a random step of a different episode (the trainer
         keeps a buffer of the previous rollout's global states and samples from another env); time is real.
  A2-t   like A2 without time (3 values): realistic suffix statistics, no information, no clock.
  -- reputation block (logistics/plans/2026-12-08_reputation.md). Identity planes + 2 reputation planes
     (each visible agent's recent clean / eat EMA on its own cell, self included); rewards unchanged. --
  A0R    reputation only: no suffix, stock network input + identity + reputation planes.
  A0Rs   like A0R, but reputations shown on a randomly permuted body (new permutation each episode).
  A3-tR  A3-t (pollution, apples, agents at river) + identity + reputation planes.
  A3-tRs like A3-tR with shuffled reputations.
  C1-C3: not implemented yet.

Randomized start pollution is an env setting, not a condition:
ENV_KWARGS.initial_dirt_fraction_range=[lo,hi].
"""
import jax.numpy as jnp

from suffix.global_state import BASE_DIM, SUFFIX_NAMES, TIME_INDEX

# Observed-only values, in suffix order; each env uses the ones its global state has
# (Cleanup: o_pollution, o_apples, agents_at_river, time, o_river_cov, o_orchard_cov;
#  Harvest: o_apples, agents_in_orchard, time, o_orchard_cov).
_OBSERVED_ORDER = ("o_pollution", "o_apples", "agents_at_river", "agents_in_orchard", "time",
                   "o_river_cov", "o_orchard_cov")
OBSERVED = tuple(n for n in _OBSERVED_ORDER if n in SUFFIX_NAMES)
OBSERVED_T = OBSERVED + ("o_clean_gap", "o_growth")


def observed_names(names=SUFFIX_NAMES):
    return tuple(n for n in _OBSERVED_ORDER if n in names)


def uses_shuffle(condition):
    """A2 / A2-t: the trainer replaces the global state with one from another episode before apply_condition."""
    return condition in ("A2", "A2-t")


def uses_forecast(condition):
    return condition == "A3oF"


ORCH_CONDITIONS = ("OLg", "OLs")


def uses_orchestrator(condition):
    return condition in ORCH_CONDITIONS


def is_observed(condition):
    return condition.startswith("A3o")

IMPLEMENTED = ("A0", "A1", "AZ", "A3", "A3I", "A3R", "A3Rs", "A3T", "A3V", "A3Vs", "A3C", "A3CV",
               "A3o", "A3oP", "A3oPg", "A3oPgs", "A3oC", "A3oT", "A3oG", "A3oF", "OLg", "OLs", "A3-t", "A2", "A2-t",
               "A0R", "A0Rs", "A3-tR", "A3-tRs")
HARVEST_CONDITIONS = ("A0", "A3o", "A3oF", "OLg", "OLs")

# Env kwargs (socialjax clean_up options) per condition. Missing = all off.
_ENV_KWARGS = {
    "A3I": {"identity_channels": True},
    "A3R": {"identity_channels": True, "reputation_channels": True},
    "A3Rs": {"identity_channels": True, "reputation_channels": True, "reputation_shuffle": True},
    "A3V": {"view_gating": True},
    "A3Vs": {"view_gating": True, "view_gating_shuffle": True},
    "A3C": {"role_recommendation": True},
    "A3CV": {"role_recommendation": True, "view_gating": True},
    "A3oP": {"apple_pointer": True},
    "A3oPg": {"apple_pointer": True, "pointer_gating": True},
    "A3oPgs": {"apple_pointer": True, "pointer_gating": True, "pointer_shuffle": True},
    "A3oC": {"role_recommendation": True},
    "A0R": {"identity_channels": True, "reputation_channels": True},
    "A0Rs": {"identity_channels": True, "reputation_channels": True, "reputation_shuffle": True},
    "A3-tR": {"identity_channels": True, "reputation_channels": True},
    "A3-tRs": {"identity_channels": True, "reputation_channels": True, "reputation_shuffle": True},
}
NO_SUFFIX = ("A0", "A0R", "A0Rs")  # stock network input (no suffix vector)
_ENV_KEYS = ("identity_channels", "reputation_channels", "reputation_shuffle",
             "view_gating", "view_gating_shuffle", "role_recommendation",
             "apple_pointer", "pointer_gating", "pointer_shuffle")


def check_condition(condition):
    if condition not in IMPLEMENTED:
        raise NotImplementedError(f"condition {condition!r} is not implemented. Implemented: {IMPLEMENTED}")


def uses_suffix(condition):
    return condition not in NO_SUFFIX


def has_env_kwargs(condition):
    """True when the condition switches on extra env options (obs planes etc.)."""
    return condition in _ENV_KWARGS


def condition_env_kwargs(condition):
    """Env options the condition sets. Every key is always given, so a stale value can't leak in."""
    check_condition(condition)
    on = _ENV_KWARGS.get(condition, {})
    return {k: bool(on.get(k, False)) for k in _ENV_KEYS}


def apply_condition(condition, gs, names=SUFFIX_NAMES):
    """gs: float32[..., SUFFIX_DIM] true global state. Returns the suffix:
    first 6 values for A3T, observed estimates for A3o* (6, or 8 for A3oT), else the first
    BASE_DIM values ([..., BASE_DIM])."""
    if condition == "A3T":
        return gs[..., :6]
    ix = {n: i for i, n in enumerate(names)}
    obs = observed_names(names)
    if condition == "A3oT":
        return gs[..., jnp.asarray([ix[n] for n in obs + ("o_clean_gap", "o_growth")])]
    if condition == "A3oG":
        return gs[..., jnp.asarray([ix[n] for n in obs + ("o_clean_gap",)])]
    assert not uses_orchestrator(condition), f"{condition}: the suffix is the orchestrator's message (trainer)"
    if is_observed(condition):  # A3o, A3oP*, A3oC, A3oF (the forecast is appended by the trainer)
        return gs[..., jnp.asarray([ix[n] for n in obs])]
    assert names == SUFFIX_NAMES, f"condition {condition} is Cleanup-only"
    base = gs[..., :BASE_DIM]
    if condition in ("A3", "A3I", "A3R", "A3Rs", "A3V", "A3Vs", "A3C", "A3CV", "A2"):
        return base
    if condition in ("A3-t", "A2-t", "A3-tR", "A3-tRs"):
        return base[..., :TIME_INDEX]
    if condition == "AZ":
        return jnp.zeros_like(base)
    if condition == "A1":
        keep = jnp.zeros(BASE_DIM, dtype=bool).at[TIME_INDEX].set(True)
        return jnp.where(keep, base, 0.0)
    raise NotImplementedError(f"apply_condition: {condition!r}")
