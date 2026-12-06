"""Unit tests for the 599J orchestrator forecast (A3oF), the gap-only condition (A3oG) and the
Harvest observed-only orchestrator. Run: python -m pytest tests/test_forecast_harvest.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.common_harvest.harvest_open import Actions, Items
from suffix.conditions import apply_condition
from suffix.forecast import agent_suffix, fit_forecaster, forecast_targets, init_forecaster
from suffix.global_state import HARVEST_NAMES, SUFFIX_DIM, SUFFIX_NAMES, global_state_spec

N = 7


# ---------- forecast ----------

def test_forecast_targets_window_sum_and_episode_end():
    T, E = 10, 2
    r = jnp.zeros((T, E, N)).at[3, 0, :].set(1.0).at[9, 1, 0].set(7.0)  # env 0: all eat at t=3; env 1: one agent, 7 at t=9
    y = np.asarray(forecast_targets(r, horizon=4, scale=2.0))
    # env 0: mean reward per agent-step at t=3 is 1; window of 4 covers t=3 from t=0..3
    np.testing.assert_allclose(y[:, 0], [0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0, 0, 0])
    # env 1: at t=9 the per-agent mean is 1; windows that reach t=9 start at t=6..9 (truncated at the end, still / H)
    np.testing.assert_allclose(y[:, 1], [0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0.5])


def test_fit_forecaster_learns_a_simple_map():
    x = jax.random.uniform(jax.random.PRNGKey(0), (4096, 6))
    y = 2.0 * x[:, 0] - x[:, 3] + 0.5
    st = init_forecaster(jax.random.PRNGKey(1), 6, lr=3e-3)
    st, m = fit_forecaster(st, x, y, steps=400)
    assert float(m["forecast_r2"]) > 0.95


def test_suffix_dims_for_new_conditions():
    gs = jnp.ones((3, SUFFIX_DIM))
    st = init_forecaster(jax.random.PRNGKey(0), 6)
    assert agent_suffix("A3oF", gs, SUFFIX_NAMES, st.params).shape == (3, 7)
    assert apply_condition("A3oG", gs).shape == (3, 7)
    np.testing.assert_array_equal(np.asarray(apply_condition("A3oG", gs))[:, :6], np.asarray(apply_condition("A3o", gs)))
    hg = jnp.ones((3, len(HARVEST_NAMES)))
    assert apply_condition("A3o", hg, HARVEST_NAMES).shape == (3, 4)
    sth = init_forecaster(jax.random.PRNGKey(0), 4)
    assert agent_suffix("A3oF", hg, HARVEST_NAMES, sth.params).shape == (3, 5)
    with pytest.raises(AssertionError):
        apply_condition("A3", hg, HARVEST_NAMES)


def test_forecast_input_is_observed_only():
    """The forecaster sees only observed values: changing the true values changes nothing."""
    st = init_forecaster(jax.random.PRNGKey(0), 6)
    gs = jax.random.uniform(jax.random.PRNGKey(2), (5, SUFFIX_DIM))
    true_idx = jnp.asarray([SUFFIX_NAMES.index(n) for n in ("pollution", "apples", "clean_gap", "growth")])
    a = agent_suffix("A3oF", gs, SUFFIX_NAMES, st.params)
    b = agent_suffix("A3oF", gs.at[:, true_idx].set(9.0), SUFFIX_NAMES, st.params)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


# ---------- Harvest orchestrator memory ----------

def harvest(**kw):
    return socialjax.make("harvest_common_open", **{"num_agents": N, "num_inner_steps": 1000, "shared_rewards": False,
                                                    "obs_size": 5, **kw})


def view_cells(env, state):
    mask = np.zeros((env.GRID_SIZE_ROW, env.GRID_SIZE_COL), bool)
    for loc in np.asarray(state.agent_locs):
        x, y = (int(v) - env.PADDING for v in env.get_obs_point(jnp.asarray(loc)))
        for r in range(max(x, 0), min(x + env.OBS_SIZE, env.GRID_SIZE_ROW)):
            for c in range(max(y, 0), min(y + env.OBS_SIZE, env.GRID_SIZE_COL)):
                mask[r, c] = True
    return mask


def test_harvest_memory_holds_what_agents_saw():
    env = harvest()
    _, state = env.reset(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)
    for _ in range(15):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, len(Actions)))
        _, state, _, _, info = env.step(k2, state, acts)
    seen_now = np.asarray(state.seen_t) == int(state.inner_t)
    expect = view_cells(env, state) & (np.asarray(state.grid) < len(Items))
    np.testing.assert_array_equal(seen_now, expect)
    g = np.asarray(state.grid)
    np.testing.assert_array_equal(np.asarray(state.seen_item)[seen_now], g[seen_now])
    for k in ("apples_eaten", "zap_action", "zapped"):
        assert np.asarray(info[k]).shape == (N,)


def test_harvest_global_state():
    env = harvest()
    gs_fn, names = global_state_spec(env)
    assert names == HARVEST_NAMES
    _, state = env.reset(jax.random.PRNGKey(0))
    full = state.replace(seen_item=state.grid, seen_t=jnp.zeros_like(state.seen_t))
    g = np.asarray(gs_fn(full))
    ix = {n: i for i, n in enumerate(names)}
    assert g[ix["o_orchard_cov"]] == pytest.approx(1.0)
    # agents may stand on apple cells (hidden in the grid): o_apples <= apples, equal up to those cells
    assert abs(g[ix["o_apples"]] - g[ix["apples"]]) < 0.1
    assert g[ix["time"]] == 0.0


def test_harvest_memory_does_not_change_dynamics():
    """Two envs with different memory windows (K) must produce identical grids and rewards."""
    a, b = harvest(orchestrator_recent_steps=50), harvest(orchestrator_recent_steps=5)
    _, sa = a.reset(jax.random.PRNGKey(3))
    _, sb = b.reset(jax.random.PRNGKey(3))
    key = jax.random.PRNGKey(4)
    for _ in range(30):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, len(Actions)))
        oa, sa, ra, _, _ = a.step(k2, sa, acts)
        ob, sb, rb, _, _ = b.step(k2, sb, acts)
        np.testing.assert_array_equal(np.asarray(sa.grid), np.asarray(sb.grid))
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        np.testing.assert_array_equal(np.asarray(oa), np.asarray(ob))
