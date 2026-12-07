"""Unit tests for the 599J global-state suffix (suffix/). Run: python -m pytest tests/test_suffix.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Items
from suffix.conditions import apply_condition, check_condition, uses_suffix
from suffix.global_state import SUFFIX_DIM, TIME_INDEX, make_cleanup_global_state, river_zone_mask
from suffix.network import SuffixActorCritic


@pytest.fixture(scope="module")
def env():
    return socialjax.make("clean_up", num_agents=7, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=0.3)


def test_shape_dtype_and_reset_values(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    gs = gs_fn(state)
    assert gs.shape == (SUFFIX_DIM,) and gs.dtype == jnp.float32
    # initial_dirt_fraction=0.3: round(0.3 * 167) = 50 dirt cells -> 50 / 167
    assert abs(float(gs[0]) - 50 / 167) < 1e-6
    assert float(gs[1]) == 0.0  # no apples at reset
    assert float(gs[TIME_INDEX]) == 0.0


def test_pollution_matches_env_formula(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(1))
    dirt = int(jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt))
    denom = len(state.potential_dirt_and_dirt_locs) + len(env.RIVER)
    assert abs(float(gs_fn(state)[0]) - dirt / denom) < 1e-6


def test_jit_vmap_and_time_advances(env):
    gs_fn = jax.jit(jax.vmap(make_cleanup_global_state(env)))
    keys = jax.random.split(jax.random.PRNGKey(2), 3)
    _, states = jax.vmap(env.reset)(keys)
    acts = [jnp.full((3,), 6, dtype=jnp.int32) for _ in range(env.num_agents)]  # all "stay"
    _, states, _, _, _ = jax.vmap(env.step)(keys, states, acts)
    gs = gs_fn(states)
    assert gs.shape == (3, SUFFIX_DIM)
    np.testing.assert_allclose(np.asarray(gs[:, TIME_INDEX]), 1 / 1000, rtol=1e-6)
    assert np.all((np.asarray(gs) >= 0) & (np.asarray(gs) <= 1))


def test_apples_count(env):
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(3))
    locs = np.asarray(env.POTENTIAL_APPLE)[:5]
    grid = state.grid.at[locs[:, 0], locs[:, 1]].set(Items.apple)
    gs = gs_fn(state.replace(grid=grid))
    assert abs(float(gs[1]) - 5 / len(env.POTENTIAL_APPLE)) < 1e-6


def test_river_zone(env):
    zone = river_zone_mask(env)
    river = np.asarray(env.RIVER)
    assert zone[river[:, 0], river[:, 1]].all()  # river cells are in the zone
    apples = np.asarray(env.POTENTIAL_APPLE)
    assert not zone[apples[:, 0], apples[:, 1]].all()  # most of the orchard is not
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(4))
    on_river = jnp.tile(jnp.array([[river[0, 0], river[0, 1], 0]], dtype=state.agent_locs.dtype), (env.num_agents, 1))
    assert float(gs_fn(state.replace(agent_locs=on_river))[2]) == 1.0


def test_conditions():
    gs = jnp.array([[0.3, 0.2, 0.5, 0.7], [0.1, 0.0, 1.0, 0.25]])
    np.testing.assert_array_equal(apply_condition("A3", gs), gs)
    a1 = np.asarray(apply_condition("A1", gs))
    np.testing.assert_array_equal(a1[:, :TIME_INDEX], 0.0)
    np.testing.assert_array_equal(a1[:, TIME_INDEX], np.asarray(gs[:, TIME_INDEX]))
    assert not uses_suffix("A0") and uses_suffix("A1") and uses_suffix("A3")
    with pytest.raises(NotImplementedError):
        check_condition("C1")


def test_AZ_all_zero_and_reputation_conditions_use_true_values():
    gs = jnp.array([[0.3, 0.2, 0.5, 0.7], [0.1, 0.0, 1.0, 0.25]])
    az = apply_condition("AZ", gs)
    assert az.shape == gs.shape and az.dtype == gs.dtype
    np.testing.assert_array_equal(np.asarray(az), 0.0)  # time included
    for cond in ("A3I", "A3R", "A3Rs"):
        check_condition(cond)
        assert uses_suffix(cond)
        np.testing.assert_array_equal(apply_condition(cond, gs), gs)


def test_suffix_network_uses_suffix(env):
    shape = env.observation_space()[0].shape
    net = SuffixActorCritic(env.action_space().n)
    img = jnp.zeros((2, *shape))
    params = net.init(jax.random.PRNGKey(0), (img, jnp.zeros((2, SUFFIX_DIM))))
    pi0, v0 = net.apply(params, (img, jnp.zeros((2, SUFFIX_DIM))))
    pi1, v1 = net.apply(params, (img, jnp.ones((2, SUFFIX_DIM))))
    assert v0.shape == (2,) and pi0.logits.shape == (2, env.action_space().n)
    assert not np.allclose(np.asarray(v0), np.asarray(v1))  # the suffix reaches the critic
    assert not np.allclose(np.asarray(pi0.logits), np.asarray(pi1.logits))  # and the actor
