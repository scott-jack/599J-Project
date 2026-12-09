"""Unit tests for the 599J global-state suffix (suffix/). Run: python -m pytest tests/test_suffix.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Items
from suffix.conditions import (INVENTORY_CHANNELS, agent_suffix, apply_condition, check_condition, draw_designated,
                               init_tracker, mask_obs, redraw_designated, suffix_dim, update_tracker, uses_suffix)
from suffix.global_state import SUFFIX_DIM, TIME_INDEX, make_beam_hits, make_cleanup_global_state, river_zone_mask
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
    a3t = np.asarray(apply_condition("A3-t", gs))
    np.testing.assert_array_equal(a3t[:, TIME_INDEX], 0.0)
    keep = np.arange(gs.shape[-1]) != TIME_INDEX
    np.testing.assert_array_equal(a3t[:, keep], np.asarray(gs)[:, keep])
    assert not uses_suffix("A0") and uses_suffix("A1") and uses_suffix("A3") and uses_suffix("A3-t")
    check_condition("A3-t")
    with pytest.raises(NotImplementedError):
        check_condition("A2")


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


def test_a5a_suffix_one_bit_per_env():
    gs = jnp.array([[0.3, 0.2, 0.5, 0.7], [0.1, 0.0, 1.0, 0.25], [0.5, 0.5, 0.5, 0.5]])
    designated = jnp.array([2, 0, 6])
    assert suffix_dim("A5a") == SUFFIX_DIM + 1 and suffix_dim("A3-t") == SUFFIX_DIM
    sufs = np.stack([np.asarray(agent_suffix("A5a", gs, designated, i)) for i in range(7)])  # [agent, env, dim]
    assert sufs.shape == (7, 3, SUFFIX_DIM + 1)
    np.testing.assert_array_equal(sufs[..., -1].sum(0), 1.0)  # exactly one designated agent per env
    np.testing.assert_array_equal(np.argmax(sufs[..., -1], axis=0), np.asarray(designated))
    for i in range(7):  # shared part = A3-t (time zeroed), the same for every agent
        np.testing.assert_array_equal(sufs[i, :, :SUFFIX_DIM], np.asarray(apply_condition("A3-t", gs)))
    # other conditions ignore `designated`
    np.testing.assert_array_equal(agent_suffix("A3", gs, designated, 2), gs)
    check_condition("A5a")


def test_designated_redraw_only_on_episode_end():
    d = draw_designated(jax.random.PRNGKey(0), 4096, 7)
    counts = np.bincount(np.asarray(d), minlength=7)
    assert counts.min() > 4096 / 7 * 0.85  # roughly uniform
    done = jnp.arange(4096) % 2 == 0
    d2 = redraw_designated(jax.random.PRNGKey(1), d, done, 7)
    np.testing.assert_array_equal(np.asarray(d2)[1::2], np.asarray(d)[1::2])  # unchanged where not done
    assert (np.asarray(d2)[0::2] != np.asarray(d)[0::2]).mean() > 0.8  # redrawn where done (6/7 differ)


def test_designated_fixed_within_episode_and_redrawn_across():
    """Same loop as the trainer: redraw on done['__all__'] from the wrapped env."""
    from socialjax.wrappers.baselines import LogWrapper
    ep = 10
    env = LogWrapper(socialjax.make("clean_up", num_agents=7, num_inner_steps=ep, obs_size=7,
                                    initial_dirt_fraction=0.3), replace_info=False)
    n_envs = 64
    _, state = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), n_envs))
    designated = draw_designated(jax.random.PRNGKey(1), n_envs, 7)

    def step(carry, key):
        state, designated = carry
        k1, k2 = jax.random.split(key)
        acts = [jnp.full((n_envs,), 6) for _ in range(7)]  # stay
        _, state, _, done, _ = jax.vmap(env.step)(jax.random.split(k1, n_envs), state, acts)
        new = redraw_designated(k2, designated, done["__all__"], 7)
        return (state, new), (designated, done["__all__"])

    _, (des, done) = jax.lax.scan(step, (state, designated), jax.random.split(jax.random.PRNGKey(2), 3 * ep))
    des, done = np.asarray(des), np.asarray(done)
    ends = np.flatnonzero(done.all(1))
    np.testing.assert_array_equal(ends, [ep - 1, 2 * ep - 1, 3 * ep - 1])
    for k in range(3):
        block = des[k * ep:(k + 1) * ep]
        assert (block == block[0]).all()  # fixed within an episode
    assert (des[0] != des[ep]).mean() > 0.7 and (des[ep] != des[2 * ep]).mean() > 0.7  # redrawn across episodes



def test_mask_obs_hides_apple_counts(env):
    obs, state = env.reset(jax.random.PRNGKey(0))
    state = state.replace(agent_invs=state.agent_invs.at[:, 0].set(jnp.arange(7, dtype=jnp.int8) + 3))
    obs = env.get_obs(state)
    assert float(obs[..., 16].max()) > 0  # own count is visible in the stock observation
    for cond in ("A3-t-noinv", "A3-t-hunger", "A0-noinv", "A3-noinv"):
        m = mask_obs(cond, obs)
        assert float(jnp.abs(m[..., jnp.asarray(INVENTORY_CHANNELS)]).max()) == 0.0
        other = [c for c in range(obs.shape[-1]) if c not in INVENTORY_CHANNELS]
        assert jnp.array_equal(m[..., jnp.asarray(other)], obs[..., jnp.asarray(other)])
    for cond in ("A0", "A3", "A3-t", "A5a"):
        assert jnp.array_equal(mask_obs(cond, obs), obs)


def test_tracker_decays_and_resets():
    tr = init_tracker(2, 3)
    ate = jnp.array([[1, 0, 0], [1, 1, 1]], bool)
    shots = jnp.array([[0, 1, 1], [0, 0, 0]], bool)
    tr = update_tracker(tr, ate, shots, jnp.array([False, False]))
    assert jnp.allclose(tr["own"], ate.astype(jnp.float32)) and jnp.allclose(tr["clean"], jnp.array([2.0, 0.0]))
    tr = update_tracker(tr, jnp.zeros((2, 3), bool), jnp.zeros((2, 3), bool), jnp.array([False, True]))
    assert jnp.allclose(tr["own"][0], jnp.array([0.98, 0, 0]))  # decay 1 - 1/50
    assert jnp.allclose(tr["clean"][0], 2 * 0.95)  # decay 1 - 1/20
    assert float(jnp.abs(tr["own"][1]).sum()) == 0.0 and float(tr["clean"][1]) == 0.0  # episode ended: reset


def test_hunger_suffix_is_per_agent():
    gs = jnp.ones((2, SUFFIX_DIM))
    tr = {"own": jnp.array([[10.0, 0.0], [0.0, 5.0]]), "clean": jnp.array([10.0, 0.0])}
    assert suffix_dim("A3-t-hunger") == SUFFIX_DIM + 3
    s0, s1 = agent_suffix("A3-t-hunger", gs, None, 0, tr), agent_suffix("A3-t-hunger", gs, None, 1, tr)
    assert s0.shape == (2, SUFFIX_DIM + 3)
    assert float(s0[0, TIME_INDEX]) == 0.0  # A3-t: no time
    assert jnp.allclose(s0[:, SUFFIX_DIM:], jnp.array([[1.0, 0.2, 1.0], [0.0, 0.1, 0.0]]))
    assert jnp.allclose(s1[:, SUFFIX_DIM], jnp.array([0.0, 0.5]))
    assert jnp.array_equal(agent_suffix("A3-t-noinv", gs, None, 0, tr), apply_condition("A3-t", gs))


def test_beam_hits_counts_dirt_in_front(env):
    _, state = env.reset(jax.random.PRNGKey(0))
    beam = make_beam_hits(env)
    # put agent 0 on an empty cell next to river cells, facing each direction; compare with a manual count
    locs = np.asarray(state.potential_dirt_and_dirt_locs)
    grid = np.asarray(state.grid).copy()
    grid[locs[:, 0], locs[:, 1]] = Items.dirt
    from socialjax.environments.cleanup.clean_up import STEP
    step = np.asarray(STEP[:, :2]).astype(int)
    r, c = locs[0]
    r, c = int(r), int(c) - 2 if c >= 2 else int(c) + 2
    grid[r, c] = Items.empty
    seen = []
    for o in range(4):
        loc = state.agent_locs.at[0].set(jnp.array([r, c, o], dtype=state.agent_locs.dtype))
        f = step[o]
        cells = [np.array([r, c]) + f, np.array([r, c]) + 2 * f, np.array([r, c]) + f + step[(o + 1) % 4],
                 np.array([r, c]) + f + step[(o - 1) % 4]]
        want = sum(1 for x in cells if 0 <= x[0] < grid.shape[0] and 0 <= x[1] < grid.shape[1]
                   and grid[x[0], x[1]] == Items.dirt)
        got = int(beam(state.replace(grid=jnp.asarray(grid), agent_locs=loc))[0])
        assert got == want
        seen.append(got)
    assert max(seen) > 0  # at least one direction points at the (all-dirt) river


def test_a0_noinv_and_a3_noinv():
    gs = jnp.arange(SUFFIX_DIM, dtype=jnp.float32)[None] + 1.0
    assert not uses_suffix("A0-noinv") and uses_suffix("A3-noinv")
    assert jnp.array_equal(agent_suffix("A3-noinv", gs, None, 0), gs)  # time kept
    assert suffix_dim("A3-noinv") == SUFFIX_DIM
