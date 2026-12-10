"""Unit tests for the 599J "incentive information" options in Cleanup:
threshold features (A3T), view gating (A3V / A3Vs) and role recommendations (A3C).
Run: python -m pytest tests/test_incentive_info.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Actions, Items
from suffix.conditions import apply_condition, condition_env_kwargs
from suffix.global_state import BASE_DIM, SUFFIX_DIM, SUFFIX_NAMES, make_cleanup_global_state

N = 7
N_STOCK = len(Items) - 1 + 10
SELF = len(Items) - 1
BASE = dict(num_agents=N, num_inner_steps=1000, shared_rewards=False, initial_dirt_fraction=0.3)


def make(**kw):
    return socialjax.make("clean_up", **{**BASE, "obs_size": 5, **kw})


def with_dirt(env, state, k):
    """State with exactly k dirt cells (labels and grid)."""
    n = len(state.potential_dirt_and_dirt_locs)
    labels = jnp.where(jnp.arange(n) < k, Items.dirt, Items.potential_dirt).astype(jnp.int16)
    locs = state.potential_dirt_and_dirt_locs
    return state.replace(potential_dirt_and_dirt_label=labels, grid=state.grid.at[locs[:, 0], locs[:, 1]].set(labels))


def noop_obs(env, state):
    return env.step(jax.random.PRNGKey(9), state, [Actions.stay] * N)


# ---------- option 3: threshold features ----------

def test_threshold_features():
    env = make()
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    i_gap, i_growth = SUFFIX_NAMES.index("clean_gap"), SUFFIX_NAMES.index("growth")
    g66 = np.asarray(gs_fn(with_dirt(env, state, 66)))  # 66 / 167 = 0.395 < 0.4: apples grow
    g70 = np.asarray(gs_fn(with_dirt(env, state, 70)))
    g0 = np.asarray(gs_fn(with_dirt(env, state, 0)))
    assert g66[i_gap] == 0.0 and g66[i_growth] > 0.0
    assert g70[i_gap] == pytest.approx(4 / 81) and g70[i_growth] == 0.0
    assert g0[i_gap] == 0.0 and g0[i_growth] == pytest.approx(1.0)
    # growth equals the env's own regrowth probability / maxAppleGrowthRate
    f = 50 / 167
    g50 = np.asarray(gs_fn(with_dirt(env, state, 50)))
    assert g50[i_growth] == pytest.approx((0.4 - f) / 0.4, rel=1e-5)


def test_suffix_dims_per_condition():
    gs = jnp.ones((3, SUFFIX_DIM))
    assert apply_condition("A3T", gs).shape == (3, 6)
    assert apply_condition("A3oT", gs).shape == (3, 8)
    for c in ("A3o", "A3oP", "A3oPg", "A3oPgs", "A3oC"):
        assert apply_condition(c, gs).shape == (3, 6), c
    for c in ("A1", "AZ", "A3", "A3R", "A3V", "A3C", "A3CV"):
        assert apply_condition(c, gs).shape == (3, BASE_DIM), c


# ---------- option 1: view gating ----------

def gated(**kw):
    return make(obs_size=9, view_gating=True, **kw)


def test_view_gating_shape_and_min_window():
    env = gated()
    obs, _ = env.reset(jax.random.PRNGKey(0))
    assert obs.shape == (N, 9, 9, N_STOCK + 1)
    assert env.observation_space()[1] == obs.shape[1:]
    vis = np.asarray(obs[..., -1])
    np.testing.assert_array_equal(vis.reshape(N, -1).sum(1), 25)  # zero cleaning -> 5x5
    # Nothing outside the visible window leaks through.
    assert np.all(np.asarray(obs[..., :-1])[vis == 0] == 0)


@pytest.mark.parametrize("ema,size", [(0.0, 5), (0.07, 5), (0.1, 7), (0.19, 7), (0.2, 9), (0.9, 9)])
def test_view_size_levels(ema, size):
    env = gated()
    _, state = env.reset(jax.random.PRNGKey(0))
    rep = jnp.zeros((N, 2), jnp.float32).at[:, 0].set(ema / env.reputation_decay)  # one decay step happens in step()
    obs, _, _, _, info = noop_obs(env, state.replace(reputation=rep))
    np.testing.assert_array_equal(np.asarray(obs[..., -1]).reshape(N, -1).sum(1), size * size)


@pytest.mark.parametrize("direction", [0, 1, 2, 3])
def test_min_window_matches_native_5x5(direction):
    """The 5x5 visible part of a gated 9x9 view equals the native 5x5 view, in every facing direction."""
    e9, e5 = gated(), make(obs_size=5)
    _, state = e9.reset(jax.random.PRNGKey(3))
    locs = state.agent_locs.at[:, 2].set(direction)
    state = state.replace(agent_locs=locs, reborn_locs=locs)
    o9 = np.asarray(noop_obs(e9, state)[0])
    o5 = np.asarray(noop_obs(e5, state)[0])
    for a in range(N):
        vis = o9[a, ..., -1] == 1
        rows, cols = np.where(vis.any(1))[0], np.where(vis.any(0))[0]
        block = o9[a][rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1, :N_STOCK]
        np.testing.assert_array_equal(block, o5[a])


def test_view_gating_shuffle_uses_permuted_ema():
    env = gated(view_gating_shuffle=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    perm = np.asarray(state.rep_perm)
    ema = np.zeros(N, np.float32)
    ema[0] = 1.0  # only agent 0 cleans
    state = state.replace(reputation=jnp.stack([jnp.asarray(ema), jnp.zeros(N)], -1))
    obs = np.asarray(noop_obs(env, state)[0])
    sizes = obs[..., -1].reshape(N, -1).sum(1)
    expected = np.where(perm == 0, 81, 25)  # agent a gets the window of agent perm[a]
    np.testing.assert_array_equal(sizes, expected)


def test_view_gating_does_not_change_dynamics():
    a, b = make(obs_size=9), gated()
    _, sa = a.reset(jax.random.PRNGKey(1))
    _, sb = b.reset(jax.random.PRNGKey(1))
    key = jax.random.PRNGKey(2)
    for _ in range(40):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, a.action_space().n))
        _, sa, ra, _, _ = a.step(k2, sa, acts)
        _, sb, rb, _, _ = b.step(k2, sb, acts)
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        np.testing.assert_array_equal(np.asarray(sa.grid), np.asarray(sb.grid))


def test_view_gating_needs_bigger_window():
    with pytest.raises(AssertionError):
        make(obs_size=5, view_gating=True)


# ---------- option 2: role recommendation ----------

def test_roles_rotate_and_are_shown():
    env = make(role_recommendation=True)
    obs, state = env.reset(jax.random.PRNGKey(0))
    assert obs.shape[-1] == N_STOCK + 2
    seen = []
    for t in (0, 99, 100, 250):
        s = state.replace(inner_t=jnp.asarray(t))
        o, _, _, _, info = noop_obs(env, s)
        assigned = np.asarray(info["assigned"])
        assert assigned.sum() == 2
        seen.append(tuple(np.where(assigned)[0]))
        # the plane in the next obs shows the role for step t + 1 (same shift except at boundaries)
        roles_next = np.asarray(o[:, 0, 0, -2])
        progress = float(o[0, 0, 0, -1])
        assert progress == pytest.approx(((t + 1) % 100) / 100)
        if (t + 1) // 100 == t // 100:
            np.testing.assert_array_equal(roles_next, assigned)
    assert seen[0] == seen[1] and seen[1] != seen[2]  # rotation at the 100-step boundary


def test_role_info_without_option_is_hidden_control():
    env = make()
    obs, state = env.reset(jax.random.PRNGKey(0))
    assert obs.shape[-1] == N_STOCK
    info = noop_obs(env, state)[4]
    assert int(np.asarray(info["assigned"]).sum()) == 2


@pytest.mark.parametrize("cond", ["A3V", "A3Vs", "A3C", "A3CV"])
def test_condition_kwargs_build(cond):
    env = make(obs_size=9, **condition_env_kwargs(cond))
    obs, _ = env.reset(jax.random.PRNGKey(0))
    assert env.observation_space()[1] == obs.shape[1:]
