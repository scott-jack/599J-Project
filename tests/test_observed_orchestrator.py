"""Unit tests for the 599J observed-only orchestrator: memory built from the agents' views,
observed suffix estimates, and the apple pointer (A3o, A3oP, A3oPg, A3oPgs, A3oC, A3oT).
Run: python -m pytest tests/test_observed_orchestrator.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Actions, Items
from suffix.conditions import apply_condition, condition_env_kwargs
from suffix.global_state import SUFFIX_NAMES, make_cleanup_global_state

N = 7
N_STOCK = len(Items) - 1 + 10
BASE = dict(num_agents=N, num_inner_steps=1000, shared_rewards=False, initial_dirt_fraction=0.3, obs_size=5)
IX = {n: i for i, n in enumerate(SUFFIX_NAMES)}


def make(**kw):
    return socialjax.make("clean_up", **{**BASE, **kw})


def stay(env, state, key=9):
    return env.step(jax.random.PRNGKey(key), state, [Actions.stay] * N)


def view_cells(env, state):
    """Map cells in any agent's 5x5 window, computed independently from the obs slicing."""
    mask = np.zeros((env.GRID_SIZE_ROW, env.GRID_SIZE_COL), bool)
    for loc in np.asarray(state.agent_locs):
        x, y = (int(v) - env.PADDING for v in env.get_obs_point(jnp.asarray(loc)))
        for r in range(x, x + env.OBS_SIZE):
            for c in range(y, y + env.OBS_SIZE):
                if 0 <= r < env.GRID_SIZE_ROW and 0 <= c < env.GRID_SIZE_COL:
                    mask[r, c] = True
    return mask


def test_memory_holds_exactly_what_agents_saw():
    env = make()
    _, state = env.reset(jax.random.PRNGKey(0))
    seen = np.asarray(state.seen_t) >= 0
    grid = np.asarray(state.grid)
    expect = view_cells(env, state) & (grid < len(Items))
    np.testing.assert_array_equal(seen, expect)
    np.testing.assert_array_equal(np.asarray(state.seen_item)[seen], grid[seen])
    assert seen.mean() < 0.5  # 7 agents x 5x5 cannot see most of the 19x28 map


def test_memory_keeps_last_seen_and_resets_each_episode():
    env = make(num_inner_steps=20)
    _, state = env.reset(jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)
    for t in range(19):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, 7))  # moves only
        _, state, _, _, _ = env.step(k2, state, acts)
        seen_t = np.asarray(state.seen_t)
        assert seen_t.max() == int(state.inner_t)
        now = view_cells(env, state) & (np.asarray(state.grid) < len(Items))
        assert np.all(seen_t[now] == int(state.inner_t))
    ever = (seen_t >= 0).sum()
    assert ever > now.sum()  # memory holds more than the current view
    _, state, _, _, _ = stay(env, state)  # step 20: episode resets
    assert int(state.inner_t) == 0
    assert np.asarray(state.seen_t).max() == 0 and (np.asarray(state.seen_t) >= 0).sum() < ever


def test_observed_estimates_match_truth_when_everything_is_seen():
    env = make()
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    full = state.replace(seen_item=state.grid, seen_t=jnp.zeros_like(state.seen_t))
    g = np.asarray(gs_fn(full))
    assert g[IX["o_river_cov"]] == pytest.approx(1.0) and g[IX["o_orchard_cov"]] == pytest.approx(1.0)
    assert g[IX["o_pollution"]] == pytest.approx(g[IX["pollution"]], abs=1e-6)
    assert g[IX["o_apples"]] == pytest.approx(g[IX["apples"]], abs=1e-6)
    assert g[IX["o_clean_gap"]] == pytest.approx(g[IX["clean_gap"]], abs=1e-6)
    assert g[IX["o_growth"]] == pytest.approx(g[IX["growth"]], abs=1e-6)


def test_observed_estimates_ignore_unseen_and_stale_cells():
    env = make()
    gs_fn = make_cleanup_global_state(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    blank = state.replace(seen_t=jnp.full_like(state.seen_t, -10 ** 6))
    g = np.asarray(gs_fn(blank))
    for n in ("o_pollution", "o_apples", "o_river_cov", "o_orchard_cov"):
        assert g[IX[n]] == 0.0, n
    stale = state.replace(seen_item=state.grid, seen_t=jnp.zeros_like(state.seen_t), inner_t=jnp.asarray(51))
    assert np.asarray(gs_fn(stale))[IX["o_river_cov"]] == 0.0  # seen 51 steps ago > K = 50


def ptr_planes(obs):
    return np.asarray(obs[:, 0, 0, -4:])  # access, has_target, rows, cols


@pytest.mark.parametrize("direction", [0, 1, 2, 3])
def test_pointer_matches_apple_position_in_obs(direction):
    """When the nearest apple is in the agent's own view, the pointer equals its obs offset."""
    env = make(apple_pointer=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    grid = np.asarray(state.grid).copy()
    grid[grid == Items.apple] = Items.empty  # remove all apples
    locs = np.asarray(state.agent_locs).copy()
    locs[:, 2] = direction
    # put agent 0 in the orchard and one apple 2 cells "forward-ish" of it, inside its view
    r0, c0 = 16, 5
    locs[0, :2] = (r0, c0)
    for a in range(1, N):  # other agents far away on the right
        locs[a, :2] = (7 + (a % 5), 20 + a // 5)
    grid[grid >= len(Items)] = Items.empty
    for a in range(N):
        grid[locs[a, 0], locs[a, 1]] = env._agents[a]
    ego = {0: (1, 1), 1: (1, -1), 2: (-1, -1), 3: (-1, 1)}[direction]  # some in-view cell
    o = env.get_obs_point(jnp.asarray(locs[0]))
    x0, y0 = int(o[0]) - env.PADDING, int(o[1]) - env.PADDING
    # pick an apple cell inside agent 0's window, not on the agent
    cand = [(r, c) for r in range(x0, x0 + 5) for c in range(y0, y0 + 5)
            if 0 <= r < env.GRID_SIZE_ROW and 0 <= c < env.GRID_SIZE_COL and (r, c) != (r0, c0)
            and grid[r, c] in (Items.empty,) and r >= 15]
    ar, ac = cand[len(cand) // 2]
    grid[ar, ac] = Items.apple
    state = state.replace(grid=jnp.asarray(grid, jnp.int16), agent_locs=jnp.asarray(locs, jnp.int16),
                          reborn_locs=jnp.asarray(locs, jnp.int16), inner_t=jnp.asarray(0))
    obs, state, _, _, _ = stay(env, state)
    assert np.asarray(state.grid)[ar, ac] == Items.apple
    o0 = np.asarray(obs[0])
    self_rc = np.argwhere(o0[..., len(Items) - 1] == 1)[0]
    apple_rc = np.argwhere(o0[..., Items.apple - 1] == 1)
    assert len(apple_rc) == 1
    p = ptr_planes(obs)[0]
    assert p[0] == 1 and p[1] == 1
    np.testing.assert_allclose(p[2:] * env.pointer_scale, apple_rc[0] - self_rc, atol=1e-4)


def test_pointer_gating_and_shuffle():
    env = make(apple_pointer=True, pointer_gating=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    obs, state, _, _, info = stay(env, state)
    np.testing.assert_array_equal(ptr_planes(obs), 0)  # nobody cleaned: no access, nothing sent
    rep = jnp.zeros((N, 2)).at[3, 0].set(0.5)
    obs, _, _, _, info = stay(env, state.replace(reputation=rep))
    p = ptr_planes(obs)
    assert p[3, 0] == 1 and np.all(p[np.arange(N) != 3] == 0)
    np.testing.assert_array_equal(np.asarray(info["pointer_access"]), p[:, 0])

    env_s = make(apple_pointer=True, pointer_gating=True, pointer_shuffle=True)
    _, state = env_s.reset(jax.random.PRNGKey(0))
    perm = np.asarray(state.rep_perm)
    obs, _, _, _, _ = stay(env_s, state.replace(reputation=rep))
    np.testing.assert_array_equal(ptr_planes(obs)[:, 0], (perm == 3).astype(np.float32))


def test_pointer_shape_and_dynamics_unchanged():
    a, b = make(), make(apple_pointer=True, pointer_gating=True)
    oa, sa = a.reset(jax.random.PRNGKey(1))
    ob, sb = b.reset(jax.random.PRNGKey(1))
    assert ob.shape[-1] == oa.shape[-1] + 4 and b.observation_space()[1] == ob.shape[1:]
    np.testing.assert_array_equal(np.asarray(ob[..., :N_STOCK]), np.asarray(oa))
    key = jax.random.PRNGKey(2)
    for _ in range(40):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, a.action_space().n))
        oa, sa, ra, _, _ = a.step(k2, sa, acts)
        ob, sb, rb, _, _ = b.step(k2, sb, acts)
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        np.testing.assert_array_equal(np.asarray(sa.grid), np.asarray(sb.grid))
        np.testing.assert_array_equal(np.asarray(ob[..., :N_STOCK]), np.asarray(oa))


@pytest.mark.parametrize("cond", ["A3o", "A3oP", "A3oPg", "A3oPgs", "A3oC", "A3oT"])
def test_observed_conditions_build_and_use_only_observed_values(cond):
    env = make(**condition_env_kwargs(cond))
    obs, state = env.reset(jax.random.PRNGKey(0))
    assert env.observation_space()[1] == obs.shape[1:]
    gs = make_cleanup_global_state(env)(state)
    # changing every true-state value leaves the observed suffix unchanged
    true_idx = [IX[n] for n in ("pollution", "apples", "clean_gap", "growth")]
    gs2 = gs.at[jnp.asarray(true_idx)].set(123.0)
    np.testing.assert_array_equal(np.asarray(apply_condition(cond, gs)), np.asarray(apply_condition(cond, gs2)))
