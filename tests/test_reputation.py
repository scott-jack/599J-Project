"""Unit tests for the 599J identity / reputation planes and randomized start pollution
in Cleanup (socialjax/environments/cleanup/clean_up.py). Run: python -m pytest tests/test_reputation.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Actions, Items
from suffix.conditions import condition_env_kwargs

N = 7
BASE = dict(num_agents=N, num_inner_steps=1000, obs_size=7, shared_rewards=False)
N_STOCK = len(Items) - 1 + 10  # stock channel count


def make(**kw):
    return socialjax.make("clean_up", **{**BASE, "initial_dirt_fraction": 0.3, **kw})


def rollout(env, n_steps, seed=0):
    obs, state = env.reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)
    out = []
    for _ in range(n_steps):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, env.action_space().n))
        obs, state, rew, _, info = env.step(k2, state, acts)
        out.append((obs, state, rew, info))
    return out


@pytest.mark.parametrize("cond", ["A3I", "A3R", "A3Rs"])
def test_options_do_not_change_dynamics(cond):
    """Extra planes are appended; the stock channels, rewards and grid are unchanged."""
    a, b = rollout(make(), 60), rollout(make(**condition_env_kwargs(cond)), 60)
    for (oa, sa, ra, _), (ob, sb, rb, _) in zip(a, b):
        np.testing.assert_array_equal(np.asarray(oa), np.asarray(ob[..., :N_STOCK]))
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        np.testing.assert_array_equal(np.asarray(sa.grid), np.asarray(sb.grid))


@pytest.mark.parametrize("cond,extra", [("A3", 0), ("A3I", N), ("A3R", N + 2), ("A3Rs", N + 2)])
def test_observation_space_matches_obs(cond, extra):
    env = make(**condition_env_kwargs(cond))
    obs, _ = env.reset(jax.random.PRNGKey(0))
    assert obs.shape == (N, 7, 7, N_STOCK + extra)
    assert env.observation_space()[1] == obs.shape[1:]


def test_identity_planes():
    env = make(identity_channels=True)
    obs, state = env.reset(jax.random.PRNGKey(5))
    id_planes = np.asarray(obs[..., N_STOCK:N_STOCK + N])
    for a in range(N):
        # Each cell holds at most one agent, and an agent sees itself exactly once.
        assert id_planes[a].sum(-1).max() <= 1
        assert id_planes[a, ..., a].sum() == 1
        # The identity planes, summed over agents other than a, equal the stock "other agent" channel.
        other = id_planes[a].sum(-1) - id_planes[a, ..., a]
        other_stock = np.asarray(obs[a, ..., len(Items) - 1 + 1])  # extension: [self, other, ...]
        np.testing.assert_array_equal(other, other_stock)


def test_reputation_ema_and_planes():
    env = make(identity_channels=True, reputation_channels=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    # Put agent 0 on a free cell one row above a dirt cell, facing it (direction 0:
    # STEP[0] = (+1, 0), i.e. toward higher row index), and clean.
    dirt_locs = np.asarray(state.potential_dirt_and_dirt_locs)[np.asarray(state.potential_dirt_and_dirt_label) == Items.dirt]
    grid = np.asarray(state.grid)
    free = (Items.empty, Items.potential_dirt)
    target = next(((r, c) for r, c in dirt_locs if r >= 1 and grid[r - 1, c] in free), None)
    assert target is not None
    r, c = target
    locs = np.asarray(state.agent_locs).copy()
    g = grid.copy()
    g[locs[0, 0], locs[0, 1]] = Items.empty
    locs[0] = (r - 1, c, 0)
    g[r - 1, c] = int(env._agents[0])
    new_locs = jnp.asarray(locs, jnp.int16)
    # step() starts by moving agents to reborn_locs, so set both.
    state = state.replace(agent_locs=new_locs, reborn_locs=new_locs, grid=jnp.asarray(g, jnp.int16))
    acts = [Actions.zap_clean] + [Actions.stay] * (N - 1)
    obs, state2, _, _, info = env.step(jax.random.PRNGKey(1), state, acts)
    hits = np.asarray(info["clean_hits"])
    assert hits[0] >= 1 and hits[1:].sum() == 0
    rep = np.asarray(state2.reputation)
    assert rep[0, 0] == pytest.approx(0.01 * hits[0])
    assert np.all(rep[1:, 0] == 0)
    # Plane values: agent 0 sees its own clean reputation on its own cell.
    rep_plane = np.asarray(obs[0, ..., N_STOCK + N])
    self_cell = np.asarray(obs[0, ..., len(Items) - 1]) == 1
    # rel 1e-3: on GPUs the plane comes from a TF32 einsum (0.03 -> 0.029999).
    assert rep_plane[self_cell].item() == pytest.approx(float(rep[0, 0]), rel=1e-3)


def test_reputation_resets_each_episode():
    env = make(reputation_channels=True, num_inner_steps=20)
    out = rollout(env, 20)
    _, last_state, _, _ = out[-1]
    assert int(last_state.inner_t) == 0  # auto-reset happened on step 20
    assert float(jnp.abs(last_state.reputation).sum()) == 0.0


def test_shuffle_permutes_values():
    env = make(identity_channels=True, reputation_channels=True, reputation_shuffle=True)
    perms = {tuple(np.asarray(env.reset(jax.random.PRNGKey(s))[1].rep_perm)) for s in range(10)}
    assert all(sorted(p) == list(range(N)) for p in perms)
    assert len(perms) > 1
    _, state = env.reset(jax.random.PRNGKey(0))
    state = state.replace(reputation=jnp.stack([jnp.arange(N) / 10.0, jnp.zeros(N)], -1).astype(jnp.float32))
    obs = env.step(jax.random.PRNGKey(1), state, [Actions.stay] * N)[0]
    # Shown values are a permutation of the true ones (decayed by one step, nobody cleaned).
    true = np.sort(np.asarray(jnp.arange(N) / 10.0 * env.reputation_decay))
    shown = []
    for a in range(N):
        self_cell = np.asarray(obs[a, ..., len(Items) - 1]) == 1
        shown.append(np.asarray(obs[a, ..., N_STOCK + N])[self_cell].item())
    np.testing.assert_allclose(np.sort(shown), true, rtol=1e-5)
    assert not np.allclose(shown, np.asarray(jnp.arange(N) / 10.0 * env.reputation_decay))


def test_randomized_start_pollution():
    env = socialjax.make("clean_up", **BASE, initial_dirt_fraction_range=[0.2, 0.6])
    lo, hi = env.initial_dirt_count_range
    counts = []
    for s in range(30):
        _, state = env.reset(jax.random.PRNGKey(s))
        k = int(jnp.sum(state.potential_dirt_and_dirt_label == Items.dirt))
        assert lo <= k <= hi
        # The grid shows the same dirt as the labels from the first observation.
        locs = np.asarray(state.potential_dirt_and_dirt_locs)
        assert int(np.sum(np.asarray(state.grid)[locs[:, 0], locs[:, 1]] == Items.dirt)) == k
        counts.append(k)
    assert len(set(counts)) > 5


def test_range_and_fixed_are_exclusive():
    with pytest.raises(AssertionError):
        socialjax.make("clean_up", **BASE, initial_dirt_fraction=0.3, initial_dirt_fraction_range=[0.2, 0.6])
