"""Unit tests for the validation block: hidden apple counter (noinv), A3-t / A2 / A2-t, Hughes inequity
aversion, and the evaluation statistics. Run: python -m pytest tests/test_validation.py"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from socialjax.environments.cleanup.clean_up import Actions
from algorithms.IPPO.ippo_cnn_cleanup_suffix import bank_sample, shuffled_gs
from suffix.conditions import apply_condition, condition_env_kwargs, uses_shuffle, uses_suffix
from suffix.global_state import SUFFIX_DIM, TIME_INDEX

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from eval_runs import exact_ranksum_p, gini_rows, iqm  # noqa: E402

N = 7


def cleanup(**kw):
    return socialjax.make("clean_up", **{"num_agents": N, "num_inner_steps": 1000, "obs_size": 7, "cnn": True,
                                         "jit": True, "shared_rewards": False, "initial_dirt_fraction": 0.3, **kw})


def run_pair(a, b, steps, seed=0):
    """Step two envs with the same keys and random actions; yields (obs_a, obs_b, r_a, r_b, state_a, state_b)."""
    _, sa = a.reset(jax.random.PRNGKey(seed))
    _, sb = b.reset(jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)
    for _ in range(steps):
        key, k1, k2 = jax.random.split(key, 3)
        acts = list(jax.random.randint(k1, (N,), 0, len(Actions)))
        oa, sa, ra, _, _ = a.step(k2, sa, acts)
        ob, sb, rb, _, _ = b.step(k2, sb, acts)
        yield oa, ob, ra, rb, sa, sb


def test_noinv_hides_only_the_counter_channels():
    changed = np.zeros(19, bool)
    for oa, ob, ra, rb, sa, sb in run_pair(cleanup(), cleanup(remove_apple_counter=True), 120):
        np.testing.assert_array_equal(np.asarray(sa.grid), np.asarray(sb.grid))
        np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
        assert np.all(np.asarray(ob)[..., 15:18] == 0)
        changed |= (np.asarray(oa) != np.asarray(ob)).reshape(-1, 19).any(0)
    assert set(np.nonzero(changed)[0]) <= {15, 16, 17}


def test_hughes_inequity_aversion_matches_the_formula():
    alpha, beta, lam = 5.0, 0.05, 0.975
    ia = cleanup(inequity_aversion=True, inequity_aversion_smoothing=lam,
                 inequity_aversion_alpha=alpha, inequity_aversion_beta=beta)
    e = np.zeros(N)
    ate = 0
    for _, _, r_ind, r_ia, _, _ in run_pair(cleanup(), ia, 200):
        r = np.asarray(r_ind, float)  # individual reward: N per apple
        e = lam * e + r
        diff = e[None, :] - e[:, None]  # [i, j] = e_j - e_i
        off = 1 - np.eye(N)
        expect = r - (alpha * (np.maximum(diff, 0) * off).sum(1) + beta * (np.maximum(-diff, 0) * off).sum(1)) / (N - 1)
        np.testing.assert_allclose(np.asarray(r_ia, float), expect, rtol=1e-4, atol=1e-4)
        ate += int(r.sum() > 0)
    assert ate > 0  # the check covered steps where someone ate


def test_suffix_conditions():
    gs = jnp.arange(SUFFIX_DIM, dtype=jnp.float32)[None] + 1
    np.testing.assert_array_equal(np.asarray(apply_condition("A3-t", gs)), [[1, 2, 3]])
    np.testing.assert_array_equal(np.asarray(apply_condition("A2-t", gs)), [[1, 2, 3]])
    np.testing.assert_array_equal(np.asarray(apply_condition("A2", gs)), [[1, 2, 3, 4]])
    assert uses_shuffle("A2") and uses_shuffle("A2-t") and not uses_shuffle("A3-t")


def test_shuffled_gs_comes_from_another_env_with_real_time():
    T, E, D = 6, 5, SUFFIX_DIM
    bank = jnp.broadcast_to(jnp.arange(E, dtype=jnp.float32)[None, :, None], (T, E, D))  # value = env index
    gs = jnp.full((E, D), 100.0).at[:, TIME_INDEX].set(0.5)
    for k in range(20):
        out = np.asarray(shuffled_gs(gs, bank, jax.random.PRNGKey(k)))
        src = out[:, 0]
        assert np.all(src != np.arange(E))  # never the env's own episode
        np.testing.assert_array_equal(out[:, TIME_INDEX], 0.5)
    row = np.asarray(bank_sample(gs[0], bank.reshape(-1, D), jax.random.PRNGKey(0)))
    assert row[TIME_INDEX] == 0.5 and row[0] in range(E)


def test_eval_statistics():
    assert exact_ranksum_p(np.arange(6) + 10.0, np.arange(6) * 1.0) == pytest.approx(2 / 924)
    assert exact_ranksum_p(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)
    np.testing.assert_allclose(gini_rows(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])),
                               [0.0, 2 / 3, 0.0])
    assert iqm([1, 2, 3, 4, 100, 5, 6, 7]) == pytest.approx(4.5)


def test_probe_channel_layout():
    """scripts/probe_runs.py edits channels by index: dirt is 7, potential dirt 6, self 9."""
    from probe_runs import CH_DIRT, CH_POT_DIRT, CH_SELF
    clean, _ = cleanup(initial_dirt_fraction=0.0).reset(jax.random.PRNGKey(0))
    dirty, _ = cleanup(initial_dirt_fraction=0.6).reset(jax.random.PRNGKey(0))
    changed = (np.asarray(clean) != np.asarray(dirty)).reshape(-1, 19).any(0)
    assert set(np.nonzero(changed)[0]) == {CH_POT_DIRT, CH_DIRT}
    assert np.asarray(dirty)[..., CH_DIRT].sum() > 0 and np.asarray(clean)[..., CH_DIRT].sum() == 0
    assert np.asarray(clean)[..., CH_SELF].sum() == N  # each agent sees itself once


def test_reputation_conditions():
    gs = jnp.arange(SUFFIX_DIM, dtype=jnp.float32)[None] + 1
    for c in ("A3-tR", "A3-tRs"):
        np.testing.assert_array_equal(np.asarray(apply_condition(c, gs)), [[1, 2, 3]])
    assert not uses_suffix("A0R") and not uses_suffix("A0Rs") and uses_suffix("A3-tR")
    for c in ("A0R", "A3-tR"):
        kw = condition_env_kwargs(c)
        assert kw["identity_channels"] and kw["reputation_channels"] and not kw["reputation_shuffle"]
    for c in ("A0Rs", "A3-tRs"):
        assert condition_env_kwargs(c)["reputation_shuffle"]
    assert not any(condition_env_kwargs("A0").values())


def test_reputation_planes_with_hidden_counter():
    """A0R obs: 19 stock channels + N identity + 2 reputation planes; the counter channels stay hidden."""
    env = cleanup(remove_apple_counter=True, **condition_env_kwargs("A0R"))
    obs, _ = env.reset(jax.random.PRNGKey(0))
    obs = np.asarray(obs)
    assert obs.shape[-1] == 19 + N + 2
    assert np.all(obs[..., 15:18] == 0)
    assert env.observation_space()[1] == obs.shape[1:]
