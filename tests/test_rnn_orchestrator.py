"""Unit tests for the 599J recurrent agents and the learned two-phase orchestrator (OLg, OLs).
Run: python -m pytest tests/test_rnn_orchestrator.py"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import socialjax
from suffix import orchestrator as orch
from suffix.conditions import apply_condition, uses_orchestrator
from suffix.network import RecurrentActorCritic, lstm_init_carry


def cleanup(n=3):
    return socialjax.make("clean_up", num_agents=n, num_inner_steps=1000, obs_size=5, cnn=True, jit=True,
                          initial_dirt_fraction=None, initial_dirt_fraction_range=[0.2, 0.6])


def test_orchestrator_learns_a_step_signal():
    """A 4-level target that depends on one input: the 4 messages should separate it (R2 near 1)."""
    x = jax.random.uniform(jax.random.PRNGKey(0), (4096, 8))
    y = jnp.floor(x[:, 2] * 4)[:, None]
    y = orch.scale_targets(y)
    st = orch.init_orchestrator(jax.random.PRNGKey(1), 8, 4, 1, lr=3e-3)
    st, m = orch.fit_orchestrator(st, x, y, steps=1500)
    assert float(m["orch_r2"]) > 0.9
    assert all(float(m[f"orch_code_{k}_freq"]) > 0.1 for k in range(4))


def test_message_is_one_hot():
    st = orch.init_orchestrator(jax.random.PRNGKey(0), 5, 4, 3)
    msg = orch.message(st, jax.random.normal(jax.random.PRNGKey(1), (7, 5)), 4, 3)
    np.testing.assert_array_equal(np.asarray(msg.sum(-1)), np.ones(7))


def test_generic_features_are_task_free_and_bounded():
    env = cleanup()
    n_items = orch.n_item_types(env)
    _, state = env.reset(jax.random.PRNGKey(0))
    f = np.asarray(orch.generic_features(env, state, n_items, 1000))
    assert f.shape == (n_items + 6,)
    assert np.all(f >= 0) and np.all(f <= 1)
    assert f[:n_items].sum() == pytest.approx(1.0, abs=1e-5)  # item shares of the recently seen cells
    hv = socialjax.make("harvest_common_open", num_agents=3, num_inner_steps=1000, shared_rewards=False, obs_size=5)
    _, hs = hv.reset(jax.random.PRNGKey(0))
    assert orch.generic_features(hv, hs, orch.n_item_types(hv), 1000).shape == (orch.n_item_types(hv) + 6,)


def test_ema_trend_is_zero_at_episode_start():
    feat = jax.random.uniform(jax.random.PRNGKey(0), (2, 16))
    ema = orch.ema_init(feat, 10)
    np.testing.assert_array_equal(np.asarray(orch.orch_input(feat, ema)[:, 16:]), np.zeros((2, 10)))


def test_recurrent_network_step_equals_sequence():
    """Stepping one time step at a time gives the same outputs as one call on the whole sequence."""
    net = RecurrentActorCritic(9, hidden=16)
    T, B = 5, 2
    img = jax.random.normal(jax.random.PRNGKey(0), (T, B, 5, 5, 19))
    suf = jax.random.normal(jax.random.PRNGKey(1), (T, B, 4))
    p = net.init(jax.random.PRNGKey(2), lstm_init_carry(B, 16), img[:1], suf[:1])
    _, pi_seq, v_seq = net.apply(p, lstm_init_carry(B, 16), img, suf)
    h = lstm_init_carry(B, 16)
    for t in range(T):
        h, pi_t, v_t = net.apply(p, h, img[t:t + 1], suf[t:t + 1])
        np.testing.assert_allclose(np.asarray(v_t[0]), np.asarray(v_seq[t]), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(np.asarray(pi_t.logits[0]), np.asarray(pi_seq.logits[t]), rtol=1e-4, atol=1e-5)


def test_suffix_projection_starts_at_zero_effect():
    """A suffix has no effect at initialisation (so the zero message of the watch phase is neutral)."""
    net = RecurrentActorCritic(9, hidden=16)
    img = jax.random.normal(jax.random.PRNGKey(0), (3, 2, 5, 5, 19))
    p = net.init(jax.random.PRNGKey(2), lstm_init_carry(2, 16), img, jnp.zeros((3, 2, 4)))
    _, _, v0 = net.apply(p, lstm_init_carry(2, 16), img, jnp.zeros((3, 2, 4)))
    _, _, v1 = net.apply(p, lstm_init_carry(2, 16), img, jnp.ones((3, 2, 4)))
    np.testing.assert_array_equal(np.asarray(v0), np.asarray(v1))


def test_ol_conditions_do_not_use_the_global_state():
    assert uses_orchestrator("OLs") and uses_orchestrator("OLg") and not uses_orchestrator("A3oT")
    with pytest.raises(AssertionError):
        apply_condition("OLs", jnp.ones((1, 12)))
