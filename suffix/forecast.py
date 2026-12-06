"""599J: the orchestrator's learned forecast (conditions A3oF; Cleanup and Harvest).

The orchestrator fits a small regression model, from the observed-only suffix it already shares
(what the agents saw), to the group's reward over the next H steps. It broadcasts the prediction
as one more suffix value. Nothing about the task (thresholds, regrowth rules) is built in: the
forecast is whatever the observed state says about the group's near future.

  target[t] = FORECAST_SCALE / (H * N) * sum_{k=0}^{H-1} sum_agents reward[t + k]
              (steps past the end of the episode count as 0)

Training: after every rollout, FORECAST_STEPS full-batch Adam steps on the squared error over the
rollout's (suffix, target) pairs. The forecast used during a rollout comes from the parameters
at the start of that rollout. Needs rollouts aligned with episodes (NUM_STEPS == episode length).
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import numpy as np


class Forecaster(nn.Module):
    hidden: int = 64

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        return jnp.squeeze(x, -1)


def forecast_targets(rewards, horizon, scale):
    """rewards: [T, E, N] per-agent rewards of one episode-aligned rollout.
    Returns [T, E]: scale * mean group reward per agent-step over steps t .. t+H-1 (0 past T)."""
    r = rewards.sum(-1) / rewards.shape[-1]  # [T, E]
    T = r.shape[0]
    cs = jnp.concatenate([jnp.zeros_like(r[:1]), jnp.cumsum(r, axis=0)], axis=0)  # [T+1, E]
    end = jnp.minimum(jnp.arange(T) + horizon, T)
    return scale * (cs[end] - cs[:T]) / horizon


def init_forecaster(rng, in_dim, lr=1e-3):
    net = Forecaster()
    params = net.init(rng, jnp.zeros((1, in_dim)))
    return TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(lr))


def fit_forecaster(state, x, y, steps):
    """x: [B, D] observed suffixes, y: [B] targets. Full-batch Adam steps. Returns (state, metrics)."""
    def loss_fn(p):
        return jnp.mean(jnp.square(state.apply_fn(p, x) - y))

    def body(s, _):
        loss, g = jax.value_and_grad(loss_fn)(s.params)
        return s.apply_gradients(grads=g), loss

    state, losses = jax.lax.scan(body, state, None, length=steps)
    pred = state.apply_fn(state.params, x)
    mse = jnp.mean(jnp.square(pred - y))
    r2 = 1.0 - mse / (jnp.var(y) + 1e-12)
    return state, {"forecast_mse": mse, "forecast_r2": r2, "forecast_mean": pred.mean(), "forecast_target_mean": y.mean()}


def agent_suffix(condition, gs, names, forecaster_params=None):
    """The suffix every agent sees: the condition's values, plus the forecast for A3oF.
    gs: [..., len(names)] global-state vector (true and observed values)."""
    from suffix.conditions import apply_condition, uses_forecast
    base = apply_condition(condition, gs, names)
    if uses_forecast(condition):
        f = Forecaster().apply(forecaster_params, base)
        base = jnp.concatenate([base, f[..., None]], axis=-1)
    return base
