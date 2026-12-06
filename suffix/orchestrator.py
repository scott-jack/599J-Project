"""599J: the learned two-phase orchestrator (conditions OLg, OLs; any grid env with orchestrator memory).

Nothing about the task is built in. The orchestrator sees only generic summaries of what the agents
saw (env orchestrator memory: union of the agents' views with a last-seen time per cell), the agents'
self-reported positions and the clock. It does not know which item matters or any threshold.

Inputs (generic_features + trend from two moving averages, all in [0, 1] or [-1, 1]):
  share_k      for each item type k (env Items enum): share of recently seen cells holding k
  coverage     share of the map seen in the last K steps (env.orchestrator_recent_steps)
  pos          mean and spread of the agents' reported rows and columns, / grid size
  time         inner_t / episode length
  trend_k      fast moving average of share_k minus slow moving average (is k becoming more common?)

Phase 1 (watch, the first ORCH_WATCH_STEPS env steps): agents get no information (the code input is 0).
The orchestrator fits, after every rollout, a discrete bottleneck: inputs -> one of ORCH_CODES messages
-> a prediction of a target. Phase 2: the orchestrator is frozen and broadcasts its message
(a one-hot vector) to every agent at every step.

Targets (the only difference between the two conditions):
  OLg  group forecast: mean reward per agent-step over the next ORCH_HORIZON steps (1 value).
  OLs  each agent's surprise: its own discounted return minus its own value estimate, G_i - V_i(o_i)
       (lambda = 1 advantage; N values). The information a selfish agent cannot get from its own view
       and that matters for its own payoff.
Targets are divided by their batch standard deviation, so the loss has the same scale in any env.

The code is trained with a straight-through estimator: forward = one-hot argmax, gradient = softmax,
plus a small bonus (ORCH_USAGE_COEF) for using all messages across the batch (entropy of the mean
softmax), which keeps the code from collapsing onto one message. It does not reward any message content.
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

EMA_FAST = 0.1   # ~10-step average
EMA_SLOW = 0.01  # ~100-step average


def n_item_types(env):
    """Number of item types in the env's Items enum (cells with an agent are never in the memory)."""
    import importlib
    return len(importlib.import_module(type(env).__module__).Items)


def generic_features(env, state, n_items, episode_len):
    """One env state -> float32[n_items + 6]: item shares, coverage, positions (4), time."""
    recent = state.seen_t >= state.inner_t - env.orchestrator_recent_steps  # [R, C]
    n_recent = recent.sum()
    onehot = jax.nn.one_hot(state.seen_item.astype(jnp.int32), n_items)  # [R, C, n_items]
    shares = (onehot * recent[..., None]).sum((0, 1)) / jnp.maximum(n_recent, 1)
    R, C = env.GRID_SIZE_ROW, env.GRID_SIZE_COL
    coverage = n_recent / (R * C)
    locs = state.agent_locs.astype(jnp.float32)
    pos = jnp.stack([locs[:, 0].mean() / R, locs[:, 1].mean() / C, locs[:, 0].std() / R, locs[:, 1].std() / C])
    time = state.inner_t / episode_len
    return jnp.concatenate([shares, coverage[None], pos, jnp.asarray(time, jnp.float32)[None]]).astype(jnp.float32)


def ema_init(feat, n_items):
    """Moving averages of the item shares at the start of an episode: [..., 2, n_items]."""
    s = feat[..., :n_items]
    return jnp.stack([s, s], axis=-2)


def ema_update(ema, feat, n_items):
    s = feat[..., :n_items]
    fast = ema[..., 0, :] + EMA_FAST * (s - ema[..., 0, :])
    slow = ema[..., 1, :] + EMA_SLOW * (s - ema[..., 1, :])
    return jnp.stack([fast, slow], axis=-2)


def orch_input(feat, ema):
    """Orchestrator input: features plus trend (fast - slow average of each item share)."""
    return jnp.concatenate([feat, ema[..., 0, :] - ema[..., 1, :]], axis=-1)


class Orchestrator(nn.Module):
    n_codes: int
    out_dim: int
    hidden: int = 64

    def setup(self):
        self.enc1 = nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.enc2 = nn.Dense(self.hidden, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))
        self.logits = nn.Dense(self.n_codes, kernel_init=orthogonal(0.1), bias_init=constant(0.0))
        self.dec = nn.Dense(self.out_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))

    def encode(self, x):
        h = nn.relu(self.enc2(nn.relu(self.enc1(x))))
        return self.logits(h)

    def __call__(self, x):
        """Training path: returns (prediction, soft code)."""
        logits = self.encode(x)
        soft = jax.nn.softmax(logits)
        hard = jax.nn.one_hot(jnp.argmax(logits, -1), self.n_codes)
        code = hard + soft - jax.lax.stop_gradient(soft)  # straight-through
        return self.dec(code), soft

    def message(self, x):
        """Broadcast path: one-hot message [..., n_codes]."""
        return jax.nn.one_hot(jnp.argmax(self.encode(x), -1), self.n_codes)


def init_orchestrator(rng, in_dim, n_codes, out_dim, lr=1e-3):
    net = Orchestrator(n_codes, out_dim)
    params = net.init(rng, jnp.zeros((1, in_dim)))
    return TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(lr))


def message(state_or_params, x, n_codes, out_dim):
    params = state_or_params.params if hasattr(state_or_params, "params") else state_or_params
    return Orchestrator(n_codes, out_dim).apply(params, x, method=Orchestrator.message)


def fit_orchestrator(state, x, y, steps, usage_coef=0.1):
    """x: [B, D], y: [B, out_dim] (already scaled). Full-batch Adam steps. Returns (state, metrics)."""
    def loss_fn(p):
        pred, soft = state.apply_fn(p, x)
        usage = soft.mean(0)
        usage_entropy = -jnp.sum(usage * jnp.log(usage + 1e-8))
        return jnp.mean(jnp.square(pred - y)) - usage_coef * usage_entropy

    def body(s, _):
        loss, g = jax.value_and_grad(loss_fn)(s.params)
        return s.apply_gradients(grads=g), loss

    state, _ = jax.lax.scan(body, state, None, length=steps)
    pred, soft = state.apply_fn(state.params, x)
    mse = jnp.mean(jnp.square(pred - y))
    r2 = 1.0 - mse / (jnp.mean(jnp.var(y, axis=0)) + 1e-12)
    freq = jax.nn.one_hot(jnp.argmax(soft, -1), soft.shape[-1]).mean(0)
    m = {"orch_mse": mse, "orch_r2": r2}
    for k in range(soft.shape[-1]):
        m[f"orch_code_{k}_freq"] = freq[k]
    return state, m


def scale_targets(y):
    """Centre and divide by the batch standard deviation (per output): the same loss scale in any env."""
    return (y - y.mean(0, keepdims=True)) / (jnp.std(y, axis=0, keepdims=True) + 1e-8)
