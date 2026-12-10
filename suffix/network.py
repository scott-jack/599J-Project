"""Actor-critic with a global-state suffix.

Same layers as algorithms/utils/networks.py ActorCritic. The only change: the
suffix vector is concatenated to the CNN features before the actor and critic
heads. A1 and A3 (and later A2, C) use this network, so they have the same size.
A0 uses the stock ActorCritic.

Input: obs = (image, suffix), image float[B, H, W, C], suffix float[B, SUFFIX_DIM].
"""
import functools
from typing import Sequence

import distrax
import flax.linen as nn
import jax.numpy as jnp
import numpy as np
from flax.linen.initializers import constant, orthogonal

from algorithms.utils.networks import CNN


class SuffixActorCritic(nn.Module):
    action_dim: Sequence[int]
    activation: str = "relu"

    @nn.compact
    def __call__(self, obs):
        image, suffix = obs
        activation = nn.relu if self.activation == "relu" else nn.tanh

        embedding = CNN(self.activation)(image)
        embedding = jnp.concatenate([embedding, suffix.astype(embedding.dtype)], axis=-1)

        actor = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(embedding)
        actor = activation(actor)
        actor = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor)
        pi = distrax.Categorical(logits=actor)

        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(embedding)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)


# ---------- 599J: recurrent agents (algorithms/IPPO/ippo_cnn_cleanup_rnn_suffix.py) ----------
class _ScannedLSTM(nn.Module):
    """LSTM cell scanned over the leading (time) axis. carry: (c, h), each [B, hidden]."""
    hidden: int

    @functools.partial(nn.scan, variable_broadcast="params", in_axes=0, out_axes=0, split_rngs={"params": False})
    @nn.compact
    def __call__(self, carry, x):
        return nn.OptimizedLSTMCell(features=self.hidden)(carry, x)


def lstm_init_carry(batch, hidden):
    z = jnp.zeros((batch, hidden), jnp.float32)
    return (z, z)


class RecurrentActorCritic(nn.Module):
    """CNN -> (+ suffix through a zero-initialised projection) -> LSTM -> actor / critic heads.

    Sequence input: image [T, B, H, W, C], suffix [T, B, S] (S may be 0: no information).
    The suffix projection starts at zero, so a suffix that is 0 for a while (the OL watch phase)
    has no effect until it carries information. Returns (carry, pi, value [T, B]).
    """
    action_dim: Sequence[int]
    activation: str = "relu"
    hidden: int = 128

    @nn.compact
    def __call__(self, carry, image, suffix):
        activation = nn.relu if self.activation == "relu" else nn.tanh
        T, B = image.shape[:2]
        emb = CNN(self.activation)(image.reshape((T * B,) + image.shape[2:])).reshape((T, B, -1))
        if suffix.shape[-1] > 0:
            emb = emb + nn.Dense(emb.shape[-1], kernel_init=constant(0.0), bias_init=constant(0.0))(
                suffix.astype(emb.dtype))
        carry, h = _ScannedLSTM(self.hidden)(carry, emb)

        actor = activation(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h))
        actor = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor)
        critic = activation(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h))
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return carry, distrax.Categorical(logits=actor), jnp.squeeze(critic, axis=-1)
