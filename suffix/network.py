"""Actor-critic with a global-state suffix.

Same layers as algorithms/utils/networks.py ActorCritic. The only change: the
suffix vector is concatenated to the CNN features before the actor and critic
heads. A1 and A3 (and later A2, C) use this network, so they have the same size.
A0 uses the stock ActorCritic.

Input: obs = (image, suffix), image float[B, H, W, C], suffix float[B, SUFFIX_DIM].
"""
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
