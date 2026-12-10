"""Random-agent test (plan 2026-12-03, step 1): with uniformly random actions, how often does
pollution go below the apple threshold, and how many apples get eaten, for each start pollution?

Run from the repo root:
  PYTHONPATH=. python notes/branches/andrew-noinv-results/scripts/random_agent_test.py [--starts 0.35 0.39 ...] [--envs 256]
Env config matches ippo_cnn_cleanup_suffix.yaml (7 agents, 1000-step episodes, 7x7 view).
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import socialjax
from suffix.global_state import make_cleanup_global_state

ap = argparse.ArgumentParser()
ap.add_argument("--starts", type=float, nargs="+", default=[0.35, 0.39, 0.40, 0.42, 0.45, 0.50])
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

T = 999  # one step short of the episode end, so the env does not auto-reset inside the scan
THRESH = 0.4

print(f"{'start':>6} {'dirt0':>5} | {'below0.4 any':>12} {'below0.4 >s100':>14} {'below0.4 >s300':>14} | "
      f"{'apples/ep':>9} {'s0-50':>6} {'s50-100':>7} {'s100+':>6} | {'min poll':>8} {'mean poll s300+':>15}")
for start in args.starts:
    env = socialjax.make("clean_up", num_agents=7, num_inner_steps=1000, obs_size=7,
                         initial_dirt_fraction=start, cnn=True, jit=True, shared_rewards=False)
    gs_fn = make_cleanup_global_state(env)
    n_act = env.action_space().n

    def one_env(key):
        key, k0 = jax.random.split(key)
        _, state = env.reset(k0)

        def step(carry, _):
            state, key = carry
            key, ka, ks = jax.random.split(key, 3)
            acts = list(jax.random.randint(ka, (env.num_agents,), 0, n_act))
            pollution = gs_fn(state)[0]
            _, state, rew, _, _ = env.step(ks, state, acts)
            return (state, key), (pollution, jnp.sum(jnp.stack([rew[i] for i in range(env.num_agents)])))

        _, (p, r) = jax.lax.scan(step, (state, key), None, length=T)
        return p, r

    t0 = time.time()
    keys = jax.random.split(jax.random.PRNGKey(args.seed), args.envs)
    p, r = jax.jit(jax.vmap(one_env))(keys)
    p, r = np.asarray(p), np.asarray(r)
    below = p < THRESH
    dirt0 = int(round(start * 167))
    print(f"{start:6.2f} {dirt0:5d} | {below.any(1).mean():12.1%} {below[:, 100:].any(1).mean():14.1%} "
          f"{below[:, 300:].any(1).mean():14.1%} | {r.sum(1).mean():9.2f} {r[:, :50].sum(1).mean():6.2f} "
          f"{r[:, 50:100].sum(1).mean():7.2f} {r[:, 100:].sum(1).mean():6.2f} | {p.min():8.3f} {p[:, 300:].mean():15.3f}"
          f"   ({time.time() - t0:.0f}s)", flush=True)
