"""Per-episode diagnostics for the pilot checkpoints (A0, A3), plus suffix ablations for A3.

Run from the repo root on a GPU machine:
  PYTHONPATH=. python scripts/diag_rollout.py --a0 <A0_run_dir> --a3 <A3_run_dir> --dirt 0.3
Either run dir may be omitted. --dirt must match the run's initial_dirt_fraction (7 agents, 7x7 view fixed).
"""
import argparse
import jax, jax.numpy as jnp, numpy as np
import socialjax
from algorithms.utils.io_utils import load_params
from algorithms.IPPO.ippo_cnn_cleanup_suffix import build_networks, make_agent_obs
from suffix.global_state import make_cleanup_global_state, river_zone_mask
from suffix.conditions import apply_condition, uses_suffix
from socialjax.environments.cleanup.clean_up import Items, Actions

ap = argparse.ArgumentParser()
ap.add_argument("--a0"); ap.add_argument("--a3"); ap.add_argument("--a3t", help="A3-t run dir (A3 with the time input zeroed)")
ap.add_argument("--dirt", type=float, required=True, help="initial_dirt_fraction used in training")
ap.add_argument("--spawn", type=float, required=True, help="dirtSpawnProbability used in training (0.5 before 2026-12-04, then 0.7)")
ap.add_argument("--no-ablations", action="store_true")
ARGS = ap.parse_args()

N_ENVS, T = 128, 999
env = socialjax.make("clean_up", num_agents=7, num_inner_steps=1000, obs_size=7, initial_dirt_fraction=ARGS.dirt,
                     dirtSpawnProbability=ARGS.spawn, cnn=True, jit=True, shared_rewards=False)
gs_fn = make_cleanup_global_state(env)
apple_locs = jnp.asarray(env.POTENTIAL_APPLE)


def load(run_dir):
    import glob
    out = []
    for i in range(7):
        f = glob.glob(f"{run_dir}/checkpoints/individual/clean_up_seed*_reward_individual_{i}.pkl")
        assert len(f) == 1, f"expected one checkpoint for agent {i} in {run_dir}, found {f}"
        out.append(load_params(f[0]))
    return out


def rollout(cond, params, suffix_override=None, seed=0):
    nets = build_networks(cond, 7, env.action_space().n, "relu")

    def one_env(key):
        key, k0 = jax.random.split(key)
        obs, state = env.reset(k0)

        def step(carry, _):
            obs, state, key = carry
            gs = gs_fn(state)
            suf = apply_condition(cond, gs) if uses_suffix(cond) else gs
            if suffix_override is not None:
                idx, val = suffix_override
                suf = suf.at[idx].set(val)
            acts = []
            for i in range(7):
                key, ka = jax.random.split(key)
                o = make_agent_obs(cond, obs[i][None], suf[None] if uses_suffix(cond) else None)
                pi, _ = nets[i].apply(params[i], o)
                acts.append(pi.sample(seed=ka).squeeze())
            key, ks = jax.random.split(key)
            obs2, state2, rew, done, info = env.step(ks, state, acts)
            n_apples_before = jnp.sum(state.grid[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple)
            out = dict(pollution=gs[0], at_river=gs[2], apples=n_apples_before,
                       clean=jnp.mean(jnp.stack(acts) == Actions.zap_clean),
                       reward=jnp.sum(jnp.stack([rew[i] for i in range(7)])))
            return (obs2, state2, key), out

        _, out = jax.lax.scan(step, (obs, state, key), None, length=T)
        return out

    keys = jax.random.split(jax.random.PRNGKey(1000 + seed), N_ENVS)
    return jax.tree.map(np.asarray, jax.jit(jax.vmap(one_env))(keys))  # each [N_ENVS, T]


def report(name, o):
    p = o["pollution"]
    first_cross = np.argmax(p >= 0.4, axis=1)  # first step at/above threshold
    late = np.arange(T)[None, :] > (first_cross[:, None] + 20)
    below_late = (p < 0.4) & late
    eps_recover = np.mean(below_late.any(axis=1))
    rew_late = np.where(late, o["reward"], 0).sum(1)
    rew_all = o["reward"].sum(1)
    L = np.arange(T) >= 300
    print(f"\n== {name}")
    print(f"  first step pollution>=0.4: mean {first_cross.mean():.0f} (min {first_cross.min()}, max {first_cross.max()})")
    print(f"  episodes that EVER go back below 0.4 after that: {eps_recover*100:.1f}%  ({below_late.sum()} env-steps total)")
    print(f"  min pollution after step 300, over all episodes: {p[:, L].min():.3f}; mean {p[:, L].mean():.3f}")
    grew = np.diff(o["apples"], axis=1) > 0  # apple count went up (regrowth beats eating)
    print(f"  pollution < 0.4 at any step after step 100: {(p[:, 100:] < 0.4).any(1).mean()*100:.1f}% of episodes")
    print(f"  episodes with apple regrowth after step 100: {grew[:, 100:].any(1).mean()*100:.1f}%")
    print(f"  apples eaten per episode (all agents): {rew_all.mean():.0f}; steps 0-100: {o['reward'][:, :100].sum(1).mean():.1f}; "
          f"after step 100: {o['reward'][:, 100:].sum(1).mean():.1f}; after first crossing+20: {rew_late.mean():.2f}")
    print(f"  apples on map after step 300: max {o['apples'][:, L].max()}  mean {o['apples'][:, L].mean():.3f}")
    for a, b in [(0, 100), (100, 300), (300, 999)]:
        print(f"  steps {a:3d}-{b:3d}: at_river {o['at_river'][:, a:b].mean():.3f}  clean-action rate {o['clean'][:, a:b].mean():.3f}  pollution {p[:, a:b].mean():.3f}")


if ARGS.a0:
    report("A0", rollout("A0", load(ARGS.a0)))
if ARGS.a3:
    A3 = load(ARGS.a3)
    report("A3 (true suffix)", rollout("A3", A3))
    if not ARGS.no_ablations:
        report("A3, pollution input fixed at 0.20 (fake clean river)", rollout("A3", A3, (0, 0.20)))
        report("A3, pollution input fixed at 0.88 (fake max dirt)", rollout("A3", A3, (0, 0.88)))
        report("A3, time input fixed at 0.05 (fake early episode)", rollout("A3", A3, (3, 0.05)))
        report("A3, apples input fixed at 0.30 (fake many apples)", rollout("A3", A3, (1, 0.30)))
if ARGS.a3t:
    report("A3-t (time input 0)", rollout("A3-t", load(ARGS.a3t)))
