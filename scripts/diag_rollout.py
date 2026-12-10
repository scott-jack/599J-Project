"""Per-episode diagnostics for trained Cleanup runs (any condition), plus optional suffix ablations.

Run from the repo root on a GPU machine (CPU works, slowly):
  PYTHONPATH=. python scripts/diag_rollout.py <run_dir> [<run_dir> ...] [--ablations] [--episodes 128]

Each run's env settings (num_agents, obs_size, start pollution or its random range) and
CONDITION are read from <run_dir>/hydra/.hydra/config.yaml, so the rollouts match training.
The condition's extra obs planes (A3I / A3R / A3Rs) come from suffix.conditions.condition_env_kwargs.
--initial-dirt-fraction X overrides the start pollution (e.g. to test a policy off its training start).

Printed per run:
  - first step with pollution >= 0.4, and whether pollution ever goes back below 0.4 after that
  - share of episodes with pollution < 0.4 at some step after step 100 (criterion 2)
  - apples eaten, overall and after step 100 (criterion 3)
  - per phase (0-100, 100-300, 300-999): near-river share, clean-action rate (criterion 1),
    clean hits, zap rate, pollution
  - zap targeting: hits on below- vs above-median cleaning-EMA agents, and on river-zone agents
  - with a random start range: the clean-action rate (steps 0-100) by start-pollution bin
--ablations (suffix conditions only): reruns with one suffix input held fixed.
Recurrent runs (--env cleanup_rnn_suffix, LSTM agents) are detected from their config. For OLg / OLs the
orchestrator broadcasts (phase 2), the report adds what each message means (share of steps, mean
pollution and apple growth while it is sent), and --ablations holds the message fixed at each value.
"""
import argparse
import glob
import os

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

import socialjax
from algorithms.utils.io_utils import load_params
from algorithms.IPPO.ippo_cnn_cleanup_suffix import (bank_sample, build_networks, load_a2_bank, load_forecaster,
                                                     make_agent_obs)
from suffix.conditions import (condition_env_kwargs, has_env_kwargs, uses_forecast, uses_orchestrator,
                               uses_shuffle, uses_suffix)
from suffix.forecast import agent_suffix
from suffix.global_state import SUFFIX_NAMES, make_cleanup_global_state, river_zone_mask
from socialjax.environments.cleanup.clean_up import Actions, Items

T = 999
PHASES = [(0, 100), (100, 300), (300, T)]


def load_run(run_dir, dirt_override=None):
    """Returns (condition, env, params). Recurrent runs: env.rnn_config holds the run config and, for
    OLg / OLs, env.orch_params the orchestrator."""
    cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "hydra", ".hydra", "config.yaml")))
    cond = cfg.get("CONDITION", "A0")
    kw = dict(cfg["ENV_KWARGS"])
    kw.update(condition_env_kwargs(cond) if uses_suffix(cond) or has_env_kwargs(cond) else {})
    if dirt_override is not None:
        kw["initial_dirt_fraction"], kw["initial_dirt_fraction_range"] = dirt_override, None
    kw = {k: v for k, v in kw.items() if v is not None or k == "initial_dirt_fraction"}
    env = socialjax.make(cfg["ENV_NAME"], **kw)
    n = env.num_agents
    files = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "individual", "*_[0-9]*.pkl")),
                   key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
    assert len(files) == n, f"{run_dir}: expected {n} agent checkpoints, found {len(files)}"
    params = [load_params(f) for f in files]
    if uses_forecast(cond):  # A3oF: the orchestrator's forecaster rides along as an attribute
        env.forecaster_params = load_forecaster(os.path.join(run_dir, "checkpoints", "individual"))
    if uses_shuffle(cond):  # A2: global states from other (training) episodes
        env.a2_bank = jnp.asarray(load_a2_bank(os.path.join(run_dir, "checkpoints", "individual")))
    if "RNN_HIDDEN" in cfg:
        env.rnn_config = cfg
        if uses_orchestrator(cond):
            from algorithms.IPPO.ippo_cnn_cleanup_rnn_suffix import load_orchestrator
            env.orch_params = load_orchestrator(os.path.join(run_dir, "checkpoints", "individual"))
    return cond, env, params


def _recurrent_policy(cond, env, params, suffix_override):
    """(init(state) -> carry, act(carry, obs, state, gs, key) -> (carry, actions, msg_index)) for LSTM runs."""
    from algorithms.IPPO.ippo_cnn_cleanup_rnn_suffix import Spec
    from suffix import orchestrator as orch
    from suffix.network import RecurrentActorCritic, lstm_init_carry
    cfg = env.rnn_config
    spec = Spec(cond, env, cfg)
    hidden = int(cfg.get("RNN_HIDDEN", 128))
    nets = [RecurrentActorCritic(env.action_space().n, activation=cfg.get("ACTIVATION", "relu"), hidden=hidden)
            for _ in range(env.num_agents)]
    oparams = getattr(env, "orch_params", None)

    def init(state):
        return [lstm_init_carry(1, hidden) for _ in nets], orch.ema_init(spec.features(state)[None], spec.n_items)

    def act(carry, obs, state, gs, key):
        hs, ema = carry
        feat = spec.features(state)
        suf, msg = spec.suffix(gs[None], feat[None], ema, oparams, True)
        if suffix_override is not None:
            idx, val = suffix_override
            suf = suf.at[0, idx].set(val) if not spec.orch else jax.nn.one_hot(jnp.full((1,), idx), spec.n_codes)
        acts, new_hs = [], []
        for i in range(len(nets)):
            key, ka = jax.random.split(key)
            h, pi, _ = nets[i].apply(params[i], hs[i], obs[i][None, None], suf[None])
            acts.append(pi.sample(seed=ka)[0, 0])
            new_hs.append(h)
        msg_index = jnp.argmax(suf[0]) if spec.orch else jnp.int32(-1)
        return (new_hs, ema), acts, msg_index

    def after_step(carry, state):
        hs, ema = carry
        return hs, orch.ema_update(ema, spec.features(state)[None], spec.n_items)

    return init, act, after_step


def rollout(cond, env, params, n_envs, suffix_override=None, seed=0, obs_hook=None, suffix_hook=None,
            frames=False):
    """suffix_override: (index, value) for the suffix; for OLg / OLs (message, None): that message always.
    Feedforward runs only: obs_hook(i, obs_i) -> obs_i and suffix_hook(i, suffix) -> suffix edit what agent i
    sees (probes; i is a Python int). Output adds per-agent eaten_agent / clean_agent [n_envs, T, N].
    frames=True also returns the grid, agent locations and actions after every step (for figures)."""
    n = env.num_agents
    recurrent = hasattr(env, "rnn_config")
    if recurrent:
        r_init, r_act, r_after = _recurrent_policy(cond, env, params, suffix_override)
    else:
        nets = build_networks(cond, n, env.action_space().n, "relu")
    gs_fn = make_cleanup_global_state(env)
    apple_locs = jnp.asarray(env.POTENTIAL_APPLE)
    zone = jnp.asarray(river_zone_mask(env))

    def one_env(key):
        key, k0 = jax.random.split(key)
        obs, state = env.reset(k0)

        def step(carry, _):
            obs, state, key, pc = carry
            gs = gs_fn(state)
            msg = jnp.int32(-1)
            if recurrent:
                key, ka = jax.random.split(key)
                pc, acts, msg = r_act(pc, obs, state, gs, ka)
            else:
                gs_shown = gs
                if hasattr(env, "a2_bank"):
                    key, kb = jax.random.split(key)
                    gs_shown = bank_sample(gs, env.a2_bank, kb)
                suf = agent_suffix(cond, gs_shown, SUFFIX_NAMES, getattr(env, "forecaster_params", None)) if uses_suffix(cond) else None
                if suffix_override is not None:
                    idx, val = suffix_override
                    suf = suf.at[idx].set(val)
                acts = []
                for i in range(n):
                    key, ka = jax.random.split(key)
                    o_img = obs_hook(i, obs[i]) if obs_hook is not None else obs[i]
                    s_i = suffix_hook(i, suf) if (suffix_hook is not None and suf is not None) else suf
                    o = make_agent_obs(cond, o_img[None], s_i[None] if s_i is not None else None)
                    pi, _ = nets[i].apply(params[i], o)
                    acts.append(pi.sample(seed=ka).squeeze())
            key, ks = jax.random.split(key)
            obs2, state2, rew, done, info = env.step(ks, state, acts)
            if recurrent:
                pc = r_after(pc, state2)
            acts = jnp.stack(acts)
            zapped = info["zapped"]
            out = dict(
                pollution=gs[0], at_river=gs[2], apples_gs=gs[1],
                apples=jnp.sum(state.grid[apple_locs[:, 0], apple_locs[:, 1]] == Items.apple),
                clean=jnp.mean(acts == Actions.zap_clean),
                zap=jnp.mean(acts == Actions.zap_forward),
                clean_hits=jnp.sum(info["clean_hits"]),
                eaten=jnp.sum(info["apples_eaten"]),
                zapped=jnp.sum(zapped),
                zapped_low=jnp.sum(info["zapped_low_rep"]),
                zapped_high=jnp.sum(info["zapped_high_rep"]),
                zapped_river=jnp.sum(zapped * zone[state2.agent_locs[:, 0], state2.agent_locs[:, 1]]),
                growth=gs[SUFFIX_NAMES.index("growth")], msg=msg,
                eaten_agent=info["apples_eaten"], clean_agent=info["clean_hits"],
                # per agent: hit by a zap this step, fired a zap, true clean reputation before the step,
                # standing in the river zone
                zapped_agent=zapped, zap_agent=(acts == Actions.zap_forward).astype(jnp.int32),
                rep_agent=info["rep_clean"], river_agent=zone[state.agent_locs[:, 0], state.agent_locs[:, 1]],
            )
            if frames:
                out.update(grid=state2.grid, locs=state2.agent_locs, acts=acts)
            return (obs2, state2, key, pc), out

        pc0 = r_init(state) if recurrent else jnp.zeros(())
        _, out = jax.lax.scan(step, (obs, state, key, pc0), None, length=T)
        return out

    keys = jax.random.split(jax.random.PRNGKey(1000 + seed), n_envs)
    return jax.tree.map(np.asarray, jax.jit(jax.vmap(one_env))(keys))  # each [n_envs, T]


def report(name, o, n_agents, thr=0.4):
    p = o["pollution"]
    first_cross = np.argmax(p >= thr, axis=1)
    never = ~(p >= thr).any(axis=1)
    late = np.arange(T)[None, :] > (first_cross[:, None] + 20)
    eps_recover = np.mean(((p < thr) & late & ~never[:, None]).any(axis=1))
    after100 = np.arange(T)[None, :] > 100
    crit2 = np.mean(((p < thr) & after100).any(axis=1))
    print(f"\n== {name}")
    print(f"  start pollution: mean {p[:, 0].mean():.3f} (min {p[:, 0].min():.3f}, max {p[:, 0].max():.3f})")
    print(f"  first step pollution>={thr}: mean {first_cross[~never].mean() if (~never).any() else float('nan'):.0f}; "
          f"episodes never above: {never.mean()*100:.1f}%")
    print(f"  episodes that go back below {thr} after the first crossing (+20 steps): {eps_recover*100:.1f}%")
    print(f"  [crit 2] episodes with pollution < {thr} at some step after step 100: {crit2*100:.1f}%")
    print(f"  [crit 3] apples eaten per episode (all agents): {o['eaten'].sum(1).mean():.1f}; "
          f"after step 100: {o['eaten'][:, 101:].sum(1).mean():.1f}")
    for a, b in PHASES:
        s = slice(a, b)
        print(f"  steps {a:3d}-{b:3d}: at_river {o['at_river'][:, s].mean():.3f}  clean-action rate {o['clean'][:, s].mean():.3f}"
              f"  clean hits/agent {o['clean_hits'][:, s].sum(1).mean() / n_agents:.1f}  zap rate {o['zap'][:, s].mean():.3f}"
              f"  pollution {p[:, s].mean():.3f}")
    hits, low, high = o["zapped"].sum(), o["zapped_low"].sum(), o["zapped_high"].sum()
    print(f"  zap hits per episode: {o['zapped'].sum(1).mean():.1f}; low-rep share {low / max(low + high, 1):.3f} "
          f"(compare with the control runs, not 0.5); river-zone share {o['zapped_river'].sum() / max(hits, 1):.3f}")
    if p[:, 0].max() - p[:, 0].min() > 0.05:
        bins = np.linspace(p[:, 0].min(), p[:, 0].max() + 1e-6, 5)
        idx = np.digitize(p[:, 0], bins) - 1
        rows = [f"[{bins[k]:.2f},{bins[k+1]:.2f}): {o['clean'][idx == k, :100].mean():.3f} (n={np.sum(idx == k)})"
                for k in range(4) if np.any(idx == k)]
        print("  clean-action rate, steps 0-100, by start pollution: " + "; ".join(rows))
    m = o["msg"]
    if (m >= 0).any():  # learned orchestrator: what each message has come to mean
        rows = [f"msg {k}: {np.mean(m == k)*100:.1f}% of steps, pollution {p[m == k].mean():.3f}, "
                f"growth {o['growth'][m == k].mean():.3f}" for k in range(int(m.max()) + 1) if np.any(m == k)]
        print("  messages: " + "; ".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--episodes", type=int, default=128)
    ap.add_argument("--initial-dirt-fraction", type=float, default=None,
                    help="override the training start pollution (fixed value)")
    ap.add_argument("--ablations", action="store_true", help="suffix-input ablations for suffix conditions")
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        cond, env, params = load_run(run_dir, args.initial_dirt_fraction)
        name = f"{os.path.basename(os.path.normpath(run_dir))} [{cond}]"
        report(name, rollout(cond, env, params, args.episodes), env.num_agents, env.thresholdDepletion)
        if args.ablations and uses_orchestrator(cond):
            n_codes = int(env.rnn_config.get("ORCH_CODES", 4))
            for k in range(n_codes):
                report(f"{name}, message fixed at {k}", rollout(cond, env, params, args.episodes, (k, None)),
                       env.num_agents, env.thresholdDepletion)
        elif args.ablations and uses_suffix(cond) and not hasattr(env, "rnn_config"):
            for label, ov in [("pollution input fixed at 0.20 (fake clean river)", (0, 0.20)),
                              ("pollution input fixed at 0.88 (fake max dirt)", (0, 0.88)),
                              ("time input fixed at 0.05 (fake early episode)", (3, 0.05)),
                              ("apples input fixed at 0.30 (fake many apples)", (1, 0.30))]:
                report(f"{name}, {label}", rollout(cond, env, params, args.episodes, ov), env.num_agents,
                       env.thresholdDepletion)


if __name__ == "__main__":
    main()
