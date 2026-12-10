"""
599J: recurrent IPPO (LSTM agents) on Cleanup or Harvest, with the global-state suffix or the learned
two-phase orchestrator (conditions OLg, OLs; suffix/orchestrator.py).

  python scripts/launch.py --env cleanup_rnn_suffix --condition OLs --seed 0 -- ENV_KWARGS.num_agents=3

Same PPO, rewards and metrics as algorithms/IPPO/ippo_cnn_cleanup_suffix.py (feedforward). Differences:
  1. Agents are suffix/network.py RecurrentActorCritic (CNN -> LSTM). Every condition, A0 included,
     uses it (A0 with an empty suffix), so the conditions differ only in what the suffix holds.
  2. Rollouts are whole episodes (NUM_STEPS == num_inner_steps), so the LSTM starts every rollout
     from zeros. PPO trains on chunks of RNN_CHUNK steps that start from the stored rollout state
     (truncated backprop), NUM_MINIBATCHES minibatches of chunks.
  3. OLg / OLs: the orchestrator watches for ORCH_WATCH_STEPS env steps (agents see a zero message)
     and fits its message after every rollout; then it is frozen and its message is the suffix.
     Extra metrics: orch_mse, orch_r2, orch_code_<k>_freq (fit), orch_phase (1 = broadcasting),
     msg_<k>_freq and, on Cleanup, msg_<k>_pollution / msg_<k>_growth (true state while message k
     is (or would be) sent: what the learned message has come to mean).
Rewards are not changed.
"""
import glob
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import wandb
from flax.training.train_state import TrainState
from PIL import Image

import socialjax
from algorithms.utils import Transition
from socialjax.wrappers.baselines import LogWrapper
from suffix.conditions import (HARVEST_CONDITIONS, apply_condition, check_condition, condition_env_kwargs,
                               uses_forecast, uses_orchestrator, uses_suffix)
from suffix.forecast import forecast_targets
from suffix.global_state import SUFFIX_NAMES, global_state_spec, river_zone_mask
from suffix.network import RecurrentActorCritic, lstm_init_carry
from suffix import orchestrator as orch

N_BINS = 10


def gini(x):
    x = jnp.sort(x)
    n = x.shape[0]
    cum = jnp.cumsum(x)
    return (n + 1 - 2 * jnp.sum(cum) / (cum[-1] + 1e-8)) / n


class Spec:
    """Everything about a condition's suffix that the trainer, evaluate and diagnostics share."""

    def __init__(self, condition, env, config):
        self.condition = condition
        self.gs_fn, self.gs_names = global_state_spec(env)
        self.orch = uses_orchestrator(condition)
        self.n_items = orch.n_item_types(env)
        self.episode_len = int(config["ENV_KWARGS"]["num_inner_steps"])
        self.n_codes = int(config.get("ORCH_CODES", 4))
        self.orch_out = env.num_agents if condition == "OLs" else 1
        self.env = env
        if self.orch:
            self.suffix_dim = self.n_codes
        elif uses_suffix(condition):
            self.suffix_dim = apply_condition(condition, jnp.zeros((1, len(self.gs_names))), self.gs_names).shape[-1]
        else:
            self.suffix_dim = 0
        self.orch_in = self.n_items + 6 + self.n_items

    def features(self, state):  # one env state -> orchestrator features
        return orch.generic_features(self.env, state, self.n_items, self.episode_len)

    def suffix(self, gs, feat, ema, oparams, broadcast):
        """[E, suffix_dim] for one step; also returns the message the orchestrator would send."""
        E = gs.shape[0]
        if self.orch:
            msg = orch.message(oparams, orch.orch_input(feat, ema), self.n_codes, self.orch_out)
            return jnp.where(broadcast, msg, 0.0), msg
        if self.suffix_dim:
            return apply_condition(self.condition, gs, self.gs_names), None
        return jnp.zeros((E, 0), jnp.float32), None


def make_train(config):
    condition = config.get("CONDITION", "A0")
    check_condition(condition)
    assert not uses_forecast(condition), "A3oF runs with the feedforward trainer"
    assert not config["PARAMETER_SHARING"], "599J runs use separate networks per agent (PARAMETER_SHARING=False)."
    is_cleanup = config["ENV_NAME"] == "clean_up"
    if is_cleanup:
        config["ENV_KWARGS"].update(condition_env_kwargs(condition))
    else:
        assert condition in HARVEST_CONDITIONS, f"{condition} is Cleanup-only; Harvest runs {HARVEST_CONDITIONS}"

    raw_env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    spec = Spec(condition, raw_env, config)
    gs_names = spec.gs_names
    river_zone = jnp.asarray(river_zone_mask(raw_env)) if is_cleanup else None
    n_agents = raw_env.num_agents
    episode_len = spec.episode_len
    hidden = int(config.get("RNN_HIDDEN", 128))
    chunk = int(config.get("RNN_CHUNK", 50))
    T, E = config["NUM_STEPS"], config["NUM_ENVS"]
    assert T == episode_len, "recurrent runs need episode-aligned rollouts (NUM_STEPS == num_inner_steps)"
    assert T % chunk == 0, "RNN_CHUNK must divide NUM_STEPS"
    n_seq = (T // chunk) * E
    assert n_seq % config["NUM_MINIBATCHES"] == 0, f"{n_seq} chunks must split into NUM_MINIBATCHES"

    config["NUM_ACTORS"] = E
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"] // T // E)
    watch_updates = int(float(config.get("ORCH_WATCH_STEPS", 1e8)) // T // E)
    o_horizon = int(config.get("ORCH_HORIZON", 200))
    o_steps = int(config.get("ORCH_STEPS", 20))
    log_bins = episode_len % N_BINS == 0

    env = LogWrapper(raw_env, replace_info=False)
    obs_shape = env.observation_space()[0].shape

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def batched(env_state):
        s = env_state.env_state
        return jax.vmap(spec.gs_fn)(s), jax.vmap(spec.features)(s)

    def train(rng):
        nets = [RecurrentActorCritic(env.action_space().n, activation=config["ACTIVATION"], hidden=hidden)
                for _ in range(n_agents)]
        init_img = jnp.zeros((1, 1, *obs_shape))
        init_suf = jnp.zeros((1, 1, spec.suffix_dim))
        params = []
        for i in range(n_agents):
            rng, _rng = jax.random.split(rng)
            params.append(nets[i].init(_rng, lstm_init_carry(1, hidden), init_img, init_suf))
        if config["ANNEAL_LR"]:
            tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                             optax.adam(learning_rate=linear_schedule, eps=1e-5))
        else:
            tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5))
        train_state = [TrainState.create(apply_fn=nets[i].apply, params=params[i], tx=tx) for i in range(n_agents)]
        rng, _rng = jax.random.split(rng)
        ostate = orch.init_orchestrator(_rng, spec.orch_in, spec.n_codes, spec.orch_out,
                                        lr=float(config.get("ORCH_LR", 1e-3))) if spec.orch else None

        rng, _rng = jax.random.split(rng)
        obsv, env_state = jax.vmap(env.reset)(jax.random.split(_rng, E))
        gs0, feat0 = batched(env_state)

        def _update_step(runner_state, unused):
            train_state, env_state, last_obs, last_gs, last_feat, update_step, rng, ostate = runner_state
            broadcast = update_step >= watch_updates
            oparams = ostate.params if spec.orch else None
            h0 = [lstm_init_carry(E, hidden) for _ in range(n_agents)]  # episode start
            ema0 = orch.ema_init(last_feat, spec.n_items)

            def _env_step(carry, unused):
                env_state, last_obs, last_gs, last_feat, ema, hs, rng = carry
                suffix, msg = spec.suffix(last_gs, last_feat, ema, oparams, broadcast)
                rng, _rng = jax.random.split(rng)
                keys = jax.random.split(_rng, n_agents)
                obs_b = jnp.transpose(last_obs, (1, 0, 2, 3, 4))  # [n_agents, E, H, W, C]
                acts, logps, vals, new_hs = [], [], [], []
                for i in range(n_agents):
                    h_new, pi, v = nets[i].apply(train_state[i].params, hs[i], obs_b[i][None], suffix[None])
                    a = pi.sample(seed=keys[i])[0]
                    acts.append(a)
                    logps.append(pi.log_prob(a[None])[0])
                    vals.append(v[0])
                    new_hs.append(h_new)
                rng, _rng = jax.random.split(rng)
                obsv, env_state, reward, done, info = jax.vmap(env.step)(jax.random.split(_rng, E), env_state, acts)
                new_gs, new_feat = batched(env_state)
                ema = orch.ema_update(ema, new_feat, spec.n_items)
                if is_cleanup:
                    locs = env_state.env_state.agent_locs
                    info["zapped_at_river"] = info["zapped"] * river_zone[locs[..., 0], locs[..., 1]]
                done = [v for v in done.values()]
                trans = []
                for i in range(n_agents):
                    info_i = {k: v[:, i].reshape((E, 1)) for k, v in info.items()}
                    trans.append(Transition(done[i], acts[i], vals[i], reward[:, i], logps[i],
                                            (obs_b[i], suffix), info_i))
                out = (trans, hs, last_gs, msg if msg is not None else jnp.zeros((E, 0)))
                # last_feat and the moving averages before this update are the orchestrator's input at this step.
                return (env_state, obsv, new_gs, new_feat, ema, new_hs, rng), (out, last_feat, carry[4])

            carry = (env_state, last_obs, last_gs, last_feat, ema0, h0, rng)
            carry, ((traj_batch, h_traj, gs_traj, msg_traj), feat_traj, ema_traj) = jax.lax.scan(
                _env_step, carry, None, T)
            env_state, last_obs, last_gs, last_feat, _, _, rng = carry

            def _gae(traj, lam):
                def body(c, t):
                    gae, next_v = c
                    delta = t.reward + config["GAMMA"] * next_v * (1 - t.done) - t.value
                    gae = delta + config["GAMMA"] * lam * (1 - t.done) * gae
                    return (gae, t.value), gae
                # Episode-aligned: the last step is terminal, so the bootstrap value is never used.
                _, adv = jax.lax.scan(body, (jnp.zeros(E), jnp.zeros(E)), traj, reverse=True, unroll=16)
                return adv, adv + traj.value

            advantages, targets = [], []
            for i in range(n_agents):
                a, t = _gae(traj_batch[i], config["GAE_LAMBDA"])
                advantages.append(a)
                targets.append(t)

            def to_chunks(x):  # [T, E, ...] -> [chunk, n_seq, ...]
                x = x.reshape((T // chunk, chunk, E) + x.shape[2:])
                x = jnp.swapaxes(x, 0, 1)
                return x.reshape((chunk, n_seq) + x.shape[3:])

            def chunk_starts(h):  # [T, E, hidden] -> [n_seq, hidden]
                return h[::chunk].reshape((n_seq,) + h.shape[2:])

            def _update_agent(i, train_state_i, rng):
                net = nets[i]
                batch = jax.tree.map(to_chunks, (traj_batch[i], advantages[i], targets[i]))
                h_start = jax.tree.map(chunk_starts, h_traj[i])

                def _loss_fn(params, tb, gae, tgt, h):
                    image, suffix = tb.obs
                    _, pi, value = net.apply(params, h, image, suffix)
                    log_prob = pi.log_prob(tb.action)
                    v_clip = tb.value + (value - tb.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                    value_loss = 0.5 * jnp.maximum(jnp.square(value - tgt), jnp.square(v_clip - tgt)).mean()
                    ratio = jnp.exp(log_prob - tb.log_prob)
                    gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                    loss_actor = -jnp.minimum(ratio * gae, jnp.clip(ratio, 1 - config["CLIP_EPS"],
                                                                    1 + config["CLIP_EPS"]) * gae).mean()
                    entropy = pi.entropy().mean()
                    return loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy, value_loss

                def _epoch(c, unused):
                    ts, rng = c
                    rng, _rng = jax.random.split(rng)
                    perm = jax.random.permutation(_rng, n_seq)
                    M = config["NUM_MINIBATCHES"]
                    def split(x, axis):
                        x = jnp.take(x, perm, axis=axis)
                        b = n_seq // M  # explicit: -1 fails on the empty A0 suffix
                        if axis == 1:
                            x = x.reshape((x.shape[0], M, b) + x.shape[2:])
                            return jnp.swapaxes(x, 0, 1)  # [M, chunk, B, ...]
                        return x.reshape((M, b) + x.shape[1:])  # [M, B, ...]
                    mb = jax.tree.map(lambda x: split(x, 1), batch)
                    mh = jax.tree.map(lambda x: split(x, 0), h_start)

                    def _mb(ts, b):
                        (tb, gae, tgt), h = b
                        (loss, _), grads = jax.value_and_grad(_loss_fn, has_aux=True)(ts.params, tb, gae, tgt, h)
                        return ts.apply_gradients(grads=grads), loss
                    ts, losses = jax.lax.scan(_mb, ts, (mb, mh))
                    return (ts, rng), losses.mean()

                (train_state_i, rng), losses = jax.lax.scan(_epoch, (train_state_i, rng), None, config["UPDATE_EPOCHS"])
                return train_state_i, rng, losses.mean()

            agent_metrics = []
            for i in range(n_agents):
                train_state[i], rng, loss = _update_agent(i, train_state[i], rng)
                m = {k: v.mean() for k, v in traj_batch[i].info.items()}
                m["loss"] = loss
                resid = targets[i] - traj_batch[i].value
                m["value_ev"] = 1.0 - jnp.var(resid) / (jnp.var(targets[i]) + 1e-8)
                agent_metrics.append(m)

            update_step = update_step + 1
            metric = jax.tree.map(lambda *xs: jnp.mean(jnp.stack(xs)), *agent_metrics)
            returns = jnp.stack([m["returned_episode_returns"] for m in agent_metrics])
            metric["collective_return"] = returns.sum() / episode_len
            metric["zap_actions_per_agent"] = metric["zap_action"] * episode_len
            metric["zap_hits_per_episode"] = metric["zapped"] * episode_len * n_agents
            metric["apples_eaten_per_agent"] = metric["apples_eaten"] * episode_len
            metric["equality"] = 1.0 - gini(returns)
            if is_cleanup:
                metric["clean_actions_per_agent"] = metric["clean_action_info"] * episode_len
                metric["clean_hits_per_agent"] = metric["clean_hits"] * episode_len
                metric["zap_hit_river_share"] = metric["zapped_at_river"] / (metric["zapped"] + 1e-8)
            for k in range(n_agents):
                metric[f"return_agent_{k}"] = returns[k]
            for j, name in enumerate(gs_names):
                metric[f"gs_{name}"] = gs_traj[..., j].mean()
            apples_traj = gs_traj[..., gs_names.index("apples")]
            if is_cleanup:
                pollution = gs_traj[..., 0]
                metric["frac_steps_polluted"] = (pollution >= raw_env.thresholdDepletion).mean()
                metric["start_pollution"] = pollution[0].mean()
            if log_bins:
                a_bins = apples_traj.reshape(N_BINS, -1).mean(axis=1)
                for k in range(N_BINS):
                    metric[f"apples_bin_{k}"] = a_bins[k]
                if is_cleanup:
                    p_bins = pollution.reshape(N_BINS, -1).mean(axis=1)
                    for k in range(N_BINS):
                        metric[f"pollution_bin_{k}"] = p_bins[k]

            if spec.orch:
                # Orchestrator inputs as they were at each step (features + moving averages).
                x = orch.orch_input(feat_traj, ema_traj).reshape(T * E, -1)
                if condition == "OLs":  # each agent's surprise: lambda = 1 advantage, G_i - V_i
                    y = jnp.stack([_gae(traj_batch[i], 1.0)[0] for i in range(n_agents)], axis=-1)
                else:  # group forecast
                    rewards = jnp.stack([traj_batch[i].reward for i in range(n_agents)], axis=-1)
                    y = forecast_targets(rewards.astype(jnp.float32), o_horizon, 1.0)[..., None]
                y = orch.scale_targets(y.reshape(T * E, -1))

                def fit(os_):
                    return orch.fit_orchestrator(os_, x, y, o_steps)

                def frozen(os_):
                    return orch.fit_orchestrator(os_, x, y, 0)

                ostate, o_m = jax.lax.cond(broadcast, frozen, fit, ostate)
                metric.update(o_m)
                metric["orch_phase"] = broadcast.astype(jnp.float32)
                freq = msg_traj.mean((0, 1))
                for k in range(spec.n_codes):
                    metric[f"msg_{k}_freq"] = freq[k]
                    if is_cleanup:
                        w = msg_traj[..., k]
                        metric[f"msg_{k}_pollution"] = (w * pollution).sum() / (w.sum() + 1e-8)
                        metric[f"msg_{k}_growth"] = (w * gs_traj[..., SUFFIX_NAMES.index("growth")]).sum() / (
                            w.sum() + 1e-8)

            metric["update_step"] = update_step
            metric["env_step"] = update_step * T * E
            jax.debug.callback(lambda m: wandb.log(m), metric)
            runner_state = (train_state, env_state, last_obs, last_gs, last_feat, update_step, rng, ostate)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, gs0, feat0, 0, _rng, ostate)
        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        out = {"runner_state": runner_state, "metrics": metric}
        if spec.orch:
            out["extra_params"] = {"orchestrator": runner_state[7].params}
        return out

    return train


def load_orchestrator(ckpt_dir):
    from algorithms.utils.io_utils import load_params
    files = glob.glob(os.path.join(ckpt_dir, "*_orchestrator.pkl"))
    assert len(files) == 1, f"expected one *_orchestrator.pkl in {ckpt_dir}, found {files}"
    return load_params(files[0])


def make_policy(params, env, config, oparams=None):
    """Single-env recurrent policy for GIFs and diagnostics (broadcasting phase for OLg / OLs).
    Returns (init(state) -> carry, act(carry, obs, state, rng) -> (carry, actions))."""
    condition = config.get("CONDITION", "A0")
    spec = Spec(condition, env, config)
    hidden = int(config.get("RNN_HIDDEN", 128))
    nets = [RecurrentActorCritic(env.action_space().n, activation=config.get("ACTIVATION", "relu"), hidden=hidden)
            for _ in range(env.num_agents)]
    gs_fn = jax.jit(spec.gs_fn)
    feat_fn = jax.jit(spec.features)

    def init(state):
        feat = feat_fn(state)
        return [lstm_init_carry(1, hidden) for _ in nets], orch.ema_init(feat[None], spec.n_items)

    @jax.jit
    def _act(hs, ema, obs, gs, feat, rng):
        suffix, _ = spec.suffix(gs[None], feat[None], ema, oparams, True)
        acts, new_hs = [], []
        for i in range(len(nets)):
            rng, _rng = jax.random.split(rng)
            h, pi, _ = nets[i].apply(params[i], hs[i], obs[i][None, None], suffix[None])
            acts.append(pi.sample(seed=_rng)[0, 0])
            new_hs.append(h)
        return new_hs, acts

    def act(carry, obs, state, rng):
        hs, ema = carry
        new_hs, acts = _act(hs, ema, obs, gs_fn(state), feat_fn(state), rng)
        return (new_hs, ema), acts

    def after_step(carry, state):
        hs, ema = carry
        return hs, orch.ema_update(ema, feat_fn(state)[None], spec.n_items)

    return init, act, after_step


def evaluate(params, env, save_path, config):
    """Render one episode of the trained agents to a GIF (broadcasting phase for OLg / OLs)."""
    condition = config.get("CONDITION", "A0")
    oparams = load_orchestrator(os.path.dirname(save_path)) if uses_orchestrator(condition) else None
    init, act, after_step = make_policy(params, env, config, oparams)
    step_fn = jax.jit(env.step)
    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    obs, state = env.reset(_rng)
    carry = init(state)
    pics = [env.render(state)]
    root_dir = Path("evaluation/cleanup" if hasattr(env, "POTENTIAL_DIRT") else "evaluation/harvest")
    root_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(config["GIF_NUM_FRAMES"]):
        rng, k1, k2 = jax.random.split(rng, 3)
        carry, actions = act(carry, obs, state, k1)
        obs, state, reward, done, info = step_fn(k2, state, actions)
        carry = after_step(carry, state)
        pics.append(env.render(state))
    pics = [Image.fromarray(np.array(img)) for img in pics]
    gif_path = root_dir / f"{env.num_agents}-agents_rnn_{condition}_seed-{config['SEED']}_frames-{config['GIF_NUM_FRAMES']}.gif"
    pics[0].save(gif_path, format="GIF", save_all=True, optimize=False, append_images=pics[1:], duration=200, loop=0)


SINGLE_RUN_KWARGS = {"wandb_name": "ippo_cnn_cleanup_rnn_suffix", "evaluate_fn": evaluate}
TUNE_KWARGS = {"sweep_name": "cleanup_rnn_suffix"}
