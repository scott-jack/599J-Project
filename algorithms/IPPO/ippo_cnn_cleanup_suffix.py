"""
599J: IPPO on Cleanup with an optional global-state suffix (conditions in suffix/conditions.py:
A0, A1, AZ, A3, identity / reputation A3I, A3R, A3Rs, threshold features A3T,
view gating A3V, A3Vs, role recommendation A3C, A3CV; observed-only orchestrator A3o, A3oP,
A3oPg, A3oPgs, A3oC, A3oT).

Based on algorithms/IPPO/ippo_cnn_cleanup.py (stock). Differences, all on purpose:
  1. CONDITION selects the suffix (suffix/conditions.py). A0 uses the stock
     ActorCritic and no suffix. All others use suffix/network.py SuffixActorCritic.
     A3I/A3R/A3Rs also switch on extra observation planes in the env
     (condition_env_kwargs, merged into ENV_KWARGS, so the GIF env matches).
  2. Separate networks per agent only (PARAMETER_SHARING must be False).
  3. Each agent samples its action with its own random key. The stock loop used
     one key for all agents, so agents with near-identical logits (early in
     training) took the same action.
  4. Metrics are averaged over agents (stock logged agent 0 only), and new ones
     are logged for every condition, A0 included:
       collective_return   sum of agent returns / episode length
       gs_<name>           true global state, mean over the rollout
       pollution_bin_<k>, apples_bin_<k>   mean over the k-th tenth of the episode
       frac_steps_polluted share of steps with pollution >= the apple threshold
       value_ev            value explained variance, mean over agents
       clean_actions_per_agent  clean-beam actions per agent per episode
       clean_hits_per_agent     dirt cells cleaned per agent per episode
       zap_actions_per_agent    zap-beam actions per agent per episode
       zap_hits_per_episode     agents hit by a zap per episode (all agents)
       zap_hit_low_rep_share    hits on agents below the median true cleaning EMA,
                                / hits below + above (ties excluded). ~0.5 = indiscriminate
       zap_hit_river_share      share of hits on agents in the river zone
       equality                 1 - Gini of per-agent episode returns
       start_pollution          pollution at t = 0 (varies with initial_dirt_fraction_range)
       view_size_mean           mean visible window (what view gating gives / would give)
       clean_rate_assigned, clean_rate_unassigned   dirt cells per step while (not) recommended
                                to clean. Without role_recommendation the roles are still drawn
                                but hidden, so the two rates should match (built-in control).
       pointer_access_rate      share of agent-steps with own cleaning EMA >= pointer_tau (the
                                apple pointer access an agent has / would have; any condition)
       o_pollution_abs_err      |observed-only pollution estimate - true pollution|, mean
       gs_o_*                   observed-only estimates (orchestrator memory), mean
       forecast_mse, forecast_r2, forecast_mean, forecast_target_mean   (A3oF) orchestrator forecast fit
A2 / A2-t (shuffled control): a buffer holds the previous rollout's true global states; at every step each
env's suffix values come from a random step of a different env in that buffer (time stays real). The
first rollout uses the initial states. A sample of the buffer is saved as *_a2_bank.pkl for evaluation.
Also runs Harvest (ENV_NAME harvest_common_open; config ippo_cnn_harvest_suffix.yaml) with conditions
A0, A3o, A3oF. Cleanup-only metrics are skipped there.
Rewards are not changed.
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
import socialjax
from socialjax.wrappers.baselines import LogWrapper
from PIL import Image
from pathlib import Path
import wandb

from algorithms.utils import ActorCritic, Transition
from suffix.conditions import (HARVEST_CONDITIONS, apply_condition, check_condition, condition_env_kwargs,
                               uses_forecast, uses_orchestrator, uses_shuffle, uses_suffix)
from suffix.forecast import agent_suffix, fit_forecaster, forecast_targets, init_forecaster
from suffix.global_state import SUFFIX_NAMES, TIME_INDEX, global_state_spec, river_zone_mask
import glob
import os
from suffix.network import SuffixActorCritic

N_BINS = 10
A2_BANK_STRIDE = 10  # every 10th step of the last rollout is saved for evaluation


def shuffled_gs(gs, bank, key):
    """A2: for each env e, the global state of a random step of another env (e' != e) in bank [T, E, D];
    the time component stays real."""
    E = gs.shape[0]
    k1, k2 = jax.random.split(key)
    t_idx = jax.random.randint(k1, (E,), 0, bank.shape[0])
    e_idx = (jnp.arange(E) + jax.random.randint(k2, (E,), 1, E)) % E
    return bank[t_idx, e_idx].at[:, TIME_INDEX].set(gs[:, TIME_INDEX])


def bank_sample(gs, bank, key):
    """Evaluation version: bank [M, D] of saved global states from training (other episodes); gs [D]."""
    row = bank[jax.random.randint(key, (), 0, bank.shape[0])]
    return row.at[TIME_INDEX].set(gs[TIME_INDEX])


def build_networks(condition, n_agents, action_dim, activation):
    cls = SuffixActorCritic if uses_suffix(condition) else ActorCritic
    return [cls(action_dim, activation=activation) for _ in range(n_agents)]


def make_agent_obs(condition, image, suffix):
    """image: [B, H, W, C], suffix: [B, SUFFIX_DIM] (already transformed)."""
    return (image, suffix) if uses_suffix(condition) else image


def gini(x):
    """Gini coefficient of a 1-D array of non-negative values (0 = equal)."""
    x = jnp.sort(x)
    n = x.shape[0]
    cum = jnp.cumsum(x)
    return (n + 1 - 2 * jnp.sum(cum) / (cum[-1] + 1e-8)) / n


def make_train(config):
    condition = config.get("CONDITION", "A0")
    check_condition(condition)
    assert not uses_orchestrator(condition), f"{condition} runs with the recurrent trainer (--env cleanup_rnn_suffix)"
    assert not config["PARAMETER_SHARING"], "599J runs use separate networks per agent (PARAMETER_SHARING=False)."
    is_cleanup = config["ENV_NAME"] == "clean_up"
    if is_cleanup:
        # The condition decides the extra obs planes. Written into config so the
        # evaluation env (built by the runner from ENV_KWARGS) matches training.
        config["ENV_KWARGS"].update(condition_env_kwargs(condition))
    else:
        assert condition in HARVEST_CONDITIONS, f"{condition} is Cleanup-only; Harvest runs {HARVEST_CONDITIONS}"

    raw_env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    gs_fn, gs_names = global_state_spec(raw_env)
    gs_dim = len(gs_names)
    river_zone = jnp.asarray(river_zone_mask(raw_env)) if is_cleanup else None
    forecast = uses_forecast(condition)
    shuffle = uses_shuffle(condition)
    assert not shuffle or (is_cleanup and config["NUM_ENVS"] > 1), "A2 needs Cleanup and more than one env"
    f_horizon = int(config.get("FORECAST_HORIZON", 200))
    f_scale = float(config.get("FORECAST_SCALE", 10.0))
    f_steps = int(config.get("FORECAST_STEPS", 20))
    n_agents = raw_env.num_agents
    episode_len = config["ENV_KWARGS"]["num_inner_steps"]

    config["NUM_ACTORS"] = config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    config["MINIBATCH_SIZE"] = config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    # Episode-phase bins are meaningful only if one rollout = one episode, aligned
    # (fixed-length episodes, all envs reset together).
    log_bins = config["NUM_STEPS"] == episode_len and episode_len % N_BINS == 0
    if forecast:
        assert config["NUM_STEPS"] == episode_len, "A3oF needs episode-aligned rollouts (NUM_STEPS == num_inner_steps)"

    env = LogWrapper(raw_env, replace_info=False)
    obs_shape = env.observation_space()[0].shape

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def batched_gs(env_state):
        return jax.vmap(gs_fn)(env_state.env_state)  # [NUM_ENVS, gs_dim]

    def make_suffix(gs, fstate, bank=None, key=None):
        if shuffle and bank is not None:  # bank None: only the network-init call (shape only)
            gs = shuffled_gs(gs, bank, key)
        return agent_suffix(condition, gs, gs_names, fstate.params if forecast else None)

    def train(rng):
        network = build_networks(condition, n_agents, env.action_space().n, config["ACTIVATION"])
        init_img = jnp.zeros((1, *obs_shape))
        rng, _rng = jax.random.split(rng)
        n_obs_suffix = apply_condition(condition, jnp.zeros((1, gs_dim)), gs_names).shape[-1] if uses_suffix(condition) else 0
        fstate = init_forecaster(_rng, n_obs_suffix) if forecast else None
        init_suffix = make_suffix(jnp.zeros((1, gs_dim)), fstate) if uses_suffix(condition) else None
        init_x = make_agent_obs(condition, init_img, init_suffix)
        network_params = []
        for i in range(n_agents):
            rng, _rng = jax.random.split(rng)
            network_params.append(network[i].init(_rng, init_x))
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5))
        train_state = [
            TrainState.create(apply_fn=network[i].apply, params=network_params[i], tx=tx) for i in range(n_agents)
        ]

        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        gs0 = batched_gs(env_state)

        def _update_step(runner_state, unused):
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, last_gs, update_step, rng, fstate, bank = runner_state
                rng, k_suf = jax.random.split(rng)
                suffix = make_suffix(last_gs, fstate, bank, k_suf) if uses_suffix(condition) else None

                rng, _rng = jax.random.split(rng)
                agent_keys = jax.random.split(_rng, n_agents)
                obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))  # [n_agents, NUM_ENVS, H, W, C]
                env_act, log_prob, value, agent_obs = [], [], [], []
                for i in range(n_agents):
                    obs_i = make_agent_obs(condition, obs_batch[i], suffix)
                    pi, value_i = network[i].apply(train_state[i].params, obs_i)
                    action = pi.sample(seed=agent_keys[i])
                    env_act.append(action)
                    log_prob.append(pi.log_prob(action))
                    value.append(value_i)
                    agent_obs.append(obs_i)

                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                    rng_step, env_state, env_act
                )
                new_gs = batched_gs(env_state)
                # Zapped agents still stand where they were hit (respawn is applied next step).
                if is_cleanup:
                    locs = env_state.env_state.agent_locs  # [NUM_ENVS, n_agents, 3]
                    info["zapped_at_river"] = info["zapped"] * river_zone[locs[..., 0], locs[..., 1]]

                done = [v for v in done.values()]
                transition = []
                for i in range(n_agents):
                    info_i = {k: v[:, i].reshape((config["NUM_ACTORS"], 1)) for k, v in info.items()}
                    transition.append(
                        Transition(done[i], env_act[i], value[i], reward[:, i], log_prob[i], agent_obs[i], info_i)
                    )
                runner_state = (train_state, env_state, obsv, new_gs, update_step, rng, fstate, bank)
                # last_gs is the state the agents saw at this step (A2: the true state, not the shown one).
                return runner_state, (transition, last_gs)

            runner_state, (traj_batch, gs_traj) = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])

            train_state, env_state, last_obs, last_gs, update_step, rng, fstate, bank = runner_state
            rng, k_suf = jax.random.split(rng)
            last_suffix = make_suffix(last_gs, fstate, bank, k_suf) if uses_suffix(condition) else None
            last_obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))
            last_val = jnp.stack(
                [
                    network[i].apply(train_state[i].params, make_agent_obs(condition, last_obs_batch[i], last_suffix))[1]
                    for i in range(n_agents)
                ],
                axis=0,
            )

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = transition.done, transition.value, transition.reward
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages, (jnp.zeros_like(last_val), last_val), traj_batch, reverse=True, unroll=16
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = [], []
            for i in range(n_agents):
                a_i, t_i = _calculate_gae(traj_batch[i], last_val[i])
                advantages.append(a_i)
                targets.append(t_i)

            def _update_epoch(update_state, unused, network_used):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        pi, value = network_used.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)
                        value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
                            -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * gae
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2).mean()
                        entropy = pi.entropy().mean()
                        total_loss = loss_actor + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
                        return total_loss, (value_loss, loss_actor, entropy)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(train_state.params, traj_batch, advantages, targets)
                    train_state = train_state.apply_gradients(grads=grads)
                    return train_state, total_loss

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert batch_size == config["NUM_STEPS"] * config["NUM_ACTORS"], "batch size must be steps * actors"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree_util.tree_map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
                shuffled = jax.tree_util.tree_map(lambda x: jnp.take(x, permutation, axis=0), batch)
                minibatches = jax.tree_util.tree_map(
                    lambda x: jnp.reshape(x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])), shuffled
                )
                train_state, total_loss = jax.lax.scan(_update_minbatch, train_state, minibatches)
                return (train_state, traj_batch, advantages, targets, rng), total_loss

            agent_metrics = []
            for i in range(n_agents):
                update_state = (train_state[i], traj_batch[i], advantages[i], targets[i], rng)
                update_state, loss_info = jax.lax.scan(
                    lambda s, u: _update_epoch(s, u, network[i]), update_state, None, config["UPDATE_EPOCHS"]
                )
                train_state[i] = update_state[0]
                rng = update_state[-1]
                m = {k: v.mean() for k, v in traj_batch[i].info.items()}
                m["loss"] = loss_info[0].mean()
                resid = targets[i] - traj_batch[i].value
                m["value_ev"] = 1.0 - jnp.var(resid) / (jnp.var(targets[i]) + 1e-8)
                agent_metrics.append(m)

            update_step = update_step + 1
            # Mean over agents for every per-agent metric.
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
                metric["zap_hit_low_rep_share"] = metric["zapped_low_rep"] / (
                    metric["zapped_low_rep"] + metric["zapped_high_rep"] + 1e-8)
                metric["zap_hit_river_share"] = metric["zapped_at_river"] / (metric["zapped"] + 1e-8)
                metric["view_size_mean"] = metric["view_size"]
                metric["clean_rate_assigned"] = metric["clean_hits_assigned"] / (metric["assigned"] + 1e-8)
                metric["clean_rate_unassigned"] = (metric["clean_hits"] - metric["clean_hits_assigned"]) / (
                    1.0 - metric["assigned"] + 1e-8)
                metric["pointer_access_rate"] = metric["pointer_access"]
            for k in range(n_agents):
                metric[f"return_agent_{k}"] = returns[k]

            for j, name in enumerate(gs_names):
                metric[f"gs_{name}"] = gs_traj[..., j].mean()
            apples_traj = gs_traj[..., gs_names.index("apples")]  # [NUM_STEPS, NUM_ENVS]
            if is_cleanup:
                pollution = gs_traj[..., 0]
                metric["o_pollution_abs_err"] = jnp.abs(
                    gs_traj[..., SUFFIX_NAMES.index("o_pollution")] - pollution).mean()
                metric["frac_steps_polluted"] = (pollution >= raw_env.thresholdDepletion).mean()
            else:
                metric["o_apples_abs_err"] = jnp.abs(gs_traj[..., gs_names.index("o_apples")] - apples_traj).mean()
            if log_bins:
                a_bins = apples_traj.reshape(N_BINS, -1).mean(axis=1)
                for k in range(N_BINS):
                    metric[f"apples_bin_{k}"] = a_bins[k]
                if is_cleanup:
                    metric["start_pollution"] = pollution[0].mean()  # rollout step 0 = episode step 0
                    p_bins = pollution.reshape(N_BINS, -1).mean(axis=1)
                    for k in range(N_BINS):
                        metric[f"pollution_bin_{k}"] = p_bins[k]

            # A3oF: fit the orchestrator's forecast on this rollout (used from the next rollout on).
            if forecast:
                rewards = jnp.stack([traj_batch[i].reward for i in range(n_agents)], axis=-1)  # [T, E, N]
                y = forecast_targets(rewards.astype(jnp.float32), f_horizon, f_scale).reshape(-1)
                x = apply_condition(condition, gs_traj, gs_names).reshape(y.shape[0], -1)
                fstate, f_metrics = fit_forecaster(fstate, x, y, f_steps)
                metric.update(f_metrics)

            metric["update_step"] = update_step
            metric["env_step"] = update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
            jax.debug.callback(lambda m: wandb.log(m), metric)

            if shuffle:
                bank = gs_traj  # this rollout's true states: the next rollout's "other episodes"
            runner_state = (train_state, env_state, last_obs, last_gs, update_step, rng, fstate, bank)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        bank0 = jnp.broadcast_to(gs0[None], (config["NUM_STEPS"],) + gs0.shape) if shuffle else jnp.zeros(())
        runner_state = (train_state, env_state, obsv, gs0, 0, _rng, fstate, bank0)
        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        out = {"runner_state": runner_state, "metrics": metric}
        if forecast:
            out["extra_params"] = {"forecaster": runner_state[6].params}  # saved by the runner
        if shuffle:
            b = runner_state[7][::A2_BANK_STRIDE]
            out["extra_params"] = {"a2_bank": b.reshape((-1, b.shape[-1]))}
        return out

    return train


def load_forecaster(ckpt_dir):
    """A3oF: the orchestrator's forecaster parameters saved next to the agent checkpoints."""
    from algorithms.utils.io_utils import load_params
    files = glob.glob(os.path.join(ckpt_dir, "*_forecaster.pkl"))
    assert len(files) == 1, f"expected one *_forecaster.pkl in {ckpt_dir}, found {files}"
    return load_params(files[0])


def load_a2_bank(ckpt_dir):
    """A2 / A2-t: global states saved from the last training rollout, [M, D]."""
    import pickle
    files = glob.glob(os.path.join(ckpt_dir, "*_a2_bank.pkl"))
    assert len(files) == 1, f"expected one *_a2_bank.pkl in {ckpt_dir}, found {files}"
    with open(files[0], "rb") as f:
        return pickle.load(f)


def evaluate(params, env, save_path, config):
    """Render one episode of the trained agents to a GIF (same suffix as in training)."""
    condition = config.get("CONDITION", "A0")
    gs_raw, gs_names = global_state_spec(env)
    gs_fn = jax.jit(gs_raw)
    fparams = load_forecaster(os.path.dirname(save_path)) if uses_forecast(condition) else None
    bank = jnp.asarray(load_a2_bank(os.path.dirname(save_path))) if uses_shuffle(condition) else None
    network = build_networks(condition, env.num_agents, env.action_space().n, config.get("ACTIVATION", "relu"))
    apply_fns = [jax.jit(network[i].apply) for i in range(env.num_agents)]
    step_fn = jax.jit(env.step)

    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    obs, state = env.reset(_rng)
    pics = [env.render(state)]
    root_dir = Path("evaluation/cleanup" if hasattr(env, "POTENTIAL_DIRT") else "evaluation/harvest")
    root_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(config["GIF_NUM_FRAMES"]):
        gs = gs_fn(state)
        if bank is not None:
            rng, _rng = jax.random.split(rng)
            gs = bank_sample(gs, bank, _rng)
        suffix = agent_suffix(condition, gs[None], gs_names, fparams) if uses_suffix(condition) else None
        actions = []
        for i in range(env.num_agents):
            img = jnp.expand_dims(obs[i], axis=0)
            pi, _ = apply_fns[i](params[i], make_agent_obs(condition, img, suffix))
            rng, _rng = jax.random.split(rng)
            actions.append(pi.sample(seed=_rng).squeeze())
        rng, _rng = jax.random.split(rng)
        obs, state, reward, done, info = step_fn(_rng, state, actions)
        pics.append(env.render(state))

    print("Saving Episode GIF")
    pics = [Image.fromarray(np.array(img)) for img in pics]
    gif_path = root_dir / f"{env.num_agents}-agents_{condition}_seed-{config['SEED']}_frames-{config['GIF_NUM_FRAMES']}.gif"
    pics[0].save(gif_path, format="GIF", save_all=True, optimize=False, append_images=pics[1:], duration=200, loop=0)


# Used by algorithms/train.py to dispatch through algorithms.IPPO._runner.
SINGLE_RUN_KWARGS = {"wandb_name": "ippo_cnn_cleanup_suffix", "evaluate_fn": evaluate}
TUNE_KWARGS = {"sweep_name": "cleanup_suffix"}
