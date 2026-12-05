"""
599J: IPPO on Cleanup with an optional global-state suffix (conditions A0, A1, A3).

Based on algorithms/IPPO/ippo_cnn_cleanup.py (stock). Differences, all on purpose:
  1. CONDITION selects the suffix (suffix/conditions.py). A0 uses the stock
     ActorCritic and no suffix. A1/A3 use suffix/network.py SuffixActorCritic.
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
from suffix.conditions import apply_condition, check_condition, uses_suffix
from suffix.global_state import (
    SUFFIX_DIM,
    SUFFIX_NAMES,
    SUFFIX_NAMES_WITH_HISTORY,
    SUFFIX_NAMES_WITH_SPAWN,
    cleanup_history_counts,
    make_cleanup_global_state,
)
from suffix.network import SuffixActorCritic

N_BINS = 10


def build_networks(condition, n_agents, action_dim, activation):
    cls = SuffixActorCritic if uses_suffix(condition) else ActorCritic
    return [cls(action_dim, activation=activation) for _ in range(n_agents)]


def make_agent_obs(condition, image, suffix):
    """image: [B, H, W, C], suffix: [B, SUFFIX_DIM] (already transformed)."""
    return (image, suffix) if uses_suffix(condition) else image


def make_train(config):
    condition = config.get("CONDITION", "A0")
    include_spawn_rate = config.get(
        "suffix_include_spawn_rate",
        config.get("SUFFIX_INCLUDE_SPAWN_RATE", False),
    )
    include_history = config.get("suffix_include_history", False)
    history_window = int(config.get("history_window", 50))
    history_cap = float(config.get("history_cap", 40.0))
    env_kwargs = dict(config["ENV_KWARGS"])
    dirt_spawn_scale = float(env_kwargs.get("dirt_spawn_scale", 1.0))
    remove_apple_counter = bool(env_kwargs.get("remove_apple_counter", False))
    if include_spawn_rate and (
        include_history or remove_apple_counter or dirt_spawn_scale != 1.0
    ):
        raise ValueError(
            "suffix_include_spawn_rate cannot be combined with suffix_include_history, "
            "remove_apple_counter, or dirt_spawn_scale != 1.0"
        )
    check_condition(condition, include_history=include_history)
    if config.get("PARAMETER_SHARING", False):
        raise ValueError("599J runs use separate networks per agent (PARAMETER_SHARING=False).")
    if history_window < 1:
        raise ValueError("history_window must be at least 1")
    if history_cap <= 0:
        raise ValueError("history_cap must be greater than 0")

    env_kwargs.update(
        suffix_include_history=include_history,
        history_window=history_window,
    )
    raw_env = socialjax.make(config["ENV_NAME"], **env_kwargs)
    gs_fn = make_cleanup_global_state(
        raw_env,
        include_spawn_rate=include_spawn_rate,
        include_history=include_history,
        history_window=history_window,
        history_cap=history_cap,
    )
    n_agents = raw_env.num_agents
    suffix_dim = SUFFIX_DIM + (2 if include_history else int(include_spawn_rate))
    suffix_names = (
        SUFFIX_NAMES_WITH_HISTORY
        if include_history
        else SUFFIX_NAMES_WITH_SPAWN if include_spawn_rate else SUFFIX_NAMES
    )
    metric_suffix_names = suffix_names[:4] if include_history else suffix_names
    config["num_agents"] = n_agents
    config["suffix_dim"] = suffix_dim
    print(
        "[suffix-config]"
        f" num_agents={n_agents}"
        f" suffix_dim={suffix_dim}"
        f" condition={condition}"
        f" remove_apple_counter={remove_apple_counter}"
        f" suffix_include_history={include_history}"
        f" history_window={history_window}"
        f" dirt_spawn_scale={dirt_spawn_scale}"
        f" randomize_start_pollution={config['ENV_KWARGS'].get('randomize_start_pollution', False)}"
        f" start_pollution_max={config['ENV_KWARGS'].get('start_pollution_max', 0.3)}"
        f" suffix_include_spawn_rate={include_spawn_rate}"
        f" history_cap={history_cap}",
        flush=True,
    )
    episode_len = config["ENV_KWARGS"]["num_inner_steps"]

    config["NUM_ACTORS"] = config["NUM_ENVS"]
    config["NUM_UPDATES"] = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    config["MINIBATCH_SIZE"] = config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    # Episode-phase bins are meaningful only if one rollout = one episode, aligned
    # (fixed-length episodes, all envs reset together).
    log_bins = config["NUM_STEPS"] == episode_len and episode_len % N_BINS == 0

    env = LogWrapper(raw_env, replace_info=False)
    obs_shape = env.observation_space()[0].shape

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def batched_gs(env_state):
        return jax.vmap(gs_fn)(env_state.env_state)

    def batched_history_counts(env_state):
        return jax.vmap(
            lambda state: cleanup_history_counts(state, history_window)
        )(env_state.env_state)

    def condition_suffix(gs):
        if not uses_suffix(condition):
            return None
        if include_history:
            return jax.vmap(lambda agent_gs: apply_condition(condition, agent_gs))(gs)
        return apply_condition(condition, gs)

    def suffix_for_agent(suffix, agent_index):
        return suffix[:, agent_index] if include_history else suffix

    def train(rng):
        network = build_networks(condition, n_agents, env.action_space().n, config["ACTIVATION"])
        init_img = jnp.zeros((1, *obs_shape))
        init_x = make_agent_obs(condition, init_img, jnp.zeros((1, suffix_dim)))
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
                train_state, env_state, last_obs, last_gs, update_step, rng = runner_state
                suffix = condition_suffix(last_gs)
                if include_history:
                    raw_own_recent, raw_group_recent = batched_history_counts(env_state)
                else:
                    raw_own_recent = jnp.zeros((config["NUM_ENVS"], n_agents), dtype=jnp.float32)
                    raw_group_recent = jnp.zeros((config["NUM_ENVS"],), dtype=jnp.float32)

                rng, _rng = jax.random.split(rng)
                agent_keys = jax.random.split(_rng, n_agents)
                obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))  # [n_agents, NUM_ENVS, H, W, C]
                env_act, log_prob, value, agent_obs = [], [], [], []
                for i in range(n_agents):
                    suffix_i = suffix_for_agent(suffix, i) if uses_suffix(condition) else None
                    obs_i = make_agent_obs(condition, obs_batch[i], suffix_i)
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

                done = [v for v in done.values()]
                transition = []
                for i in range(n_agents):
                    info_i = {k: v[:, i].reshape((config["NUM_ACTORS"], 1)) for k, v in info.items()}
                    transition.append(
                        Transition(done[i], env_act[i], value[i], reward[:, i], log_prob[i], agent_obs[i], info_i)
                    )
                runner_state = (train_state, env_state, obsv, new_gs, update_step, rng)
                # last_gs is the state the agents saw at this step.
                return runner_state, (transition, last_gs, raw_own_recent, raw_group_recent)

            runner_state, (traj_batch, gs_traj, raw_own_traj, raw_group_traj) = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )

            train_state, env_state, last_obs, last_gs, update_step, rng = runner_state
            last_suffix = condition_suffix(last_gs)
            last_obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))
            last_val = jnp.stack(
                [
                    network[i].apply(
                        train_state[i].params,
                        make_agent_obs(
                            condition,
                            last_obs_batch[i],
                            suffix_for_agent(last_suffix, i) if uses_suffix(condition) else None,
                        ),
                    )[1]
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
            metric["clean_actions_per_agent"] = metric["clean_action_info"] * episode_len
            metric["cleaning_rate"] = metric["clean_actions_per_agent"] / episode_len
            return_scale = jnp.abs(returns).mean() + 1e-8
            gini = jnp.abs(returns[:, None] - returns[None, :]).sum() / (
                2 * n_agents * n_agents * return_scale
            )
            metric["equality"] = 1.0 - gini
            
            for k in range(n_agents):
                metric[f"return_agent_{k}"] = returns[k]

            if include_history:
                pollution = gs_traj[..., 0, 0]
                apples = gs_traj[..., 0, 1]
            else:
                pollution = gs_traj[..., 0]
                apples = gs_traj[..., 1]
            metric["starting_pollution"] = pollution[0].mean()
            spawn_interpolation = (pollution - raw_env.thresholdDepletion) / (
                raw_env.thresholdRestoration - raw_env.thresholdDepletion
            )
            realized_spawn_probability = jnp.clip(
                raw_env.maxAppleGrowthRate * jnp.clip(spawn_interpolation, -jnp.inf, 1.0),
                0.0,
                raw_env.maxAppleGrowthRate,
            )
            metric["spawn_probability"] = realized_spawn_probability.mean()
            for j, name in enumerate(metric_suffix_names):
                gs_values = gs_traj[..., 0, j] if include_history else gs_traj[..., j]
                metric[f"gs_{name}"] = gs_values.mean()
            metric["frac_steps_polluted"] = (pollution >= raw_env.thresholdDepletion).mean()
            if include_history:
                group_recent_per_agent = jnp.broadcast_to(
                    raw_group_traj[..., None],
                    raw_own_traj.shape,
                )
                all_history_values = jnp.stack(
                    [raw_own_traj, group_recent_per_agent],
                    axis=-1,
                )
                metric["own_recent_unclipped_mean"] = raw_own_traj.mean()
                metric["own_recent_unclipped_max"] = raw_own_traj.max()
                metric["group_recent_unclipped_mean"] = raw_group_traj.mean()
                metric["group_recent_unclipped_max"] = raw_group_traj.max()
                metric["history_fraction_at_cap"] = (
                    all_history_values >= history_cap
                ).mean()
            if log_bins:
                p_bins = pollution.reshape(N_BINS, -1).mean(axis=1)
                a_bins = apples.reshape(N_BINS, -1).mean(axis=1)
                s_probability_bins = realized_spawn_probability.reshape(N_BINS, -1).mean(axis=1)
                spawn_index = 3 if include_spawn_rate else None
                s_bins = gs_traj[..., spawn_index].reshape(N_BINS, -1).mean(axis=1) if include_spawn_rate else None
                for k in range(N_BINS):
                    metric[f"pollution_bin_{k}"] = p_bins[k]
                    metric[f"apples_bin_{k}"] = a_bins[k]
                    metric[f"spawn_probability_bin_{k}"] = s_probability_bins[k]
                    if include_spawn_rate:
                        metric[f"spawn_rate_bin_{k}"] = s_bins[k]

            metric["update_step"] = update_step
            metric["env_step"] = update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
            jax.debug.callback(lambda m: wandb.log(m), metric)

            runner_state = (train_state, env_state, last_obs, last_gs, update_step, rng)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, gs0, 0, _rng)
        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        return {"runner_state": runner_state, "metrics": metric}

    return train


def evaluate(params, env, save_path, config):
    """Render one episode of the trained agents to a GIF (same suffix as in training)."""
    condition = config.get("CONDITION", "A0")
    include_history = config.get("suffix_include_history", False)
    include_spawn_rate = config.get(
        "suffix_include_spawn_rate",
        config.get("SUFFIX_INCLUDE_SPAWN_RATE", False),
    )
    gs_fn = jax.jit(
        make_cleanup_global_state(
            env,
            include_spawn_rate=include_spawn_rate,
            include_history=include_history,
            history_window=int(config.get("history_window", 50)),
            history_cap=float(config.get("history_cap", 40.0)),
        )
    )
    network = build_networks(condition, env.num_agents, env.action_space().n, config.get("ACTIVATION", "relu"))
    apply_fns = [jax.jit(network[i].apply) for i in range(env.num_agents)]
    step_fn = jax.jit(env.step)

    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    obs, state = env.reset(_rng)
    pics = [env.render(state)]
    root_dir = Path("evaluation/cleanup")
    root_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(config["GIF_NUM_FRAMES"]):
        if uses_suffix(condition):
            true_state = gs_fn(state)
            suffix = (
                apply_condition(condition, true_state)
                if include_history
                else apply_condition(condition, true_state[None])
            )
        else:
            suffix = None
        actions = []
        for i in range(env.num_agents):
            img = jnp.expand_dims(obs[i], axis=0)
            suffix_i = suffix[i][None] if include_history and uses_suffix(condition) else suffix
            pi, _ = apply_fns[i](params[i], make_agent_obs(condition, img, suffix_i))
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
