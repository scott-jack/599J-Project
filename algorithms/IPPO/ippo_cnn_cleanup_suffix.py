"""
599J: IPPO on Cleanup with an optional global-state suffix (conditions A0, A1, A3, A3-t, A5a, A3-t-noinv,
A3-t-hunger).

Based on algorithms/IPPO/ippo_cnn_cleanup.py (stock). Differences, all on purpose:
  1. CONDITION selects the suffix (suffix/conditions.py). A0 uses the stock
     ActorCritic and no suffix. A1/A3/A3-t/A5a use suffix/network.py SuffixActorCritic.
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
  5. A5a only: the runner state holds designated[NUM_ENVS] (this episode's designated agent), drawn at reset and
     redrawn wherever an episode ends; each agent's suffix carries its own bit (suffix.conditions.agent_suffix).
     Extra metrics: clean_actions_designated / clean_actions_others (per agent per episode),
     return_designated / return_others (apples per agent per episode), designated_top_cleaner_frac
     (share of episodes where the designated agent fires the clean beam most; chance = 1/7).
  6. A3-t-noinv / A3-t-hunger: the apple-count channels of the image are zeroed (suffix.conditions.mask_obs, applied
     in make_agent_obs). A3-t-hunger: the runner state also holds a tracker (recent apples per agent, recent
     effective clean shots per env; suffix.conditions.update_tracker), reset at episode end.
  7. All conditions (added 2026-12-04): effective_clean_shots_per_agent (clean beam fired with dirt in it, per agent
     per episode) and clean_shots_bin_<k> (effective shots by all agents in the k-th tenth of the episode).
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
from socialjax.environments.cleanup.clean_up import Actions
from suffix.conditions import (agent_suffix, check_condition, draw_designated, init_tracker, mask_obs,
                               redraw_designated, suffix_dim, update_tracker, uses_designated, uses_suffix,
                               uses_tracker)
from suffix.global_state import SUFFIX_DIM, SUFFIX_NAMES, make_beam_hits, make_cleanup_global_state
from suffix.network import SuffixActorCritic

N_BINS = 10


def build_networks(condition, n_agents, action_dim, activation):
    cls = SuffixActorCritic if uses_suffix(condition) else ActorCritic
    return [cls(action_dim, activation=activation) for _ in range(n_agents)]


def make_agent_obs(condition, image, suffix):
    """image: [B, H, W, C], suffix: [B, suffix_dim] (already transformed). Hides apple counts if the condition says so."""
    image = mask_obs(condition, image)
    return (image, suffix) if uses_suffix(condition) else image


def make_train(config):
    condition = config.get("CONDITION", "A0")
    check_condition(condition)
    assert not config["PARAMETER_SHARING"], "599J runs use separate networks per agent (PARAMETER_SHARING=False)."

    raw_env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    gs_fn = make_cleanup_global_state(raw_env)
    beam_fn = make_beam_hits(raw_env)
    n_agents = raw_env.num_agents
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
        return jax.vmap(gs_fn)(env_state.env_state)  # [NUM_ENVS, SUFFIX_DIM]

    def train(rng):
        network = build_networks(condition, n_agents, env.action_space().n, config["ACTIVATION"])
        init_img = jnp.zeros((1, *obs_shape))
        init_x = make_agent_obs(condition, init_img, jnp.zeros((1, suffix_dim(condition))))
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
        rng, _rng = jax.random.split(rng)
        designated0 = draw_designated(_rng, config["NUM_ENVS"], n_agents)  # used only by A5a
        tracker0 = init_tracker(config["NUM_ENVS"], n_agents)  # used only by A3-t-hunger

        def _update_step(runner_state, unused):
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, last_gs, designated, tracker, update_step, rng = runner_state

                rng, _rng = jax.random.split(rng)
                agent_keys = jax.random.split(_rng, n_agents)
                obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))  # [n_agents, NUM_ENVS, H, W, C]
                env_act, log_prob, value, agent_obs = [], [], [], []
                for i in range(n_agents):
                    suffix_i = agent_suffix(condition, last_gs, designated, i, tracker) if uses_suffix(condition) else None
                    obs_i = make_agent_obs(condition, obs_batch[i], suffix_i)
                    pi, value_i = network[i].apply(train_state[i].params, obs_i)
                    action = pi.sample(seed=agent_keys[i])
                    env_act.append(action)
                    log_prob.append(pi.log_prob(action))
                    value.append(value_i)
                    agent_obs.append(obs_i)

                hits = jax.vmap(beam_fn)(env_state.env_state)  # [NUM_ENVS, n_agents], before the step
                shots = (jnp.stack(env_act, axis=1) == Actions.zap_clean) & (hits > 0)
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                    rng_step, env_state, env_act
                )
                new_gs = batched_gs(env_state)
                # The env auto-resets on episode end, so obsv already belongs to the next episode: redraw now.
                rng, _rng = jax.random.split(rng)
                new_designated = redraw_designated(_rng, designated, done["__all__"], n_agents)
                new_tracker = update_tracker(tracker, reward > 0, shots, done["__all__"])

                done = [done[k] for k in done if k != "__all__"]
                transition = []
                for i in range(n_agents):
                    info_i = {k: v[:, i].reshape((config["NUM_ACTORS"], 1)) for k, v in info.items()}
                    transition.append(
                        Transition(done[i], env_act[i], value[i], reward[:, i], log_prob[i], agent_obs[i], info_i)
                    )
                runner_state = (train_state, env_state, obsv, new_gs, new_designated, new_tracker, update_step, rng)
                # last_gs / designated are what the agents saw at this step.
                return runner_state, (transition, last_gs, designated, shots)

            runner_state, (traj_batch, gs_traj, des_traj, shot_traj) = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"])

            train_state, env_state, last_obs, last_gs, designated, tracker, update_step, rng = runner_state
            last_obs_batch = jnp.transpose(last_obs, (1, 0, 2, 3, 4))

            def _last_suffix(i):
                return agent_suffix(condition, last_gs, designated, i, tracker) if uses_suffix(condition) else None

            last_val = jnp.stack(
                [
                    network[i].apply(train_state[i].params, make_agent_obs(condition, last_obs_batch[i], _last_suffix(i)))[1]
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
            for k in range(n_agents):
                metric[f"return_agent_{k}"] = returns[k]

            if uses_designated(condition):
                # des_traj: [NUM_STEPS, NUM_ENVS]. clean / rew: [n_agents, NUM_STEPS, NUM_ENVS].
                clean = jnp.stack([traj_batch[i].info["clean_action_info"].reshape(des_traj.shape) for i in range(n_agents)])
                rew = jnp.stack([traj_batch[i].reward.reshape(des_traj.shape) for i in range(n_agents)])
                is_des = (des_traj[None] == jnp.arange(n_agents)[:, None, None]).astype(jnp.float32)
                n_des = is_des.sum() / episode_len  # designated agent-episodes
                n_oth = (1.0 - is_des).sum() / episode_len
                metric["clean_actions_designated"] = (clean * is_des).sum() / n_des
                metric["clean_actions_others"] = (clean * (1.0 - is_des)).sum() / n_oth
                metric["return_designated"] = (rew * is_des).sum() / n_des
                metric["return_others"] = (rew * (1.0 - is_des)).sum() / n_oth
                if log_bins:  # one rollout = one aligned episode, so the designated agent is des_traj[0]
                    per_agent = clean.sum(1)  # [n_agents, NUM_ENVS]
                    top = jnp.argmax(per_agent, axis=0)
                    metric["designated_top_cleaner_frac"] = ((top == des_traj[0]) & (per_agent.max(0) > 0)).mean()

            # shot_traj: [NUM_STEPS, NUM_ENVS, n_agents] effective clean shots
            n_episodes = config["NUM_STEPS"] * config["NUM_ENVS"] / episode_len
            metric["effective_clean_shots_per_agent"] = shot_traj.sum() / n_episodes / n_agents
            if log_bins:
                s_bins = shot_traj.sum((1, 2)).reshape(N_BINS, -1).sum(axis=1) / config["NUM_ENVS"]
                for k in range(N_BINS):
                    metric[f"clean_shots_bin_{k}"] = s_bins[k]

            pollution = gs_traj[..., 0]  # [NUM_STEPS, NUM_ENVS]
            for j, name in enumerate(SUFFIX_NAMES):
                metric[f"gs_{name}"] = gs_traj[..., j].mean()
            metric["frac_steps_polluted"] = (pollution >= raw_env.thresholdDepletion).mean()
            if log_bins:
                p_bins = pollution.reshape(N_BINS, -1).mean(axis=1)
                a_bins = gs_traj[..., 1].reshape(N_BINS, -1).mean(axis=1)
                for k in range(N_BINS):
                    metric[f"pollution_bin_{k}"] = p_bins[k]
                    metric[f"apples_bin_{k}"] = a_bins[k]

            metric["update_step"] = update_step
            metric["env_step"] = update_step * config["NUM_STEPS"] * config["NUM_ENVS"]
            jax.debug.callback(lambda m: wandb.log(m), metric)

            runner_state = (train_state, env_state, last_obs, last_gs, designated, tracker, update_step, rng)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, gs0, designated0, tracker0, 0, _rng)
        runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
        return {"runner_state": runner_state, "metrics": metric}

    return train


def evaluate(params, env, save_path, config):
    """Render one episode of the trained agents to a GIF (same suffix as in training)."""
    condition = config.get("CONDITION", "A0")
    gs_fn = jax.jit(make_cleanup_global_state(env))
    beam_fn = jax.jit(make_beam_hits(env))
    network = build_networks(condition, env.num_agents, env.action_space().n, config.get("ACTIVATION", "relu"))
    apply_fns = [jax.jit(network[i].apply) for i in range(env.num_agents)]
    step_fn = jax.jit(env.step)

    rng = jax.random.PRNGKey(0)
    rng, _rng = jax.random.split(rng)
    obs, state = env.reset(_rng)
    rng, _rng = jax.random.split(rng)
    designated = draw_designated(_rng, 1, env.num_agents)  # A5a only; fixed for the GIF episode
    if uses_designated(condition):
        print(f"GIF episode: designated agent = {int(designated[0])}")
    tracker = init_tracker(1, env.num_agents)  # A3-t-hunger only
    pics = [env.render(state)]
    root_dir = Path("evaluation/cleanup")
    root_dir.mkdir(parents=True, exist_ok=True)

    for _ in range(config["GIF_NUM_FRAMES"]):
        gs = gs_fn(state)[None]
        actions = []
        for i in range(env.num_agents):
            img = jnp.expand_dims(obs[i], axis=0)
            suffix = agent_suffix(condition, gs, designated, i, tracker) if uses_suffix(condition) else None
            pi, _ = apply_fns[i](params[i], make_agent_obs(condition, img, suffix))
            rng, _rng = jax.random.split(rng)
            actions.append(pi.sample(seed=_rng).squeeze())
        shots = (jnp.stack(actions) == Actions.zap_clean) & (beam_fn(state) > 0)
        rng, _rng = jax.random.split(rng)
        obs, state, reward, done, info = step_fn(_rng, state, actions)
        ate = jnp.stack([jnp.reshape(reward[i], ()) for i in range(env.num_agents)]) > 0
        tracker = update_tracker(tracker, ate[None], shots[None], jnp.reshape(done["__all__"], (1,)))
        pics.append(env.render(state))

    print("Saving Episode GIF")
    pics = [Image.fromarray(np.array(img)) for img in pics]
    des = f"_designated-{int(designated[0])}" if uses_designated(condition) else ""
    gif_path = root_dir / f"{env.num_agents}-agents_{condition}_seed-{config['SEED']}{des}_frames-{config['GIF_NUM_FRAMES']}.gif"
    pics[0].save(gif_path, format="GIF", save_all=True, optimize=False, append_images=pics[1:], duration=200, loop=0)


# Used by algorithms/train.py to dispatch through algorithms.IPPO._runner.
SINGLE_RUN_KWARGS = {"wandb_name": "ippo_cnn_cleanup_suffix", "evaluate_fn": evaluate}
TUNE_KWARGS = {"sweep_name": "cleanup_suffix"}
