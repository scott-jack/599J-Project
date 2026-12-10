#!/usr/bin/env python3
"""Inspect saved Cleanup IPPO policies with repeatable suffix interventions."""

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INSPECT_ROOT = REPO_ROOT / "results_local" / "inspect"
sys.path.insert(0, str(REPO_ROOT))
os.environ["MPLCONFIGDIR"] = str(INSPECT_ROOT / ".matplotlib")

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import socialjax
from algorithms.IPPO.ippo_cnn_cleanup_suffix import build_networks, make_agent_obs
from algorithms.utils import load_params
from socialjax.environments.cleanup.clean_up import Actions
from suffix.conditions import apply_condition, check_condition, uses_suffix
from suffix.global_state import SUFFIX_DIM, make_cleanup_global_state


PILOT_RUNS = (
    ("A0", "A0"),
    ("A1", "A1"),
    ("A3plus", "A3"),
)
ACTION_NAMES = tuple(action.name for action in Actions)


def _agent_index(path):
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"unexpected per-agent parameter filename: {path}") from error


def find_pilot_run(runs_dir, tag, condition, seed=0):
    matches = []
    for metadata_path in runs_dir.glob("*/run_meta.json"):
        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if metadata.get("condition") != condition or metadata.get("seed") != seed:
            continue
        folder_name = metadata_path.parent.name
        if metadata.get("tag") == tag or f"_s{seed}_{tag}_" in folder_name:
            matches.append((metadata_path.parent, metadata))

    if len(matches) != 1:
        names = [path.name for path, _ in matches]
        raise ValueError(
            f"expected one {tag} run (condition={condition}, seed={seed}); "
            f"found {names}"
        )
    run_dir, metadata = matches[0]
    if metadata.get("return_code") != 0:
        raise ValueError(f"{tag} run has not completed successfully: {run_dir}")
    return run_dir


def load_run(run_dir):
    run_dir = run_dir.expanduser().resolve()
    config_path = run_dir / "resolved_config.json"
    if not run_dir.is_dir() or not config_path.is_file():
        raise FileNotFoundError(f"expected a finished run with resolved_config.json: {run_dir}")

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if config.get("ENV_NAME") != "clean_up":
        raise ValueError(f"expected a Cleanup run, got ENV_NAME={config.get('ENV_NAME')!r}")

    condition = config.get("CONDITION", "A0")
    include_history = config.get("suffix_include_history", False)
    history_window = int(config.get("history_window", 50))
    history_cap = float(config.get("history_cap", 10.0))
    check_condition(condition, include_history=include_history)
    env_kwargs = config["ENV_KWARGS"]
    include_spawn_rate = config.get(
        "suffix_include_spawn_rate",
        config.get("SUFFIX_INCLUDE_SPAWN_RATE", False),
    )
    suffix_dim = SUFFIX_DIM + (2 if include_history else int(include_spawn_rate))

    if config.get("PARAMETER_SHARING", False):
        raise ValueError("expected separate per-agent parameters, but PARAMETER_SHARING is enabled")
    parameter_dir = run_dir / "checkpoints" / "individual"
    parameter_paths = sorted(parameter_dir.glob("*.pkl"), key=_agent_index)
    num_agents = env_kwargs["num_agents"]
    indices = [_agent_index(path) for path in parameter_paths]
    if indices != list(range(num_agents)):
        raise ValueError(
            f"expected parameter files for agents 0..{num_agents - 1} in "
            f"{parameter_dir}; found indices {indices}"
        )
    params = [load_params(str(path)) for path in parameter_paths]

    env_kwargs = dict(env_kwargs)
    env_kwargs.update(
        suffix_include_history=include_history,
        history_window=history_window,
    )
    env = socialjax.make(config["ENV_NAME"], **env_kwargs)
    networks = build_networks(
        condition,
        num_agents,
        env.action_space().n,
        config.get("ACTIVATION", "relu"),
    )
    global_state = make_cleanup_global_state(
        env,
        include_spawn_rate=include_spawn_rate,
        include_history=include_history,
        history_window=history_window,
        history_cap=history_cap,
    )
    return {
        "run_dir": run_dir,
        "config": config,
        "condition": condition,
        "include_spawn_rate": include_spawn_rate,
        "include_history": include_history,
        "history_window": history_window,
        "history_cap": history_cap,
        "suffix_dim": suffix_dim,
        "num_agents": num_agents,
        "params": params,
        "parameter_paths": parameter_paths,
        "env": env,
        "networks": networks,
        "global_state": global_state,
    }


def _rollout_batch(run, seeds, steps, suffix_mode, overrides, shuffled_suffixes=None):
    condition = run["condition"]
    env = run["env"]
    networks = run["networks"]
    params = run["params"]
    global_state = run["global_state"]
    num_agents = run["num_agents"]
    suffix_dim = run["suffix_dim"]

    if shuffled_suffixes is None:
        shape = (len(seeds), steps, num_agents, suffix_dim) if run["include_history"] else (
            len(seeds),
            steps,
            suffix_dim,
        )
        shuffled_suffixes = jnp.zeros(shape, dtype=jnp.float32)

    def one_rollout(initial_key, other_suffix):
        key, reset_key = jax.random.split(initial_key)
        observations, state = env.reset(reset_key)

        def step(carry, step_index):
            observations, state, key = carry
            true_global_state = global_state(state)
            true_suffix = (
                apply_condition(condition, true_global_state)
                if uses_suffix(condition)
                else true_global_state
            )
            policy_suffix = true_suffix
            if suffix_mode == "zeros":
                policy_suffix = jnp.zeros_like(true_suffix)
            elif suffix_mode == "shuffled":
                policy_suffix = other_suffix[step_index]
            for entry_index, entry_value in overrides:
                policy_suffix = policy_suffix.at[..., entry_index].set(entry_value)

            actions = []
            values = []
            entropies = []
            for agent_index in range(num_agents):
                image = observations[agent_index][None]
                suffix_i = (
                    policy_suffix[agent_index]
                    if run["include_history"]
                    else policy_suffix
                )
                suffix = suffix_i[None] if uses_suffix(condition) else None
                agent_observation = make_agent_obs(condition, image, suffix)
                distribution, value = networks[agent_index].apply(
                    params[agent_index],
                    agent_observation,
                )
                key, action_key = jax.random.split(key)
                actions.append(distribution.sample(seed=action_key).squeeze())
                values.append(jnp.asarray(value).squeeze())
                entropies.append(jnp.asarray(distribution.entropy()).squeeze())

            key, environment_key = jax.random.split(key)
            next_observations, next_state, reward, done, info = env.step(
                environment_key,
                state,
                actions,
            )
            original_rewards = jnp.asarray(info["original_rewards"]).reshape((num_agents,))
            reward_scale = 1 if env.shared_rewards else num_agents
            apples_eaten = original_rewards / reward_scale
            output = {
                "actions": jnp.stack(actions),
                "values": jnp.stack(values),
                "entropies": jnp.stack(entropies),
                "rewards": jnp.asarray(reward).reshape((num_agents,)),
                "apples_eaten": apples_eaten,
                "positions": state.agent_locs[:, :2],
                "done": done["__all__"],
                "true_suffix": true_suffix,
            }
            return (next_observations, next_state, key), output

        _, trajectory = jax.lax.scan(
            step,
            (observations, state, key),
            jnp.arange(steps, dtype=jnp.int32),
        )
        return trajectory

    keys = jnp.stack([jax.random.PRNGKey(1000 + seed) for seed in seeds])
    rollout = jax.jit(jax.vmap(one_rollout))
    result = rollout(keys, shuffled_suffixes)
    return jax.tree_util.tree_map(np.asarray, result)


def _discounted_returns(rewards, dones, gamma):
    returns = np.zeros_like(rewards, dtype=np.float64)
    running = np.zeros(rewards.shape[-1], dtype=np.float64)
    for step_index in range(rewards.shape[1] - 1, -1, -1):
        running = (
            rewards[:, step_index, :]
            + gamma * (1.0 - dones[:, step_index, None]) * running
        )
        returns[:, step_index, :] = running
    return returns


def summarize(run, trajectory, suffix_mode, case_name, seeds, steps, overrides):
    actions = trajectory["actions"]
    rewards = trajectory["rewards"]
    apples = trajectory["apples_eaten"]
    values = trajectory["values"]
    entropies = trajectory["entropies"]
    dones = trajectory["done"].astype(np.float64)
    positions = trajectory["positions"]
    discounted = _discounted_returns(rewards, dones, run["config"]["GAMMA"])

    rows = []
    for agent_index in range(run["num_agents"]):
        agent_actions = actions[:, :, agent_index].astype(np.int64)
        row = {
            "case": case_name,
            "condition": run["condition"],
            "suffix_mode": suffix_mode,
            "overrides": json.dumps(overrides, separators=(",", ":")),
            "rollouts": len(seeds),
            "steps": steps,
            "seed_start": seeds[0],
            "seed_end": seeds[-1],
            "agent": agent_index,
            "mean_policy_entropy": float(entropies[:, :, agent_index].mean()),
            "mean_apples_eaten": float(apples[:, :, agent_index].sum(axis=1).mean()),
            "mean_episode_return": float(rewards[:, :, agent_index].sum(axis=1).mean()),
            "mean_value": float(values[:, :, agent_index].mean()),
            "mean_discounted_return": float(discounted[:, :, agent_index].mean()),
            "mean_episode_discounted_return": float(discounted[:, 0, agent_index].mean()),
        }
        variance = float(np.var(discounted[:, :, agent_index]))
        row["explained_variance"] = (
            1.0 - float(np.var(discounted[:, :, agent_index] - values[:, :, agent_index])) / variance
            if variance > 0.0
            else float("nan")
        )
        for action in Actions:
            count = int(np.count_nonzero(agent_actions == int(action)))
            frequency = count / agent_actions.size
            row[f"action_count_{action.name}"] = count
            row[f"action_frequency_{action.name}"] = frequency
        row["clean_beam_frequency"] = row["action_frequency_zap_clean"]
        rows.append(row)

    return rows, positions, trajectory["true_suffix"]


def write_metrics_csv(path, rows):
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_position_heatmap(path, positions, env, title):
    num_agents = positions.shape[2]
    grid_rows = env.GRID_SIZE_ROW
    grid_columns = env.GRID_SIZE_COL
    heatmaps = np.zeros((num_agents, grid_rows, grid_columns), dtype=np.int64)
    for agent_index in range(num_agents):
        agent_positions = positions[:, :, agent_index, :].reshape((-1, 2))
        np.add.at(
            heatmaps[agent_index],
            (agent_positions[:, 0], agent_positions[:, 1]),
            1,
        )

    figure, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
    maximum = max(1, int(heatmaps.max()))
    image = None
    for agent_index, axis in enumerate(axes.flat):
        if agent_index >= num_agents:
            axis.axis("off")
            continue
        image = axis.imshow(
            heatmaps[agent_index],
            origin="upper",
            interpolation="nearest",
            cmap="magma",
            vmin=0,
            vmax=maximum,
        )
        axis.set_title(f"Agent {agent_index}")
        axis.set_xlabel("Column")
        axis.set_ylabel("Row")
    figure.suptitle(title)
    if image is not None:
        figure.colorbar(image, ax=axes.ravel().tolist(), label="Visits")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def print_tables(rows, run_label, case_name):
    print(f"\n=== {run_label} / {case_name} ===")
    print(
        "agent | clean_beam_freq | entropy | apples_eaten | episode_return | "
        "mean_V | mean_G | episode_G | explained_variance"
    )
    for row in rows:
        print(
            f"{row['agent']:>5} | {row['clean_beam_frequency']:.4f} | "
            f"{row['mean_policy_entropy']:.4f} | {row['mean_apples_eaten']:.3f} | "
            f"{row['mean_episode_return']:.3f} | {row['mean_value']:.4f} | "
            f"{row['mean_discounted_return']:.4f} | "
            f"{row['mean_episode_discounted_return']:.4f} | "
            f"{row['explained_variance']:.4f}"
        )
    print("action frequencies (turn_left, turn_right, left, right, up, down, stay, zap_forward, zap_clean):")
    for row in rows:
        frequencies = ", ".join(
            f"{row[f'action_frequency_{name}']:.3f}" for name in ACTION_NAMES
        )
        print(f"agent {row['agent']}: {frequencies}")


def run_case(run, run_label, case_name, suffix_mode, overrides, seeds, steps, output_root, shuffled=None):
    for index, value in overrides:
        if index < 0 or index >= run["suffix_dim"]:
            raise ValueError(
                f"suffix index {index} is outside 0..{run['suffix_dim'] - 1}"
            )
    if suffix_mode == "shuffled" and shuffled is None:
        true_result = _rollout_batch(
            run,
            seeds,
            steps,
            "true",
            (),
        )
        shuffled = np.roll(true_result["true_suffix"], shift=1, axis=0)

    result = _rollout_batch(
        run,
        seeds,
        steps,
        suffix_mode,
        overrides,
        shuffled,
    )
    rows, positions, true_suffixes = summarize(
        run,
        result,
        suffix_mode,
        case_name,
        seeds,
        steps,
        overrides,
    )
    case_dir = output_root / f"{run_label}_{case_name}"
    case_dir.mkdir(parents=True, exist_ok=False)
    metrics_path = case_dir / "agent_metrics.csv"
    heatmap_path = case_dir / "position_heatmap.png"
    write_metrics_csv(metrics_path, rows)
    write_position_heatmap(
        heatmap_path,
        positions,
        run["env"],
        f"{run_label} / {case_name} positions ({len(seeds)} rollouts)",
    )
    print_tables(rows, run_label, case_name)
    print(f"saved_metrics={metrics_path}")
    print(f"saved_position_heatmap={heatmap_path}")
    return true_suffixes


def parse_overrides(parser, raw_overrides, suffix_dim):
    overrides = []
    for raw_index, raw_value in raw_overrides:
        try:
            index = int(raw_index)
            value = float(raw_value)
        except ValueError as error:
            parser.error(f"invalid --set-entry pair: {raw_index} {raw_value}")
        if index < 0 or index >= suffix_dim:
            parser.error(f"suffix index {index} must be in 0..{suffix_dim - 1}")
        if not math.isfinite(value):
            parser.error("suffix override values must be finite")
        overrides.append((index, value))
    return tuple(overrides)


def run_pilot_suite(runs_dir, seeds, steps, output_root):
    run_map = {
        tag: load_run(find_pilot_run(runs_dir, tag, condition))
        for tag, condition in PILOT_RUNS
    }
    for run_label in ("A3plus", "A1", "A0"):
        run = run_map[run_label]
        print(
            f"run={run['run_dir']} condition={run['condition']} "
            f"suffix_dim={run['suffix_dim']} rollouts={len(seeds)} "
            f"steps={steps} seeds={seeds[0]}..{seeds[-1]}"
        )

    a3_run = run_map["A3plus"]
    true_suffixes = run_case(
        a3_run,
        "A3plus",
        "true",
        "true",
        (),
        seeds,
        steps,
        output_root,
    )
    run_case(
        a3_run,
        "A3plus",
        "zeros",
        "zeros",
        (),
        seeds,
        steps,
        output_root,
    )
    run_case(
        a3_run,
        "A3plus",
        "shuffled",
        "shuffled",
        (),
        seeds,
        steps,
        output_root,
        shuffled=np.roll(true_suffixes, shift=1, axis=0),
    )
    run_case(
        a3_run,
        "A3plus",
        "clean_river",
        "true",
        ((0, 0.0), (3, 1.0)),
        seeds,
        steps,
        output_root,
    )
    run_case(
        a3_run,
        "A3plus",
        "dead_river",
        "true",
        ((0, 0.5), (3, 0.0)),
        seeds,
        steps,
        output_root,
    )
    for run_label in ("A1", "A0"):
        run_case(
            run_map[run_label],
            run_label,
            "true",
            "true",
            (),
            seeds,
            steps,
            output_root,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", nargs="?", type=Path)
    parser.add_argument(
        "--pilot-suite",
        action="store_true",
        help="inspect A3plus suffix modes and A0/A1 true-suffix baselines",
    )
    parser.add_argument("--suffix", choices=("true", "zeros", "shuffled"), default="true")
    parser.add_argument(
        "--set-entry",
        nargs=2,
        action="append",
        default=[],
        metavar=("INDEX", "VALUE"),
    )
    parser.add_argument("--rollouts", type=int, default=20)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed-start", type=int, default=0)
    args = parser.parse_args()

    if args.rollouts < 1 or args.steps < 1 or args.seed_start < 0:
        parser.error("--rollouts and --steps must be positive; --seed-start must be non-negative")
    if jax.default_backend() != "cpu" and os.environ.get("JAX_PLATFORMS", "").lower() == "cpu":
        raise RuntimeError(f"JAX_PLATFORMS=cpu requested, but JAX selected {jax.default_backend()}")

    seeds = list(range(args.seed_start, args.seed_start + args.rollouts))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_root = INSPECT_ROOT / f"policy_inspection_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=False)
    print(f"backend={jax.default_backend()}")
    print(f"output_root={output_root}")

    runs_dir = REPO_ROOT / "results_local" / "runs"
    if args.pilot_suite:
        if args.run_folder is not None or args.set_entry or args.suffix != "true":
            parser.error("--pilot-suite cannot be combined with run_folder, --suffix, or --set-entry")
        run_pilot_suite(runs_dir, seeds, args.steps, output_root)
        return
    if args.run_folder is None:
        parser.error("provide a run_folder or use --pilot-suite")

    run = load_run(args.run_folder)
    overrides = parse_overrides(parser, args.set_entry, run["suffix_dim"])
    condition = run["condition"]
    run_label = (
        "A3plus"
        if condition == "A3" and run["include_spawn_rate"]
        else condition
    )
    if args.suffix == "shuffled":
        true_result = _rollout_batch(run, seeds, args.steps, "true", ())
        shuffled = np.roll(true_result["true_suffix"], shift=1, axis=0)
    else:
        shuffled = None
    run_case(
        run,
        run_label,
        args.suffix,
        args.suffix,
        overrides,
        seeds,
        args.steps,
        output_root,
        shuffled=shuffled,
    )


if __name__ == "__main__":
    main()
