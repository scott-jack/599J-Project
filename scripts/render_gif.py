#!/usr/bin/env python3
"""Render a saved Cleanup suffix run using its training-time evaluator."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
from PIL import Image

import socialjax
from algorithms.IPPO.ippo_cnn_cleanup_suffix import evaluate
from algorithms.utils import load_params
from suffix.conditions import check_condition
from suffix.global_state import SUFFIX_DIM


def _agent_index(path):
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as error:
        raise ValueError(f"unexpected per-agent parameter filename: {path}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path, help="finished training run directory")
    parser.add_argument("--frames", type=int, default=1000, help="number of evaluation steps")
    parser.add_argument("--output", type=Path, help="GIF output path")
    parser.add_argument("--seed", type=int, default=0, help="evaluation RNG seed")
    args = parser.parse_args()

    if args.frames < 1:
        parser.error("--frames must be at least 1")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    run_dir = args.run_folder.expanduser().resolve()
    if not run_dir.is_dir():
        parser.error(f"run folder does not exist: {run_dir}")

    config_path = run_dir / "resolved_config.json"
    if not config_path.is_file():
        parser.error(f"missing resolved config: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if not isinstance(config, dict):
        parser.error(f"expected a JSON object in {config_path}")

    env_kwargs = config["ENV_KWARGS"]
    condition = config.get("CONDITION", "A0")
    include_history = config.get("suffix_include_history", False)
    history_window = int(config.get("history_window", 50))
    history_cap = float(config.get("history_cap", 10.0))
    check_condition(condition, include_history=include_history)
    include_spawn_rate = config.get(
        "suffix_include_spawn_rate",
        config.get("SUFFIX_INCLUDE_SPAWN_RATE", False),
    )
    suffix_dim = SUFFIX_DIM + (2 if include_history else int(include_spawn_rate))
    config["GIF_NUM_FRAMES"] = args.frames

    backend = jax.default_backend()
    if os.environ.get("JAX_PLATFORMS", "").lower() == "cpu" and backend != "cpu":
        raise RuntimeError(f"JAX_PLATFORMS=cpu requested, but JAX selected {backend}")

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

    output_path = args.output.expanduser() if args.output else run_dir / "evaluation" / "rollout.gif"
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing GIF: {output_path}")

    env_kwargs = dict(env_kwargs)
    env_kwargs.update(
        suffix_include_history=include_history,
        history_window=history_window,
    )
    env = socialjax.make(config["ENV_NAME"], **env_kwargs)
    original_prng_key = jax.random.PRNGKey

    def seeded_prng_key(trainer_seed):
        if trainer_seed != 0:
            raise RuntimeError(f"expected the evaluator's fixed seed 0, got {trainer_seed}")
        return original_prng_key(args.seed)

    with tempfile.TemporaryDirectory(prefix="cleanup-render-") as temporary_dir:
        original_cwd = Path.cwd()
        try:
            os.chdir(temporary_dir)
            # The existing evaluator fixes the reset key and suffix constructor; adapt only those inputs.
            with patch.object(jax.random, "PRNGKey", new=seeded_prng_key):
                evaluate(params, env, str(parameter_paths[-1]), config)
        finally:
            os.chdir(original_cwd)

        generated_gif = (
            Path(temporary_dir)
            / "evaluation"
            / "cleanup"
            / f"{num_agents}-agents_{condition}_seed-{config['SEED']}_frames-{args.frames}.gif"
        )
        if not generated_gif.is_file():
            raise FileNotFoundError(f"evaluator did not create its GIF: {generated_gif}")
        with Image.open(generated_gif) as image:
            frames_rendered = image.n_frames

        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(generated_gif), str(output_path))

    print(f"backend={backend}")
    print(f"suffix_dim={suffix_dim}")
    print(f"condition={condition}")
    print(f"frames_rendered={frames_rendered}")
    print(f"output_path={output_path}")


if __name__ == "__main__":
    main()
