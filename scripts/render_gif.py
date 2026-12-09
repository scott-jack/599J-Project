"""Render the evaluation GIF for a finished cleanup_suffix run from its saved checkpoints.

Run from the repo root:
  PYTHONPATH=. python scripts/render_gif.py <run_dir> [--frames 250]
Writes <run_dir>/evaluation/cleanup/7-agents_<cond>_seed-<s>_frames-<F>.gif (same function as end-of-training).
"""
import argparse
import os

import yaml

import socialjax
from algorithms.utils.io_utils import load_params
from algorithms.IPPO.ippo_cnn_cleanup_suffix import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--frames", type=int, default=250)
args = ap.parse_args()

run_dir = os.path.abspath(args.run_dir)
config = yaml.safe_load(open(os.path.join(run_dir, "hydra", ".hydra", "config.yaml")))
config["GIF_NUM_FRAMES"] = args.frames
n = config["ENV_KWARGS"]["num_agents"]
ckpt = os.path.join(run_dir, "checkpoints", "individual",
                    f"{config['ENV_NAME']}_seed{config['SEED']}_reward_{config['REWARD']}_{{i}}.pkl")
params = [load_params(ckpt.format(i=i)) for i in range(n)]
env = socialjax.make(config["ENV_NAME"], **config["ENV_KWARGS"])
os.chdir(run_dir)  # evaluate() writes to ./evaluation/cleanup/
evaluate(params, env, ckpt.format(i=n - 1), config)
print("done")
