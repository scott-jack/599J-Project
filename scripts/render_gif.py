"""Render a GIF of one episode from a trained run's checkpoints (for runs trained with GIF_NUM_FRAMES=0).

  PYTHONPATH=. python scripts/render_gif.py <run_dir> [<run_dir> ...] [--frames 1000] [--initial-dirt-fraction 0.4]

Uses the run's own env settings and condition (same loader as scripts/diag_rollout.py) and the same
rendering as training (ippo_cnn_cleanup_suffix.evaluate). Writes <run_dir>/evaluation/cleanup/*.gif.
CPU is fine: a 1000-frame episode takes a few minutes.
"""
import argparse
import os
import sys

from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from diag_rollout import load_run  # noqa: E402
from algorithms.IPPO.ippo_cnn_cleanup_suffix import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--initial-dirt-fraction", type=float, default=None,
                    help="fixed start pollution instead of the run's own (e.g. 0.4)")
    args = ap.parse_args()
    for run_dir in args.run_dirs:
        run_dir = os.path.abspath(run_dir)
        cfg = OmegaConf.to_container(OmegaConf.load(os.path.join(run_dir, "hydra", ".hydra", "config.yaml")))
        cond, env, params = load_run(run_dir, args.initial_dirt_fraction)
        config = {"CONDITION": cond, "GIF_NUM_FRAMES": args.frames, "SEED": cfg.get("SEED", 0),
                  "ACTIVATION": cfg.get("ACTIVATION", "relu")}
        cwd = os.getcwd()
        os.chdir(run_dir)  # evaluate() writes to ./evaluation/cleanup
        try:
            evaluate(params, env, os.path.join(run_dir, "checkpoints", "individual", "x.pkl"), config)
        finally:
            os.chdir(cwd)
        print("GIF written under", os.path.join(run_dir, "evaluation", "cleanup"))


if __name__ == "__main__":
    main()
