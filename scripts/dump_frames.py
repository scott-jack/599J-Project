"""Dump a few episodes of grid frames from a trained run, for the environment figure (paper Fig. 0).

  PYTHONPATH=. python scripts/dump_frames.py <run_dir> [--episodes 4] [--out eval/frames.npz]

Saves the grid after every step [E, T, H, W], agent locations [E, T, N, 3] (row, col, direction),
actions [E, T, N], per-step river pollution [E, T], and the Items codes, so a figure can be drawn without JAX.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402
from socialjax.environments.cleanup.clean_up import Actions, Items  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--out", default="eval/frames.npz")
    args = ap.parse_args()
    cond, env, params = load_run(args.run_dir)
    o = rollout(cond, env, params, args.episodes, frames=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(
        args.out, grid=o["grid"].astype(np.int16), locs=o["locs"].astype(np.int16), acts=o["acts"].astype(np.int8),
        pollution=o["pollution"].astype(np.float32), clean_agent=o["clean_agent"].astype(np.int16),
        items=np.array([f"{i.name}={int(i)}" for i in Items]),
        actions=np.array([f"{a.name}={int(a)}" for a in Actions]),
        first_agent_code=len(Items), condition=cond, run=os.path.basename(os.path.normpath(args.run_dir)))
    print("FRAMES wrote", args.out, o["grid"].shape)


if __name__ == "__main__":
    main()
