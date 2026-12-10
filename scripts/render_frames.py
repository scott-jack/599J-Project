"""Render saved frames (scripts/dump_frames.py) with the environment's own renderer, the one the training
GIFs use, to PNG for the environment figure.

  PYTHONPATH=. python scripts/render_frames.py <frames.npz> <episode>:<step> [...] [--out eval/frames]
"""
import argparse
import os
from types import SimpleNamespace

from PIL import Image
import jax.numpy as jnp
import numpy as np

import socialjax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("picks", nargs="+")
    ap.add_argument("--out", default="eval/frames")
    args = ap.parse_args()
    d = np.load(args.frames)
    env = socialjax.make("clean_up", num_agents=d["locs"].shape[2])
    os.makedirs(args.out, exist_ok=True)
    for pick in args.picks:
        e, t = map(int, pick.split(":"))
        state = SimpleNamespace(grid=jnp.asarray(d["grid"][e, t]), agent_locs=jnp.asarray(d["locs"][e, t]))
        img = env.render(state)
        f = os.path.join(args.out, f"frame_e{e}_t{t}.png")
        Image.fromarray(np.asarray(img, np.uint8)).save(f)
        print("RENDER wrote", f, img.shape)


if __name__ == "__main__":
    main()
