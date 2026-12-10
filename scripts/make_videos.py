"""Videos of one evaluation episode per trained run, for looking at behaviour (not used in the paper).

  PYTHONPATH=. python scripts/make_videos.py <run_dir> [...] [--out results_local/videos] [--fps 25] [--gif]

Each frame: the environment's own rendering (as in the training GIFs: rotated 180 degrees, every agent's 7x7
view lightened), plus a side panel with the step, the river's pollution against the apple growth threshold,
and each agent's running count of cleaning hits and apples eaten, in the agent's colour. Every run uses the
same random key, so all runs start from the same map. Writes <out>/<condition>_<reward>_s<seed>.mp4 (and .gif
with --gif, at half the frame rate and size).
"""
import argparse
import os
import re
import sys
from types import SimpleNamespace

import imageio.v2 as imageio
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(__file__))
from diag_rollout import load_run, rollout  # noqa: E402

THRESH = 0.4
LABELS = {("A3-t", "individual"): "Shown the state of the river and orchard (individual reward)",
          ("A0", "common"): "Shared group reward (not shown the state)",
          ("A0", "individual"): "Neither (individual reward, not shown the state)"}


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def reward_of(run_dir):
    ov = os.path.join(run_dir, "hydra", ".hydra", "overrides.yaml")
    m = re.search(r"reward=([a-z]+)", open(ov).read()) if os.path.exists(ov) else None
    return m.group(1) if m else "individual"


def panel(h, w, title, t, p, clean_cum, eat_cum, colours, F):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    y = 14
    for line in wrap(title, 30):
        d.text((14, y), line, fill=(25, 25, 25), font=F["b"])
        y += 24
    y += 6
    d.text((14, y), f"Step {t + 1} of 1000", fill=(25, 25, 25), font=F["r"])
    y += 34
    # pollution bar, 0..1, with the threshold marked
    d.text((14, y), f"River pollution {p:.2f}", fill=(25, 25, 25), font=F["r"])
    y += 26
    x0, x1, bh = 14, w - 14, 18
    d.rectangle([x0, y, x1, y + bh], outline=(120, 120, 120))
    d.rectangle([x0, y, x0 + int((x1 - x0) * min(p, 1.0)), y + bh], fill=(139, 94, 60) if p >= THRESH else (37, 125, 224))
    xt = x0 + int((x1 - x0) * THRESH)
    d.line([xt, y - 4, xt, y + bh + 4], fill=(236, 70, 71), width=3)
    d.text((xt + 4, y + bh + 4), "apples stop growing", fill=(236, 70, 71), font=F["s"])
    y += bh + 34
    d.text((14, y), "Agent       cleaned      ate", fill=(25, 25, 25), font=F["r"])
    y += 28
    for i, c in enumerate(colours):
        d.rectangle([14, y + 3, 32, y + 21], fill=tuple(c))
        d.text((40, y), f"{i + 1}", fill=(25, 25, 25), font=F["r"])
        d.text((120, y), f"{int(clean_cum[i]):>5d}", fill=(25, 25, 25), font=F["r"])
        d.text((230, y), f"{int(eat_cum[i]):>5d}", fill=(25, 25, 25), font=F["r"])
        y += 26
    return np.asarray(img)


def wrap(text, n):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", default="results_local/videos")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    F = {"b": font(20), "r": font(18), "s": font(14)}
    for run_dir in args.run_dirs:
        name = os.path.basename(os.path.normpath(run_dir))
        cond, env, params = load_run(run_dir)
        reward = reward_of(run_dir)
        seed = int(re.search(r"_s(\d)_", name).group(1))
        o = rollout(cond, env, params, 1, frames=True)
        grid, locs = o["grid"][0], o["locs"][0]
        clean_cum = np.cumsum(o["clean_agent"][0], 0)
        eat_cum = np.cumsum(o["eaten_agent"][0], 0)
        pol = o["pollution"][0]
        title = f"{LABELS.get((cond, reward), f'{cond} ({reward} reward)')}, seed {seed}"
        colours = env.PLAYER_COLOURS
        stem = os.path.join(args.out, f"{cond}_{reward}_s{seed}")
        frames = []
        for t in range(grid.shape[0]):
            img = np.asarray(env.render(SimpleNamespace(grid=jnp.asarray(grid[t]), agent_locs=jnp.asarray(locs[t]))),
                             np.uint8)
            side = panel(img.shape[0], 340, title, t, float(pol[t]), clean_cum[t], eat_cum[t], colours, F)
            frames.append(np.concatenate([img, side], 1))
        h, w = frames[0].shape[:2]
        frames = [f[: h - h % 2, : w - w % 2] for f in frames]  # even size for the H.264 encoder
        imageio.mimwrite(stem + ".mp4", frames, fps=args.fps, quality=7, macro_block_size=1)
        if args.gif:
            small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in frames[::2]]
            imageio.mimwrite(stem + ".gif", small, duration=1000 * 2 / args.fps, loop=0)
        print(f"VIDEO {stem}.mp4  cleaned {clean_cum[-1].astype(int).tolist()}  ate {eat_cum[-1].astype(int).tolist()}",
              flush=True)


if __name__ == "__main__":
    main()
