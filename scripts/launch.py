#!/usr/bin/env python
"""Launch one training run in its own run directory, with reproducibility metadata.

Wraps the stock entry point `algorithms/train.py`. It does not change training.

What it does:
  1. Makes a unique run directory: <out_root>/runs/<UTC time>_<env>_<condition>_s<seed>_<host>/
  2. Writes run_meta.json: git commit, dirty flag, upstream SocialJax commit,
     full command, condition ID, seed, GPU, JAX version, wall time.
  3. Runs `python scripts/train_logged.py ...` (stock algorithms/train.py plus a
     metrics.jsonl writer, see that file) with the run directory as the working
     directory. All relative outputs of the stock code (checkpoints/, evaluation/,
     outputs/ from Hydra, wandb/) therefore land in the run directory.
  4. Tees stdout/stderr to <run_dir>/train.log.

Training curves: <run_dir>/metrics.jsonl (one line per PPO update). Plot with scripts/plot_metrics.py.
Hydra also saves the resolved config to <run_dir>/outputs/<date>/<time>/.hydra/config.yaml.

Examples:
  python scripts/launch.py --env cleanup --seed 0 --smoke
  python scripts/launch.py --env harvest_open --seed 0 --out-root /content/drive/MyDrive/599j \
      -- TOTAL_TIMESTEPS=5e6 ENV_KWARGS.num_agents=2

Everything after `--` is passed to Hydra unchanged.
"""
import argparse
import datetime as dt
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Upstream SocialJax commit this fork is based on (cooperativex/SocialJax main, 2026-11-27).
UPSTREAM_SOCIALJAX_COMMIT = "67383704d5e54fb4d49a3dbc7f50afa92ccfa6db"

WANDB_PROJECT = "599j-shared-state"

# Tiny budget that exercises the full pipeline (train -> save -> eval GIF).
# NUM_UPDATES = TOTAL_TIMESTEPS // NUM_STEPS // NUM_ENVS = 2.
# MINIBATCH_SIZE = NUM_ACTORS * NUM_STEPS // NUM_MINIBATCHES must be an integer.
SMOKE_OVERRIDES = [
    "NUM_ENVS=4",
    "NUM_STEPS=1000",
    "TOTAL_TIMESTEPS=8000",
    "NUM_MINIBATCHES=4",
    "GIF_NUM_FRAMES=20",
]


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    except Exception:
        return None


def _obs_size(algo, env, overrides):
    """View window size: last CLI override wins, else the value in the algo/env YAML."""
    for o in reversed(overrides):
        if o.lstrip("+").startswith("ENV_KWARGS.obs_size="):
            return int(o.split("=", 1)[1])
    cfg = REPO / "algorithms" / algo / "config" / f"{algo.lower()}_cnn_{env}.yaml"
    try:
        m = re.search(r'"?obs_size"?\s*:\s*(\d+)', cfg.read_text())
        return int(m.group(1)) if m else None  # None = env constructor default
    except OSError:
        return None


def _gpu_name():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="env stem: cleanup | harvest_open | ...")
    ap.add_argument("--algo", default="IPPO")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--condition", default="A0",
                    help="A0 | A1 | AZ | A3 | A3I | A3R | A3Rs | A3T | A3V | A3Vs | A3C | A3CV | A3o | A3oP | A3oPg | A3oPgs | A3oC | A3oT | A3oG | A3oF | OLg | OLs | A3-t | A2 | A2-t | A0R | A0Rs | A3-tR | A3-tRs (see suffix/conditions.py; OLg / OLs need --env cleanup_rnn_suffix, LSTM agents; Harvest via --env harvest_suffix: A0 | A3o | A3oF). With --env cleanup_suffix it selects the suffix (passed as CONDITION). "
                         "Stock envs (e.g. cleanup) run only A0.")
    ap.add_argument("--reward", default="individual", choices=["individual", "common"],
                    help="Always 'individual' for this project (HANDOFF hard rule 4).")
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT", str(REPO / "results_local")),
                    help="Where run directories go. On Colab: /content/drive/MyDrive/599j")
    ap.add_argument("--tag", default="", help="free-text label added to the run dir name")
    ap.add_argument("--smoke", action="store_true", help="tiny budget pipeline test")
    ap.add_argument("--no-gif", action="store_true",
                    help="skip the end-of-run evaluation GIF (GIF_NUM_FRAMES=0). It takes minutes with 7 agents.")
    ap.add_argument("--wandb", default=os.environ.get("WANDB_MODE", "disabled"),
                    choices=["disabled", "online", "offline"])
    ap.add_argument("--mem-fraction", type=float, default=None,
                    help="sets XLA_PYTHON_CLIENT_MEM_FRACTION, e.g. 0.2 to run several jobs on one GPU")
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs training")
    args, hydra_overrides = ap.parse_known_args()
    hydra_overrides = [o for o in hydra_overrides if o != "--"]

    if args.reward != "individual":
        print("WARNING: reward != individual. This is NOT a valid run for this project.", file=sys.stderr)
    suffix_env = args.env.endswith("_suffix")
    if args.condition != "A0" and not suffix_env:
        sys.exit(f"Condition {args.condition} needs a suffix env (e.g. --env cleanup_suffix). Stock envs run only A0.")

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    host = socket.gethostname().split(".")[0][:12]
    name = f"{stamp}_{args.env}_{args.condition}_s{args.seed}"
    if args.smoke:
        name += "_smoke"
    if args.tag:
        name += f"_{args.tag}"
    run_dir = Path(args.out_root).expanduser().resolve() / "runs" / f"{name}_{host}"
    run_dir.mkdir(parents=True, exist_ok=False)

    overrides = [
        f"reward={args.reward}",
        f"SEED={args.seed}",
        f"WANDB_MODE={args.wandb}",
        f"PROJECT={WANDB_PROJECT}",
        f"ENTITY={os.environ['WANDB_ENTITY']}" if os.environ.get("WANDB_ENTITY") else "ENTITY=null",
        f"hydra.run.dir={run_dir}/hydra",
    ]
    if suffix_env:
        overrides.append(f"CONDITION={args.condition}")
    if args.smoke:
        overrides += SMOKE_OVERRIDES
    if args.no_gif:
        overrides.append("GIF_NUM_FRAMES=0")
    overrides += hydra_overrides  # user overrides win (last one applies)

    cmd = [args.python, str(REPO / "scripts" / "train_logged.py"), "--algo", args.algo, "--env", args.env, *overrides]

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    env["WANDB_DIR"] = str(run_dir)
    # Headless plotting. Colab exports MPLBACKEND=module://matplotlib_inline..., which the venv cannot load.
    env["MPLBACKEND"] = "Agg"
    if args.mem_fraction is not None:
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(args.mem_fraction)
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"

    git_status = _git("status", "--porcelain", "--untracked-files=no")
    meta = {
        "run_dir": str(run_dir),
        "condition": args.condition,
        "env": args.env,
        "algo": args.algo,
        "seed": args.seed,
        "obs_size": _obs_size(args.algo, args.env, overrides),
        "reward": args.reward,
        "smoke": args.smoke,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git_status),
        "git_dirty_files": git_status.splitlines() if git_status else [],
        "upstream_socialjax_commit": UPSTREAM_SOCIALJAX_COMMIT,
        "command": shlex.join(cmd),
        "hydra_overrides": overrides,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "gpu": _gpu_name(),
        "xla_mem_fraction": env.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "start_utc": stamp,
    }
    try:
        meta["jax_version"] = subprocess.check_output(
            [args.python, "-c", "import jax; print(jax.__version__, jax.default_backend())"], text=True, env=env
        ).strip()
    except Exception as e:
        meta["jax_version"] = f"unknown ({e})"

    meta_path = run_dir / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    if meta["git_dirty"]:
        print("WARNING: tracked files have uncommitted changes. See run_meta.json.", file=sys.stderr)
    print(f"[launch] run dir: {run_dir}")
    print(f"[launch] cmd: {meta['command']}", flush=True)

    t0 = time.time()
    with open(run_dir / "train.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=run_dir, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        rc = proc.wait()
    wall = time.time() - t0

    meta.update({"return_code": rc, "wall_seconds": round(wall, 1)})
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[launch] exit code {rc}, wall time {wall:.1f}s (includes JIT compile and the final eval GIF)")
    sys.exit(rc)


if __name__ == "__main__":
    main()
