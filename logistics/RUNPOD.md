# RunPod notes (for the next agent or teammate)

Last update: 2026-12-02 (US Pacific). Written for agents. Read `HANDOFF.md` first: hard rule 1 (no spending
without Andrew's approval, state the cost estimate first) applies to every pod.

## Status

- The pod used on 2026-12-02 (`kat5pe15d5349i`, 1x RTX 4090, Secure Cloud) is **terminated**. No pod is running.
- All its outputs were copied to Andrew's laptop: `results_local/runpod_2026-12-02/` (git-ignored, about 30 MB).
  - `runs/`: 8 run directories (checkpoints, metrics.jsonl, run_meta.json, train.log, GIFs).
  - `pod_scripts_and_logs/`: the shell drivers (`smoke.sh`, `timing.sh`, `n7.sh`, `pilot.sh`), their logs, and the diagnostic.
- Pilot figures and GIFs are also in the repo: `logistics/results/2026-12-02_pilot/`.

## What we used

| Item | Value |
| --- | --- |
| GPU | 1x RTX 4090 (24 GB), Secure Cloud, about $0.89/hr |
| Template | RunPod PyTorch (CUDA 12.x image). We do not use its PyTorch; JAX is installed in its own venv |
| Storage | Container disk only, **no network volume**. Terminating the pod deletes everything on it |
| Access | SSH over the public IP and the mapped port shown in the RunPod "Connect" tab (`ssh root@<ip> -p <port>`). Andrew's key is on his laptop. Do not commit IPs, keys or the RunPod API key |
| Session cost on 2026-12-02 | about 3.5 h of uptime, about $3 |

Community Cloud 4090s cost about $0.34/hr but can be interrupted or slower to get. Secure Cloud was chosen for reliability.

## Set up a new pod (about 5 min)

```bash
cd /workspace
git clone https://github.com/scott-jack/599J-Project.git && cd 599J-Project
git checkout phase0-setup            # or the branch you need; the pod only sees pushed commits
bash scripts/setup_env.sh /workspace/venv cuda   # uv + Python 3.10 + jax[cuda12] 0.6.2; ends with "backend: gpu"
apt-get install -y tmux              # if missing
```

Check: `/workspace/venv/bin/python -c "import jax; print(jax.devices())"` must show a `CudaDevice`.

## Run pattern that worked

- Write a small driver script (see `scripts/pilot_A0_A3.sh`, the one used for the pilot), and start it in tmux:
  `tmux new -d -s pilot 'bash /workspace/pilot.sh > /workspace/pilot.log 2>&1'`.
- Each driver prints one result line per run (`PILOT_RESULT cond=A3 rc=0 secs=2130`) and `ALL_DONE` at the end.
  A local agent can poll for `ALL_DONE` over SSH.
- Outputs go to `--out-root /workspace/599j` (one directory per run, see `RUNBOOK.md`).
- Copy results off the pod before it stops (HANDOFF hard rule 5):
  `rsync -a -e "ssh -p <port>" root@<ip>:/workspace/599j/runs results_local/<folder>/`. Compare file counts on both sides.

## Measured timing on the 4090 (default config: 256 envs x 1000 steps per update)

| Setup | Time per PPO update | 1e8 env steps |
| --- | --- | --- |
| Cleanup, N=2, separate networks | about 1.3 s | about 9 min |
| Cleanup, N=7, separate networks (A0 or A3) | about 4.0 s | about 26 min train, 35 min total |

- "Total" includes JIT compile (about 1–2 min) and the end-of-run 250-frame GIF (about 6–8 min with 7 agents).
  Use `--no-gif` for runs where you do not need the GIF.
- The A3 suffix adds almost no time.
- We ran one job at a time. To try several jobs on one GPU, add `--mem-fraction 0.3` to each (JAX otherwise
  takes 75% of GPU memory). We did not measure memory use or parallel throughput.

## Things that went wrong (avoid them)

- The stock upstream map starts at 47% pollution (above the 0.4 apple threshold), so no apples grow and the reward is 0.
  Our project config sets `initial_dirt_fraction: 0.3`.
- Runs started from Colab crashed on the inline matplotlib backend; `launch.py` now forces `MPLBACKEND=Agg`.
- Runs before commit `150e39c` (stock `cleanup` env) used one shared sampling key for all agents and identical
  network init. Do not compare them with `cleanup_suffix` runs.
