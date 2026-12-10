# RunPod notes (for the next agent or teammate)

Last update: 2026-12-04 (US Pacific). Written for agents. Read `HANDOFF.md` first: hard rule 1 (no spending
without Andrew's approval, state the cost estimate first) applies to every pod.

## Status

- 2026-12-05 pod (1x RTX 4090): A3-t-noinv seeds 0-2 at 1e8 and N = 3 runs. All outputs on the laptop:
  `results_local/runpod_2026-12-05/` (94 files, checked by checksum). Summary: `notes/results/2026-12-05_A3t_noinv_seeds_N3/`.
- 2026-12-06 pod (1x RTX 3090, $0.51/h, ~45 min per N = 7 run at 1e8): 13 control and seed runs overnight. All outputs on
  the laptop: `results_local/runpod_2026-12-06/` (182 files, checked by checksum). Summary: `notes/results/2026-12-06_seeds_0-5/`.
- 2026-12-04 pod (`pdc3musonhigwk`, 1x RTX 4090): all work done, Andrew terminates it from the dashboard. Uptime about
  9.5 h (21:00-06:30 UTC). All outputs are on the laptop: `results_local/runpod_2026-12-04/` (104 run files, checked by
  checksum; `pod_scripts_and_logs/` has the drivers `run_*.sh`, logs, probe outputs, helper scripts).
- 2026-12-03 pod (`nhdgoiomd2q405`): terminated, outputs in `results_local/runpod_2026-12-03/`.
- 2026-12-02 pod (`kat5pe15d5349i`): terminated, outputs in `results_local/runpod_2026-12-02/`.
- Summaries and small figures are in the repo: `notes/results/` (index: `notes/results/README.md`).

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

- Write a small driver script (see `experiments/exploratory/pilot_A0_A3.sh`, the one used for the pilot), and start it in tmux:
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

## Notes from 2026-12-04

- Code that is not pushed: rsync the working tree to the pod (`rsync -az -e "ssh -p <port>" suffix algorithms scripts tests
  root@<ip>:/workspace/599J-Project/`), then run the unit tests there.
- Run scripts with `PYTHONPATH=.` from the repo root (else `ModuleNotFoundError: socialjax`).
- A Hydra key that is not in the config needs a `+` prefix: `+ENV_KWARGS.dirtSpawnProbability=0.7`.
- Run long probes/evaluations in tmux too; a plain `ssh ... python ...` can hang after the job ends.
- 5e7 steps with 7 agents: about 13 min (195 updates, 4.0 s each). 1e8: about 26 min. 1000-frame GIF: about 10 min.
- Andrew's preference: copy results off the pod once, at the end of the session, not after every run.

## Things that went wrong (avoid them)

- The stock upstream map starts at 47% pollution (above the 0.4 apple threshold), so no apples grow and the reward is 0.
  Our project config sets `initial_dirt_fraction: 0.3`.
- Runs started from Colab crashed on the inline matplotlib backend; `launch.py` now forces `MPLBACKEND=Agg`.
- Runs before commit `150e39c` (stock `cleanup` env) used one shared sampling key for all agents and identical
  network init. Do not compare them with `cleanup_suffix` runs.
