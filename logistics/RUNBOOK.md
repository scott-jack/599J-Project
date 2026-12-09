# Runbook: how to run training

## Pinned versions

- This repo is a fork of SocialJax. Its base is upstream `cooperativex/SocialJax` main at
  `67383704d5e54fb4d49a3dbc7f50afa92ccfa6db` (2026-11-27). This is after v1.1.0, so it includes the agent-overlap fix.
  We compare our conditions to our own A0 baseline, not to the paper curves.
- Agent view: **7×7** egocentric window for Cleanup and Harvest open (upstream default is 11×11). Set in
  `algorithms/IPPO/config/ippo_cnn_{cleanup,harvest_open}.yaml`. Override per run with `ENV_KWARGS.obs_size=N` (use an odd N).
  `run_meta.json` records the value as `obs_size`.
- Cleanup start pollution: env option `initial_dirt_fraction` (599J addition in `socialjax/environments/cleanup/clean_up.py`).
  `null` (default) keeps the upstream map, 0.47 pollution at reset, above the 0.4 apple-growth threshold.
  A number makes that fraction of cells dirty at random at each reset. Rewards are not changed. Example: `ENV_KWARGS.initial_dirt_fraction=0.2`.
- Python 3.10, JAX 0.6.2 (CUDA 12 wheels), dependency pins in `requirements.txt`.

## Colab (default)

Open `notebooks/colab_runner.ipynb` in Colab (File → Open notebook → GitHub → `scott-jack/599J-Project`).
Select an A100 runtime. Run the cells in order. Outputs go to `/content/drive/MyDrive/599j/runs/`.
Colab only clones what is pushed to GitHub. Push your branch first and set `BRANCH` in cell 1.

## Any Linux GPU machine (RunPod, lab server)

```bash
git clone https://github.com/scott-jack/599J-Project.git && cd 599J-Project
bash scripts/setup_env.sh .venv cuda
.venv/bin/python scripts/launch.py --env cleanup --seed 0 --smoke --out-root ~/599j
```

Use `tmux` for long runs. For several jobs on one GPU, add `--mem-fraction 0.2` to each.

## Local Mac (CPU, pipeline checks only)

```bash
bash scripts/setup_env.sh .venv cpu
.venv/bin/python scripts/launch.py --env cleanup --seed 0 --smoke
```

The smoke budget with 7 agents is slow on CPU (about 35 minutes on an M-series MacBook). Use it to check that code runs, not for timing.

## What every run writes

`<out-root>/runs/<UTC time>_<env>_<condition>_s<seed>[_smoke][_tag]_<host>/`

| File | Content |
| --- | --- |
| `run_meta.json` | git commit + dirty flag, upstream commit, condition, seed, full command, GPU, JAX version, exit code, wall time |
| `train.log` | full stdout/stderr |
| `metrics.jsonl` | one line of training metrics per PPO update (returns, cleaning, losses). Written even when W&B is off |
| `hydra/.hydra/config.yaml` | resolved config (all hyperparameters) |
| `checkpoints/` | trained params (`.pkl`) |
| `evaluation/<env>/*.gif` | one rendered episode from the final policy |

Run directory names include time and host, so teammates can write to the same Drive folder in parallel without clashes.

## Project runs: Cleanup with the suffix (conditions in `suffix/conditions.py`)

All project conditions run through one entry point, so they share one code path:
`--env cleanup_suffix` (`algorithms/IPPO/ippo_cnn_cleanup_suffix.py`, config `ippo_cnn_cleanup_suffix.yaml`).

```bash
python scripts/launch.py --env cleanup_suffix --condition A3 --seed 0 --no-gif --out-root ~/599j
```

- Defaults in the config: N=7 agents, separate networks per agent, individual reward, 7×7 view,
  start pollution 0.3 (`initial_dirt_fraction`), stock 1e8 timesteps.
- `--condition` (full descriptions in the `suffix/conditions.py` docstring):
  - A0 = stock network, no suffix. A1 = suffix zeros except time. A3 = true global state.
  - A3-t = A3 with time fixed at 0. A5a = A3-t plus a per-episode "designated cleaner" bit.
  - `-noinv` variants (A3-t-noinv, A3-noinv, A0-noinv) zero the apple-count observation channels 15-17.
    A3-t-hunger = A3-t-noinv plus recent-apples / recent-cleaning suffix inputs.
  The suffix is `[pollution, apples, agents_at_river, time]`, defined in `suffix/global_state.py`.
- Rewards: 7 per apple (1 x num_agents, upstream env code). `collective_return` x 1000 = reward per episode.
- `--no-gif` skips the end-of-run GIF. With 7 agents it takes about 8 minutes. Render GIFs later from checkpoints.
- Extra metrics in `metrics.jsonl` (every condition): `collective_return`, `clean_actions_per_agent`, `value_ev`,
  `gs_<name>` (global state, mean over the rollout), `pollution_bin_0..9` and `apples_bin_0..9`
  (mean per tenth of the episode), `frac_steps_polluted`, `return_agent_<k>`, `effective_clean_shots_per_agent`
  (clean beam fired with dirt in it), `clean_shots_bin_0..9`. Per-agent metrics are means over agents.
- Unit tests: `python -m pytest tests/test_suffix.py` (needs `pytest`, not in requirements).

## Plotting without W&B

```bash
python scripts/plot_metrics.py <run_dir> [<run_dir> ...]            # writes <first run_dir>/curves.png
python scripts/plot_metrics.py <run_dir> --list                      # show metric names
python scripts/plot_metrics.py <run_dir> --keys returned_episode_returns cleaned_water
```

## Rules (from HANDOFF)

- `scripts/launch.py` always passes `reward=individual`. Do not override it.
- Commit before a real run. `run_meta.json` records `git_dirty: true` if tracked files had uncommitted changes.
- W&B (optional; metrics.jsonl is the source of truth): project `599j-shared-state`. Key from the `WANDB_API_KEY` env var or a Colab secret. Never in code.
