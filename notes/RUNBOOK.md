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

## Project runs: Cleanup with the suffix (conditions A0, A1, AZ, A3, A3I, A3R, A3Rs, A3T, A3C, A3o*)

All project conditions run through one entry point, so they share one code path:
`--env cleanup_suffix` (`algorithms/IPPO/ippo_cnn_cleanup_suffix.py`, config `ippo_cnn_cleanup_suffix.yaml`).

```bash
python scripts/launch.py --env cleanup_suffix --condition A3 --seed 0 --no-gif --out-root ~/599j
```

- Defaults in the config: N=7 agents, separate networks per agent, individual reward, 7×7 view,
  start pollution 0.3 (`initial_dirt_fraction`), stock 1e8 timesteps.
- `--condition`: A0 = stock network, no suffix. A1 = suffix zeros except time. AZ = suffix all zeros (time too).
  A3 = true global state. The suffix is `[pollution, apples, agents_at_river, time]`, defined in `suffix/global_state.py`.
- Identity / reputation conditions (A3 suffix plus extra image planes; env options in `clean_up.py`, set by
  `suffix.conditions.condition_env_kwargs`, so they are not in the Hydra config, only implied by `CONDITION`):
  A3I = one plane per agent ID. A3R = identity + 2 planes with each visible agent's cleaning EMA and eating EMA
  (decay 0.99 per step, zero at reset) on its cell. A3Rs = A3R with reputations shown on a randomly permuted body
  (new permutation each episode; control).
- Incentive-information conditions (plan `notes/plans/2026-12-04_incentive_information.md`):
  A3T = suffix + `clean_gap`, `growth` (distance to the apple threshold). A3V = the visible window grows with the
  agent's own cleaning EMA (5×5 up to `obs_size`; run with `ENV_KWARGS.obs_size=9`). A3Vs = control (window follows
  another agent's cleaning). A3C = 2 of 7 agents told "clean now", rotating every 100 steps. A3CV = A3C + A3V.
  A3V / A3Vs / A3CV are dropped from the plan (an orchestrator cannot widen a robot's sensors) but still run.
- **A3 is an all-knowing orchestrator**: its suffix comes from the true global state. Observed-only conditions
  (plan `notes/plans/2026-12-04_observed_orchestrator.md`, queue `experiments/exploratory/queue_observed_orchestrator.sh`)
  build everything from what the agents saw: the env keeps an orchestrator memory (`seen_item`, `seen_t`: the
  union of the agents' views, last-seen contents per cell; cells seen in the last 50 steps count as current).
  A3o = suffix `[o_pollution, o_apples, agents_at_river, time, o_river_cov, o_orchard_cov]`. A3oP = + apple pointer
  (4 planes: access, has_target, egocentric offset to the nearest recently seen apple). A3oPg = pointer only while
  the agent's own cleaning EMA ≥ 0.1. A3oPgs = access set by another agent's cleaning (control). A3oC = + roles.
  A3oT = + `o_clean_gap`, `o_growth`.
- Random start pollution (any condition): `-- ENV_KWARGS.initial_dirt_fraction=null "ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6]"`.
  The dirt-cell count is drawn uniformly per reset.
- Longer horizon: `-- GAMMA=0.999` (GAE_LAMBDA stays 0.95).
- A zap does not remove an agent: a hit agent respawns at a free spawn cell on the next step. No reward change.
- `--no-gif` skips the end-of-run GIF. With 7 agents it takes about 8 minutes. Render GIFs later from checkpoints.
- Extra metrics in `metrics.jsonl` (every condition): `collective_return`, `clean_actions_per_agent`, `value_ev`,
  `gs_<name>` (global state, mean over the rollout), `pollution_bin_0..9` and `apples_bin_0..9`
  (mean per tenth of the episode), `frac_steps_polluted`, `return_agent_<k>`. Per-agent metrics are means over agents.
  Also: `clean_hits_per_agent` (dirt cells cleaned), `zap_actions_per_agent`, `zap_hits_per_episode`,
  `zap_hit_low_rep_share` (hits on agents below the median true cleaning EMA / hits below + above, ties excluded),
  `zap_hit_river_share`, `equality` (1 − Gini of agent returns), `start_pollution`, `pointer_access_rate`
  (share of agent-steps with own cleaning EMA ≥ 0.1, logged for every condition), `o_pollution_abs_err`,
  `gs_o_*` (observed-only estimates).
  **`zap_hit_low_rep_share` is not 0.5 under indiscriminate zapping** (untrained policies give about 0.56–0.60,
  because the cleaning EMA correlates with position). Compare A3R with its controls (A3Rs, A3I), not with 0.5.
- Diagnostics from checkpoints: `PYTHONPATH=. python scripts/diag_rollout.py <run_dir> [...] [--ablations]`
  (reads condition and env settings from the run's Hydra config).
- Unit tests: `python -m pytest tests` (needs `pytest`, not in requirements).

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
