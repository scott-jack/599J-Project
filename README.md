# Community Governance for Selfish Learners

Code for the CSE 599J (University of Washington, Autumn 2026) project paper
*Community Governance for Selfish Learners* by Zitong Andrew Chen, Jack Scott and Caleb Hsu.

We train independent PPO agents in the SocialJax **Cleanup** environment, each rewarded only for the apples it
eats, and change only what the agents are shown:

- **Shared state** (paper arm A3): three numbers about the commons (river pollution, apple level, share of agents
  at the river), appended to every agent's CNN embedding.
- **Reputation** (A0+Rep, A3+Rep): image planes with every visible agent's identity and its recent cleaning and
  eating (exponential moving averages, decay 0.99).

With the shared state, seven selfish agents keep the river clean in 6 of 6 seeds through a one-volunteer division
of labour; without it, or with reputation alone, the commons collapses.

This repository is a fork of [SocialJax](https://github.com/cooperativex/SocialJax) (base commit
`67383704`, 2026-11-27). The upstream README is kept at [docs/SOCIALJAX_README.md](docs/SOCIALJAX_README.md).

---

## Repository layout

| Path | Content |
| --- | --- |
| [`socialjax/environments/cleanup/clean_up.py`](socialjax/environments/cleanup/clean_up.py) | Cleanup env. Our additions (marked `599J`): random start pollution, hidden apple counter, reputation planes, extra logging |
| [`suffix/`](suffix/) | The shared-state "suffix": global-state features ([`global_state.py`](suffix/global_state.py)), condition definitions ([`conditions.py`](suffix/conditions.py)), suffix network ([`network.py`](suffix/network.py)) |
| [`algorithms/IPPO/ippo_cnn_cleanup_suffix.py`](algorithms/IPPO/ippo_cnn_cleanup_suffix.py) | IPPO trainer used for **every** run in the paper; config [`ippo_cnn_cleanup_suffix.yaml`](algorithms/IPPO/config/ippo_cnn_cleanup_suffix.yaml) |
| [`scripts/`](scripts/) | Launcher, evaluation and analysis scripts, figure and table generators |
| [`experiments/`](experiments/) | The run queues that produced the paper's runs, plus [`paper_analysis.sh`](experiments/paper_analysis.sh) for the post-hoc analyses |
| [`experiments/exploratory/`](experiments/exploratory/) | Queues for exploratory conditions that are **not** in the paper |
| [`paper/`](paper/) | Generated figures (`figures/`), LaTeX tables (`tables/`), and an early results-section draft (`results.tex`) |
| [`tests/`](tests/) | Unit tests (`python -m pytest tests`) |
| [`notes/`](notes/) | Research log: plans, dated result write-ups, runbooks. Read [`notes/README.md`](notes/README.md) |
| everything else | Upstream SocialJax (other environments and algorithms), unchanged |

## Paper arm ↔ code condition

All runs hide the agents' own apple counter (`ENV_KWARGS.remove_apple_counter=true`, "noinv" in run names).

| Paper | `--condition` | Extra overrides | What the agent gets |
| --- | --- | --- | --- |
| A0 (not shown) | `A0` | | stock observation |
| A3 (shown the state) | `A3-t` | | + suffix `[pollution, apples, agents_at_river]` |
| A0+Rep | `A0R` | | + identity planes + 2 reputation planes |
| A0+SRep (Table D.1) | `A0Rs` | | as A0R, reputations shown on a random permutation of agents |
| A3+Rep | `A3-tR` | | suffix + reputation |
| A3+SRep | `A3-tRs` | | suffix + shuffled reputation |
| Shared group reward | `A0` | `--reward common` | stock observation, every agent paid the group's apples |

The env options a condition switches on are set in `suffix.conditions.condition_env_kwargs`, not in the Hydra
config. `suffix/conditions.py` also defines many exploratory conditions (A1, AZ, A2, A3, A3o\*, OL\*, ...) that are
not in the paper.

## Setup

Python 3.10, JAX 0.6.2. The script uses [uv](https://docs.astral.sh/uv/) and installs the pinned versions in
`requirements.txt`.

```bash
git clone https://github.com/scott-jack/599J-Project.git && cd 599J-Project
bash scripts/setup_env.sh .venv cuda     # Linux + NVIDIA GPU
bash scripts/setup_env.sh .venv cpu      # Mac / CPU: pipeline checks only
```

Check the install with a smoke run (8,000 steps and a 20-frame GIF, seven agents; about 2.5 minutes on an M-series
MacBook CPU) and the unit tests:

```bash
.venv/bin/python scripts/launch.py --env cleanup_suffix --condition A3-t --seed 0 --smoke -- ENV_KWARGS.remove_apple_counter=true
.venv/bin/python -m pip install pytest && .venv/bin/python -m pytest tests
```

## 1. Train

Every run goes through [`scripts/launch.py`](scripts/launch.py). It always uses individual reward unless `--reward common`
is passed, and writes `<out-root>/runs/<UTC time>_cleanup_suffix_<condition>_s<seed>_<tag>_<host>/` with
`run_meta.json` (git commit, full command, GPU, JAX version), `metrics.jsonl` (one line per PPO update),
`hydra/.hydra/config.yaml` (all hyperparameters), `train.log` and `checkpoints/`.

One run of the main setting (seven agents, start pollution drawn from U[0.40, 0.50] at every reset, 7×7 view,
γ = 0.99, 1e8 steps; hyperparameters as in Table A.1):

```bash
.venv/bin/python scripts/launch.py --env cleanup_suffix --condition A3-t --seed 0 --reward individual \
  --out-root ~/599j --tag noinv_v7_r4050_1e8 -- \
  GAMMA=0.99 TOTAL_TIMESTEPS=1e8 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=7 ENV_KWARGS.obs_size=7 \
  ENV_KWARGS.initial_dirt_fraction=null "ENV_KWARGS.initial_dirt_fraction_range=[0.4,0.5]" \
  ENV_KWARGS.remove_apple_counter=true
```

### The paper's runs

We ran the queues below on RunPod (1× RTX 4090 or 3090 per pod, three pods in parallel, `NLANES=3 LANE=k` on pod
k = 0, 1, 2). A seven-agent 1e8 run takes about 35–45 minutes. Each queue trains, then evaluates its own runs
(256 episodes per run) and writes `eval/*.json`. Defaults: `REPO=/workspace/599J-Project`,
`PY=/workspace/venv/bin/python`, `OUT=/workspace/599j`; set them for another machine.

| Queue | Paper runs | Command (per pod k) |
| --- | --- | --- |
| [`experiments/queue_validation.sh`](experiments/queue_validation.sh) | A3 and A0 (6 seeds each); shared group reward (3); start U[0.25, 0.35] (3 each); two agents (3 each); alternate setting (3 each); probes on the A3 runs | `NLANES=3 LANE=k bash experiments/queue_validation.sh` |
| [`experiments/queue_reputation.sh`](experiments/queue_reputation.sh) | A0+Rep, A0+SRep, A3+Rep, A3+SRep, seeds 0–2; zap targeting | `NLANES=3 LANE=k bash experiments/queue_reputation.sh` |
| same, more seeds | A0+Rep and A3+Rep, seeds 3–5 | `SEEDS="3 4 5" ONLY="0 1 2 6 7 8" EVAL_NAME=rep2 SKIP_SMOKE=1 NLANES=3 LANE=k bash experiments/queue_reputation.sh` |
| [`experiments/queue_agents.sh`](experiments/queue_agents.sh) | Group size: A3 at N = 3, 4, 5, 10, 14 and A0 at N = 14 (3 seeds each), with false-reading rollouts | `NLANES=3 LANE=k bash experiments/queue_agents.sh` |

`queue_validation.sh` also trains runs that the paper does not report (a shuffled-suffix control A2-t, SVO and
inequity-aversion baselines, counter-visible baselines). To train only the paper's runs from it:

```bash
ONLY="0 1 2 3 4 5 6 7 8 9 10 11 27 28 29 39 40 41 42 43 44 45 46 47 48 49 50 54 55 56 57 58 59" \
  NLANES=3 LANE=k bash experiments/queue_validation.sh
```

`DRY_RUN=1` prints every run of a queue without training.

## 2. Post-hoc analyses

After the queues finish on a pod, run the analyses that are not part of the queues (social metrics, held-input
probes, false "clean" reading, transfer across start pollutions, the environment frame):

```bash
NLANES=3 LANE=k bash experiments/paper_analysis.sh
```

The table in the header of [`paper_analysis.sh`](experiments/paper_analysis.sh) lists each output and the figure or
table it feeds. During the project these analyses were run by hand with the same scripts and settings; the
script collects those commands in one place.

## 3. Collect results

Copy each pod's `runs/` and `eval/` to the laptop, one folder per lane:

```bash
bash experiments/sync_from_pod.sh <pod-ip> <ssh-port> results_local/validation_2026-12-07/lane0 599j/queue_lane0.log
```

The figure and table code reads `results_local/validation_2026-12-07/lane*/{runs,eval}` by default.

## 4. Figures and tables

These need only numpy and matplotlib (no JAX, no GPU):

```bash
python scripts/paper_figures.py --root results_local/validation_2026-12-07 --out paper/figures
python scripts/paper_tables.py  --root results_local/validation_2026-12-07 --out paper/tables
```

`--only 1 2` draws only some figures (keys in `paper_figures.py:main`).

| Paper | File | Made by |
| --- | --- | --- |
| Figure 1 (environment) | `paper/figures/fig0_environment` | `paper_figures.py` (frame from `paper_analysis.sh frames`) |
| Figure 2 (agent architecture) | – | diagram, not generated by code |
| Figure 3 (training curves) | `paper/figures/fig1_learning_curves` | `paper_figures.py`, from `metrics.jsonl` |
| Figure 4 (one agent volunteers) | `paper/figures/fig2_equilibrium` | `paper_figures.py`, from `eval/fig2/*.npz` |
| Figure 5 (social metrics) | `paper/figures/fig3_social_outcomes` | `paper_figures.py`, from `eval/social_lane*.json` |
| Figure 6 (reputation) | `paper/figures/fig5_reputation` | `paper_figures.py`, from `eval/eval_*.json`, `eval/zap_targets_*.json` |
| Figure B.1 (group size) | `paper/figures/fig6_agents` | `paper_figures.py`, from `queue_agents.sh` outputs |
| Figure B.2 (two agents) | `paper/figures/figS1_two_agents` | `paper_figures.py`, from `eval/figS_n2/*.npz` |
| Table A.1 (configuration) | – | [`ippo_base.yaml`](algorithms/IPPO/config/ippo_base.yaml) + queue overrides |
| Table B.1 (false "clean" reading) | `paper/tables/false_reading.tex` | `paper_tables.py` |
| Table C.1 (healthy-start settings) | `paper/tables/settings_tried.tex` | written by hand; sources in the file's header comment |
| Table D.1 (every condition) | `paper/tables/summary.tex` | `paper_tables.py` |
| Table D.2 (held inputs) | `paper/tables/held_inputs.tex` | `paper_tables.py`, from `eval/suffix_ablation_lane*.json` |
| Table D.3 (transfer) | `paper/tables/transfer.tex` | `paper_tables.py`, from `eval/transfer*_lane*.json` |

`fig4_incentives`, `fig7_settings` and `role_swaps.tex` are generated but not used in the final paper.

### Releasing the evaluation data

Raw run directories (checkpoints) stay off GitHub. To put the small files the figures and tables read
(`metrics.jsonl`, configs, `eval/*.json|txt|npz`) in the repo:

```bash
python scripts/export_paper_data.py --root results_local/validation_2026-12-07 --out paper/data --dry-run   # size check
python scripts/export_paper_data.py --root results_local/validation_2026-12-07 --out paper/data
python scripts/paper_figures.py --root paper/data && python scripts/paper_tables.py --root paper/data
```

## Other useful commands

```bash
PYTHONPATH=. python scripts/eval_runs.py <run_dir> [...] --episodes 256 --compare A3-t-noinv A0-noinv  # rank-sum test
PYTHONPATH=. python scripts/diag_rollout.py <run_dir>          # per-episode diagnostics of a trained run
PYTHONPATH=. python scripts/render_gif.py <run_dir>            # GIF of one episode from a checkpoint
PYTHONPATH=. python scripts/make_videos.py <run_dir> [...]     # MP4 with a side panel of pollution, cleaning, apples
python scripts/plot_metrics.py <run_dir> [...]                 # training curves from metrics.jsonl
```

## Exploration that is not in the paper

The project tried many settings before the main one. Write-ups, figures and GIFs are in
[`notes/results/`](notes/results/) (index: [`notes/results/README.md`](notes/results/README.md)) and the plans in
[`notes/plans/`](notes/plans/). Work from other team branches is archived in
[`notes/branches/`](notes/branches/), with the commit each piece ran on. Table C.1's lower rows come from these
runs.

## Acknowledgements

Built on SocialJax (Guo et al., ICLR 2026), Apache-2.0 licence ([LICENSE](LICENSE)). Parts of the code were
written with an AI coding assistant (Claude); see the paper's AI use statement.
