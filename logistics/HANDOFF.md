# HANDOFF: Shared-State Suffix Experiments in SocialJax (CSE 599J)

This file is for the coding agent that runs this project. Read all of it before you start.
The full research plan is in `logistics/research_plan.md`. If this file and the plan disagree, ask Andrew.

---

## 0. About the person you work for

- When you explain a decision or a result to him, use **ASD-STE100 Simplified Technical English**: short sentences, active voice, one idea per sentence. Define each RL term the first time you use it.
- Provide honest, critical feedback. If a result is weak or a plan step is a bad idea, say so directly.
- Format math with standard LaTeX only.
- Team: 3 teammates. People may push to the same repo. Pull before you start work.
- Course instructor is Prof. Natasha Jaques (author of the social-influence paper on Cleanup/Harvest). The report must be strong on controls and statistics.

## 1. Hard rules

1. **Do not spend money without approval from Andrew in chat.** This includes: Colab compute units, RunPod/Lambda rentals, and VLM API calls above a few dollars. State the cost estimate first.
2. **Do not commit secrets.** API keys (W&B, VLM provider, RunPod) come from environment variables only. `.env` is already in `.gitignore`.
3. **Every run must be reproducible.** Log: git commit hash, full config, seed, SocialJax version/commit, condition ID.
4. **Use individual rewards.** SocialJax has `reward=common` and `reward=individual`. The stock Cleanup and Harvest configs default to `reward: common`, so pass `reward=individual` on the command line (or set it in our configs). This project needs `reward=individual` in every run. A common-reward run is a different experiment and makes the result invalid.
5. **Save results off the GPU machine during training.** Colab deletes `/content` when the session stops. Write checkpoints and metrics to Google Drive (Colab) or sync to W&B / the repo's `results/` (small files only).
6. **Stop at each gate (section 6) and report to Andrew before you continue.**

## 2. Research question (short)

Selfish RL agents in Cleanup do not clean the river, because cleaning gives no reward. In Commons Harvest, they eat the last apples in a patch, so the patch dies.

Test: append a short vector of **true global state** to each agent's observation. Do not change rewards. Does cooperation increase?

- **Experiment A (core):** conditions A0–A3 in Cleanup and Harvest.
- **Experiment C (only if A passes the gate):** noisy, biased, and strategic reports.
- **Experiment D (offline, independent):** can a VLM estimate the state from frames? Does it detect false reports?

Pre-registered hypotheses H1–H5 are in the plan. Do not change the primary metrics after runs start.

## 3. Compute

**Step 1: Colab Pro (Andrew has it, A100 available).**
- Use it for setup, the smoke test, and the timing measurement.
- Option: the open-source Google Colab MCP server lets you control a Colab notebook in Andrew's browser. If you use it, the browser tab must stay open during runs. Colab Pro has no background execution.
- Colab Pro gives 1 high-resource session at a time and about 18 A100-hours per month (100 units, about 5.4 units/hour in early 2026). Check the current rate in the Colab UI.
- Mount Google Drive. Write all outputs under `/content/drive/MyDrive/599j/`.

**Step 2: decide after the timing test (gate G1).**
- Calculate: total GPU-hours = (hours per run) × (number of runs).
- If the total for experiment A is **≤ ~30 A100-hours**: stay on Colab. Run 2–4 jobs on the A100 at the same time (set `XLA_PYTHON_CLIENT_MEM_FRACTION` to about `0.2` per job). Teammates with Colab Pro can run more sessions.
- If the total is more: propose renting 2–4 GPUs on RunPod (or similar) for 1–2 days. Give Andrew a cost estimate. Wait for approval. On a rented machine, use SSH, `tmux`, and plain scripts.

**Reduce cost in this sequence (only with Andrew's approval):**
1. Fewer total timesteps (look at where the baseline curve flattens).
2. N=2 agents (plan default).
3. `vmap` over seeds in one process, if the training script allows it.
4. Drop the smaller view radius.
5. Drop N=5.
Keep A0–A3 in both environments in all cases.

## 4. Repo layout (target)

This repo **is** a fork of SocialJax (full upstream history, origin `scott-jack/599J-Project`). SocialJax is not vendored in a subfolder. The upstream code stays where it is (`socialjax/`, `algorithms/`, `tests/`, `fixed_policy/`, `speed_test/`, `checkpoints/`, `docs/images/`). Keep edits to upstream files small and documented, because they change the environment for every condition. Our project code goes in new top-level folders:

```
.
├── logistics/
│   ├── HANDOFF.md             # this file
│   └── research_plan.md       # the full plan
├── socialjax/                 # upstream SocialJax package (envs, wrappers) — fork, edit sparingly
├── algorithms/                # upstream training code; algorithms/train.py is the stock entry point
├── suffix/
│   ├── global_state.py        # env_state -> raw global-state vector, per environment
│   ├── conditions.py          # A0..A3, C1, C2, C3 transforms of the vector
│   └── network.py             # CNN + suffix concat, actor/critic heads
├── train.py                   # our wrapper around SocialJax IPPO with --condition, --env, --seed (not algorithms/train.py)
├── configs/                   # one YAML per (env, condition); shared PPO hyperparams
├── eval/
│   ├── rollout_gif.py         # load checkpoint, play 1 episode, save GIF/MP4
│   ├── suffix_reliance.py     # zero/shuffle suffix at test time, measure return drop
│   └── metrics.py             # collective return, cleaning rate, Gini, collapse time, restraint, EV
├── analysis/
│   └── analyze.ipynb          # rliable IQM + 95% stratified-bootstrap CIs, plots
├── vlm/                       # experiment D (no GPU)
│   ├── dump_frames.py
│   ├── estimate_state.py
│   └── detect_misreport.py
├── notebooks/colab_runner.ipynb
└── results/                   # small CSV/JSON summaries only; big files go to Drive/W&B
```

## 5. Work plan

### Phase 0: Setup
1. SocialJax is already in the repo (this repo is the fork). Find and record the upstream commit that the fork is based on (from https://github.com/cooperativex/SocialJax). Record it in the run logs together with our own commit hash.
   - **Version decision.** The README says v1.1.0 reproduces the paper curves, and later versions fix an agent-overlap bug that can change dynamics. Default: stay on the **latest commit** (what the fork has now), because this project compares its own conditions to its own A0 baseline, not to the paper. Tell Andrew this choice in one line.
2. Install with Python 3.10 (`requirements.txt`, `environment.yml`, or poetry via `pyproject.toml`). Set `PYTHONPATH`. Install JAX with CUDA support that matches the machine.
3. Make `notebooks/colab_runner.ipynb`: mount Drive, clone repo, install, run one command.
4. Set up W&B (project `599j-shared-state`). Key from env var. Use `WANDB_MODE=disabled` for smoke tests.

### Phase 1: Smoke test and timing → Gate G1
1. Run the stock IPPO on `cleanup`, `reward=individual`, short budget. Example base command: `python algorithms/train.py --algo IPPO --env cleanup reward=individual WANDB_MODE=disabled`. Config files are at `algorithms/<ALGO>/config/<algo>_cnn_<env>.yaml`.
2. Read the IPPO config and code. Report to Andrew:
   - Number of agents (paper and config default is 7, `ENV_KWARGS.num_agents`). Can it be set to 2?
   - **Parameter sharing.** Do all agents share one network? If yes, the agents are less "independent" than the plan assumes. Find the config option. Prefer separate parameters per agent. If that is too slow, keep sharing, add an agent-ID input, and write this down as a limitation.
   - View radius setting and its default. (Done: `ENV_KWARGS.obs_size`. Upstream default 11; project default 7, smaller arm 5. See `logistics/RUNBOOK.md`.)
   - Total timesteps and number of parallel envs in the default config.
3. Measure environment steps per second during training on the A100, for N=2 and (if cheap) N=7.
4. Do the same for `harvest_open` (the Harvest variant for this project).
5. **Gate G1:** give Andrew a table: steps/sec, hours per run, total GPU-hours for A (4 conditions × 2 envs × seeds), and a compute proposal (section 3). Wait for his answer.

### Phase 2: Global-state function
1. Read the env state structs for Cleanup and Harvest. Find fields for pollution, apples, agent positions, and the time step.
2. Implement `global_state(env_state)` in pure JAX (must work under `jit` and `vmap`):
   - Cleanup: `[river pollution fraction, apple count normalized, # agents at river, t / T]`
   - Harvest: `[fraction of apples remaining, # depleted patches (normalized), # agents in orchard, t / T]`
   - "At river" / "in orchard" need region masks. Get them from the map definition. Document how you define them.
3. Run random-policy and baseline-policy episodes. Plot each component over an episode. Report the typical range of pollution (Cleanup) and apple stock (Harvest).
4. Use this range to propose final values for C1 σ and C2 offset (plan starting values: σ ∈ {0.05, 0.1, 0.2, 0.4}, offset ±0.2). Andrew confirms.

### Phase 3: Suffix in the network and the conditions
1. Pass the suffix to each agent together with its image observation. Concatenate it to the CNN feature vector before the actor and critic heads. Same network size for A1–A3 and C.
2. Conditions (one config switch, `condition`):

| ID | Suffix |
| --- | --- |
| A0 | No suffix at all. Stock network. |
| A1 | Zeros, but the time-step component is real. |
| A2 | Shuffled: the first 3 components come from a random step of a **different** episode. Time step is real. |
| A3 | True values. |
| C1 | True + Gaussian noise on pollution (or apple stock), σ from Phase 2. Clip to valid range. |
| C2 | True ± fixed offset on pollution ("alarmist" = +, "complacent" = −). Clip. |
| C3 | One reporter agent sets the reported pollution within ±ε of truth through an extra action head. All agents see the same reported value. The reporter also gets the true value as a private input. It trains only on its own environment reward. |

   - **A2 in JAX:** keep a fixed-size buffer of global-state vectors from earlier rollouts in the runner state. For each env and step, sample one vector at random from the buffer, from a different env index. Replace only the non-time components.
   - **C3:** the extra head outputs a continuous value in [−ε, +ε] (for example, tanh × ε) or a discrete set of offsets. Train it with the reporter's PPO loss. Log the honesty gap (reported − true) each update.
3. Unit tests: shape checks; A1 has zeros except time; A2 values differ from the current episode; A3 equals `global_state`; C2 mean offset is correct.

### Phase 4: Metrics and eval tools
Log during training (per episode, per agent where needed):
- Collective return: sum of agent returns ÷ episode length. **Primary.**
- Cleaning rate (Cleanup): successful clean-beam hits on polluted cells, per agent per 1,000 steps. **Primary.** If the env does not expose this, add a counter in the env step and return it in `info`.
- Restraint (Harvest): share of apple picks that take one of the last apples in a patch (picks that stop regrowth), per agent. **Primary for Harvest.** Probably needs env instrumentation too.
- Equality: 1 − Gini of per-agent returns.
- Time-to-collapse: first step after which apple regrowth stays at 0 for k steps (choose k, document it).
- Value explained variance: $1 - \mathrm{Var}(G - V(o)) / \mathrm{Var}(G)$.

Eval scripts:
- `suffix_reliance.py`: load trained A3 (and C) policies. Replace the suffix with zeros, then with shuffled values. Measure the return drop.
- `rollout_gif.py`: use the SocialJax render function. Save one episode as GIF/MP4 per condition, for Andrew to watch and for the report.

### Phase 5: Experiment A runs → Gate G2 (plan "day 3")
1. Seeds: at least 5 per condition (10 if G1 timing allows). Same seed list for all conditions.
2. Run A0–A3 in Cleanup and Harvest.
3. `analysis/analyze.ipynb`: IQM with 95% stratified-bootstrap CIs (rliable) over the last 10% of training, for each primary metric. One plot per environment.
4. **Gate G2:** report to Andrew. A passes if A3 is better than **both** A1 and A2 on the primary metrics, with CIs that support it. Also report if A1 ≈ A3 (a "clock effect") and if Harvest and Cleanup differ (H1).
   - If A passes: go to Phase 6.
   - If A fails: do the null analysis from the plan (larger N contrast, value explained variance, suffix reliance). Skip C.

### Phase 6: Experiment C (only after G2 pass)
- Run C in the environment with the larger A effect. Run both environments only if time allows.
- C1 (each σ), C2 (alarmist, complacent), C3 (ε from plan; widen ε only with Andrew's approval if the honesty gap stays ≈ 0).
- Optional if time allows: C3 anonymous vs. attributed report (reporter ID visible).

### Experiment D (parallel, any time; no GPU)
1. `dump_frames.py`: from any rollout, save about 1–2k held-out frames (union of agent views, or full map; document which) with true pollution and apple count.
2. `estimate_state.py`: send each frame to a VLM API, parse a numeric estimate, compute MAE. Place the MAE on the C1 σ curve. Estimate API cost and get approval before the full run.
3. `detect_misreport.py` (H5, needs C2/C3 rollouts): give the VLM a running history of frames + reported values. Measure: share of contradicting reports flagged, false-flag rate on honest reports, and how often it recommends caution, as a function of the number of contradictions in context.

## 6. Gates (stop and report)

| Gate | When | What to report |
| --- | --- | --- |
| G0 | After Phase 0 | Pinned commit, install works on Colab A100 |
| G1 | After timing | Steps/sec, GPU-hour total, parameter-sharing finding, compute proposal with cost |
| G1.5 | After Phase 2 | Ranges of state values, proposed σ and offset |
| G2 | After A runs | IQM + CI plots, pass/fail, next step |
| G3 | After C runs | Results for H2–H4 |

## 7. Open questions to confirm with Andrew

1. Latest SocialJax commit vs. v1.1.0 (default: latest).
2. Parameter sharing vs. separate networks (decide after G1).
3. Final total timesteps per run (decide after G1).
4. Which VLM and API key for D.
5. Division of work among the team (for example: training infra and A0–A3; suffix port to Harvest; experiment D and the analysis notebook).

## 8. References

- SocialJax: https://github.com/cooperativex/SocialJax · paper https://arxiv.org/abs/2503.14576
- rliable: https://github.com/google-research/rliable
- Research plan: `logistics/research_plan.md`
