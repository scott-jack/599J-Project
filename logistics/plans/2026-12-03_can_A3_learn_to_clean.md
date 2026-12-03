# Plan, 2026-12-03: Can A3 agents learn to clean at all?

Owner: Andrew's teammate (and their agent). Written for agents. Read first:
`logistics/HANDOFF.md` (hard rules), `logistics/results/2026-12-02_pilot/README.md` (what we know), `logistics/RUNPOD.md` (GPU setup).

## Goal

Show (or rule out) that IPPO agents with the A3 global-state suffix **learn to use the clean action** in Cleanup.
This is the only goal for now. Comparing A0 vs. A3 learning speed, randomized start pollution, and long-term
cooperation come later.

Fixed constraints from Andrew: individual reward only, no reward shaping, do not change the pollution (dirt spawn) rate.
Only the start pollution changes.

## Why the pilot failed (short)

- The pilot started at pollution 0.3. Apples grew for the first ~86 steps, then pollution crossed 0.4 and stayed there.
- Agents learned to eat that early crop and almost never cleaned in that window (clean-action rate 0.01 in steps 0–100).
- Late in the episode the river needs ~70 cells cleaned before apples come back. No episode ever got there,
  so cleaning was never rewarded.
- Also, low pollution only ever happened early in the episode, so agents could link apples with **time** and not with pollution.

Idea: start the river right at the apple threshold, so a small amount of cleaning changes the apple outcome.

## Env facts you need

- Pollution $f$ = dirt cells / 167. Apples can grow only while dirt <= 66 cells ($f < 0.4$).
- Growth chance per empty apple cell per step: $p = 0.05 \times (0.4 - f)/0.4$. Just below 0.4 it is tiny (about 3% of max).
- No new dirt in steps 0–50. From step 50, one new dirt cell about every 2 steps (probability 0.5 per step).
- `ENV_KWARGS.initial_dirt_fraction=x` puts exactly `round(x * 167)` dirt cells at reset (random cells).

| Start value | Dirt cells | Meaning |
| --- | --- | --- |
| 0.39 | 65 | 1 cell under the threshold. Weak apple growth from step 0; stops a few steps after step 50 unless agents clean |
| 0.42 | 70 | 4 cells over. No apples at all until agents remove at least 4 dirt cells |

## Success criteria (fixed before the runs)

"A3 learned to clean" means all three, measured on the final policy:

1. The clean-action rate in steps 0–100 rises clearly during training. Pilot: 0.01 (A3), 0.03 (A0).
2. In more than 20% of evaluation episodes, pollution is below 0.4 at some point after step 100.
3. Agents eat apples after step 100. Pilot: about 0.

Partial result worth reporting: agents clean early (criterion 1), then stop once dirt spawning starts.
That shows "can learn to clean" but not "keeps cooperating". Report the two separately.

## Steps

### Step 1: random-agent test on CPU (about 15 min, free)

Question: with uniformly random actions, how often does pollution go below 0.4, and how many apples grow?
If random agents almost never get there at 0.42, PPO gets zero reward in every episode and will learn nothing.

- Write a small script (no checkpoint needed): `socialjax.make("clean_up", num_agents=7, num_inner_steps=1000,
  obs_size=7, initial_dirt_fraction=x, cnn=True, jit=True)`, random actions from `env.action_space().n` for each agent,
  `jax.vmap` over 64 envs, `jax.lax.scan` over 999 steps. Reuse the pollution and apple logic of `scripts/diag_rollout.py`.
- Start values: 0.35, 0.39, 0.40, 0.42, 0.45, 0.50.
- Report per start value: share of episodes with pollution < 0.4 at any step; mean apples eaten per episode
  (all agents); mean apples eaten in steps 0–50 and 50–1000.
- Decision: if at 0.42 random agents get apples in only a tiny share of episodes (say < 5%), drop 0.42 and use a lower value
  where they sometimes do (for example 0.40). Write down the choice and the numbers.

### Step 2: three training runs on a 4090 (about 1h 45m total, about $1.60)

Budget: about $2 on a RunPod RTX 4090 Secure Cloud ($0.89/hr). Andrew approved this plan; ask him before spending more.
Set up the pod as in `logistics/RUNPOD.md`. Use branch `phase0-setup`.

```bash
cd /workspace/599J-Project
PY=/workspace/venv/bin/python
$PY scripts/launch.py --env cleanup_suffix --condition A3 --seed 0 --out-root /workspace/599j --tag start039 -- ENV_KWARGS.initial_dirt_fraction=0.39
$PY scripts/launch.py --env cleanup_suffix --condition A3 --seed 0 --out-root /workspace/599j --tag start042 -- ENV_KWARGS.initial_dirt_fraction=0.42
$PY scripts/launch.py --env cleanup_suffix --condition A0 --seed 0 --out-root /workspace/599j --tag start0XX -- ENV_KWARGS.initial_dirt_fraction=0.XX
```

- Each run: 1e8 steps (default), about 35 min including the 250-frame GIF. Run them one after another in tmux
  (pattern: `scripts/pilot_A0_A3.sh`). Use the start values chosen in step 1.
- The A0 run is a control at the better A3 start value. If A0 also learns to clean, the start state taught it, not the suffix.
- Watch `metrics.jsonl` while training: `clean_actions_per_agent`, `frac_steps_polluted`, `pollution_bin_*`, `apples_bin_*`,
  `collective_return`. If A3 shows no change by about 3e7 steps, it is OK to keep it running, but note it.

### Step 3: evaluate (about 10 min per run on the GPU)

- `scripts/diag_rollout.py` gives per-episode stats (criteria 1–3) for the final checkpoints.
  **It hard-codes `initial_dirt_fraction=0.3`** at the top (`env = socialjax.make(...)`). Change it to the run's start value
  (or add a CLI argument). It also expects one A0 and one A3 run dir; adapt for your runs.
  Its "episodes that ever go back below 0.4" line measures after the first crossing; for criterion 2 also count
  "pollution < 0.4 at any step after step 100".
- Plot: `MPLBACKEND=Agg python scripts/plot_metrics.py <run dirs> --keys collective_return clean_actions_per_agent gs_pollution frac_steps_polluted value_ev --out <png>`.
- Look at the GIFs: do agents walk to the river and fire the clean beam at the start?

### Step 4: save and report

- Copy all run dirs off the pod before terminating it (`rsync`, compare file counts; see `RUNPOD.md`). Terminate the pod.
- Write `logistics/results/2026-12-03_start_pollution/README.md`: setup, step 1 table, per-run results vs. the 3 criteria,
  the plot, GIFs, honest interpretation (1 seed). Commit, and tell Andrew.

## Notes for interpretation

- 1 seed per run: a positive result is a lead, not a finding. If A3 passes, the next step is 3 seeds.
- A higher critic explained variance is not evidence of cleaning; check the clean-action rate and pollution directly.
- "Agents near the river" (`gs_agents_at_river`) is a weak signal: the river zone is about 49% of the open cells.
