# Results and next steps, 2026-12-03: Can A3 agents learn to clean? (start pollution 0.42)

Status: **local only, not committed** (Andrew's decision, 2026-12-03). Written for agents and teammates.
Read first: `notes/HANDOFF.md`, `notes/results/2026-12-02_pilot/README.md` (the failed pilot),
`notes/plans/2026-12-03_can_A3_learn_to_clean.md` (the plan this follows).

## Short summary

1. **Yes, A3 agents learn to clean** at start pollution 0.42, in 3 of 3 seeds. A3 gets about 1.8x the apples of A0
   (mean collective return 0.71 vs. 0.40), learns earlier, and is the only condition with any late-episode cleaning.
2. **No sustained cooperation.** In every run, pollution is far above the 0.4 apple threshold after about step 300.
   The extra apples come from cleaning earlier and for longer at the start.
3. **One agent does most of the cleaning** in every run (A0 and A3). It earns about 40% fewer apples than the others.
4. **The cleaning is a start-of-episode routine, not a reaction to river state.** When the river is reset to a fixable
   state at step 300, the cleaner does not change its behavior (A0 or A3). Telling A3 "early episode" (time input) does not
   bring the cleaning back either; it lowers beam firing for all agents.
5. **Next:** tune the dirt spawn rate with a scripted test, then run A0, A3, A3 without time (A3-t), and A3-t plus a
   personal turn-taking flag (A5). Details in "Plan for the next session".

All results: 1 env setting (7 agents, 7x7 view, start pollution 0.42, upstream dirt spawn rate), default hyperparameters.

## Setup (all runs today)

| Item | Value |
| --- | --- |
| Env | Cleanup, `--env cleanup_suffix`, 7 agents, 1000-step episodes, 7x7 view |
| Start pollution | `ENV_KWARGS.initial_dirt_fraction=0.42` = 70 random dirt cells out of 167 (threshold: apples grow only at <= 66) |
| Reward / dirt rate | individual reward (`shared_rewards: False` in training); dirt spawn unchanged (p = 0.5 per step from step 50) |
| Algorithm | IPPO, separate network per agent, `ippo_base.yaml` defaults (256 envs x 1000 steps per update) |
| A0 / A3 | image only / image + suffix (pollution, apples, agents_at_river, time; see `suffix/global_state.py`) |
| Code | branch `phase0-setup`, training code = commit `3bf5c16`. `run_meta.json` shows `git_dirty: true` only because evaluation scripts were copied to the pod; training code was unchanged |
| GPU | RunPod RTX 4090 (pod `nhdgoiomd2q405`, now terminated). About 7 h uptime, about $6.20 |

Units: 1 env step = 1 tick of 1 env (all 7 agents act). 1 PPO update = 256 episodes = 256,000 env steps.
1e8 env steps = 390 updates = about 100,000 episodes.

## 1. Random-agent test (no learning, 256 episodes per start value)

Script: `notes/branches/andrew-noinv-results/scripts/random_agent_test.py`. Output: `random_agent_test_output.txt`.

| Start pollution | Dirt cells | Episodes ever below 0.4 | Below 0.4 after step 100 | Apples per episode (all 7) |
| --- | --- | --- | --- | --- |
| 0.35 | 58 | 100% | 23% | 292 |
| 0.39 | 65 | 100% | 10% | 115 |
| 0.40 | 67 | 85% | 6% | 64 |
| **0.42** | 70 | **54%** | 5% | **27** |
| 0.45 | 75 | 18% | 2% | 6 |
| 0.50 | 84 | 3.5% | 1.6% | 0.7 |

- Upstream SocialJax starts at 79 cells (0.47): random agents almost never see apples, which explains ~0 return for
  individual-reward IPPO in the SocialJax paper.
- At 0.42, random agents still reach apple growth in about half the episodes, so PPO gets a reward signal for cleaning.
- Random agents hold late pollution at about 0.77. The trained pilot agents (start 0.3) let it reach 0.82–0.88: training
  had taught them to stop cleaning.

## 2. Quick runs, 3e7 steps, seed 0 (A3 then A0 control)

Plot: `A0_vs_A3_start042_T3e7.png`. A3 learned to clean (318 apples per episode, 94.5% of episodes below 0.4).
A0 learned less (153 apples, 74%). Both were still rising, so we ran the full sweep below.

## 3. Main sweep: 3 seeds x {A0, A3}, 1e8 steps

Plots: `A0_vs_A3_3seeds_1e8.png` (thick = 3-seed mean, thin = single seeds), `A0_vs_A3_s0_1e8.png` (seed 0).
GIFs (first 250 steps, final policy): `A0_s0_1e8_steps0-250.gif`, `A3_s0_1e8_steps0-250.gif`, `A3_s1_1e8_steps0-250.gif`.

Training metrics, mean of the last 5 updates:

| | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- |
| A0 collective return | 0.33 | 0.53 | 0.34 | **0.40** |
| A3 collective return | 0.82 | 0.72 | 0.60 | **0.71** |
| A0 late pollution (2nd half of episode) | 0.88 | 0.88 | 0.87 | 0.88 |
| A3 late pollution | 0.78 | 0.78 | 0.79 | 0.78 |
| A0 early pollution (first 20%) | 0.49 | 0.46 | 0.49 | 0.48 |
| A3 early pollution | 0.42 | 0.43 | 0.46 | 0.44 |

Per-episode check (128 new episodes per final policy; `scripts/diag_rollout.py`; output `per_episode_check_1e8.txt`):

| | A0 s0 | A0 s1 | A0 s2 | A0 mean | A3 s0 | A3 s1 | A3 s2 | A3 mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apples per episode (all 7) | 312 | 532 | 340 | **395** | 796 | 735 | 633 | **721** |
| Pollution < 0.4 at some step after step 100 | 9% | 28% | 6% | **14%** | 55% | 58% | 40% | **51%** |
| Apple regrowth after step 100 | 5% | 17% | 4% | 9% | 46% | 48% | 32% | 42% |
| Mean pollution, steps 0–100 | 0.38 | 0.35 | 0.38 | 0.37 | 0.32 | 0.33 | 0.34 | 0.33 |
| Mean pollution, steps 300–999 | 0.87 | 0.88 | 0.87 | 0.87 | 0.79 | 0.80 | 0.81 | 0.80 |
| Agents near the river, steps 300–999 | 0.16 | 0.14 | 0.14 | 0.15 | 0.48 | 0.49 | 0.47 | 0.48 |

Plan criteria: criterion 2 (pollution < 0.4 after step 100 in > 20% of episodes) is met by 3/3 A3 seeds and 1/3 A0 seeds.
Criterion 1 (clean-action rate rises) was badly worded: random agents already fire the beam 11% of the time; trained agents
fire less but aim better. Use the outcome measures above instead.

Interpretation:
- A3 beats A0 in every seed; the worst A3 seed (0.60) is above the best A0 seed (0.53).
- A3 starts learning earlier (return rises from about 1.2e7 steps vs. 3e7 for A0). All A0 seeds leveled off by about 6e7;
  the A3 mean was still rising at 1e8.
- The late-pollution difference (0.78 vs. 0.88) is the most consistent result across seeds.
- No sustained cooperation in either condition.
- Caveats: 3 seeds; one env setting; do not quote exact ratios without more seeds or confidence intervals.

## 4. One agent does most of the cleaning

Per-agent return at the end of training (`return_agent_k` in `metrics.jsonl`):

| Run | Lowest-earning agent | Its apples per episode | Mean of the other 6 |
| --- | --- | --- | --- |
| A0 s0 | 6 | 29 | 50 |
| A0 s1 | 5 | 45 | 81 |
| A0 s2 | 5 | 30 | 52 |
| A3 s0 | 2 | 74 | 125 |
| A3 s1 | 1 | 66 | 109 |
| A3 s2 | 5 | 70 | 89 |

The reset probe (seed 0) confirms the lowest earner is the cleaner: A0 agent 6 fires the clean beam 12.6% of the time
in steps 0–100 (others 4–9%); A3 agent 2 fires 15.8% (others 1–13%; A3 agents 0 and 6 also clean some).
In steps 0–100 the cleaner eats about half what the others do (A0: 29 vs. 47; A3: 58 vs. 114).

Why one cleaner: a volunteer's dilemma. At 0.42 the river is only 4 cells over the threshold, so one cleaner is enough.
Once one agent cleans, a second cleaner adds little and its best response is to eat. Which agent becomes the cleaner
differs by seed (symmetry breaking in training). The cleaner still cleans because without it no one, including itself,
gets any apples.

## 5. River-reset probe (seed 0, 1e8 policies)

Script: `notes/branches/andrew-noinv-results/scripts/reset_probe.py`. Output: `reset_probe_s0_output.txt`. GIFs (steps 280–440, reset at frame 20):
`probe_A0_river_steps280-440.gif`, `probe_A3_river_steps280-440.gif`, `probe_A3_river_time_steps280-440.gif`.

At step 300 the river is reset to 70 dirt cells (same as the start). Same random keys in all variants, so episodes are
identical up to step 300. 128 episodes per variant.

| Variant | Cleaner clean rate, steps 200–300 | Cleaner, steps 300–400 | Others, steps 300–400 | Episodes < 0.4 after reset | Apples after reset |
| --- | --- | --- | --- | --- | --- |
| A0, no reset | 0.087 | 0.086 | 0.097 | 0% | 0 |
| A0, river reset | 0.086 | 0.086 | 0.097 | 0.8% | ~0 |
| A3, no reset | 0.109 | 0.109 | 0.113 | 0% | 0 |
| A3, river reset | 0.109 | 0.106 | 0.107 | 3.1% | 0 |
| A3, river reset + time input reset to "early" | 0.109 | 0.046 | 0.041 | 0% | 0 |

Interpretation:
- The cleaner does not react to a fixable river, in A0 or A3. The pollution input alone does not trigger cleaning.
- Telling A3 "early episode" lowers beam firing for everyone; the time input alone does not trigger cleaning.
- Most likely trigger: the start situation (agents at spawn points, the same view every episode). A fixed routine
  ("walk to the river, clean, then eat") works there every time. Not yet tested: reset agent positions too (see plan).
- A3 agents near the river slow the dirt a little (pollution 0.74 vs. 0.85 for A0 in steps 400–600) but are overwhelmed:
  ~3.4 agents x 0.11 shots/step = 0.37 shots/step vs. 0.5 new dirt cells/step, so each shot would need to remove ~1.35
  dirt cells. The GIF agent in the river is doing normal late-episode behavior, not reacting to the reset (its firing
  rate is the same with and without the reset).
- Caveats: seed 0 only. After a mid-episode reset, dirt spawns at once (at a real start there is no dirt for 50 steps),
  so the reset is harder than a start; but the cleaner's firing rate did not change at all. Clean rate counts beam
  shots, not dirt hit.

What the suffix ablations support overall (pilot, 3e7 run, this probe): A3 policies **react** to the suffix, mostly
by changing **where** agents go; the **time** input also changes how often they fire the clean beam; the **pollution**
input mostly does not. Fake inputs are often out of the training distribution (for example pollution 0.2 at step 500),
so a reaction shows sensitivity, not understanding.

## 6. Bugs found today (fixed, uncommitted)

- **Evaluation scripts used `shared_rewards=True`** (the upstream default). Training was correct (individual rewards).
  In shared mode each agent gets the team total / 7, so totals over all agents (all apple counts reported in this file and
  the 2026-12-02 pilot file) are correct; only per-agent splits would have been wrong. `diag_rollout.py`,
  `random_agent_test.py` and `reset_probe.py` now pass `shared_rewards=False`.
- **`diag_rollout.py` had seed 0 hard-coded** in the checkpoint file name; it now finds the checkpoint for any seed.
  It also now takes `--a0`, `--a3`, `--dirt`, `--no-ablations`, and reports "pollution < 0.4 after step 100" and
  "apple regrowth after step 100".

## 7. Discussion: can information alone give sustained cooperation?

Goal (Andrew): sustained cooperation with no change to the individual reward or to IPPO, only by choosing what
information to broadcast in the suffix. Framing: "company X sends you robot cars; you cannot change their rewards or
their learning algorithm, only what information they share", like a traffic light that coordinates selfish drivers
without changing their goals. Any information is allowed as long as the reward ("eating apples = reward") is unchanged;
the agents must still learn to use it.

Related theory to look up for the write-up (citations from memory, check them): correlated equilibrium (Aumann) for a
public signal that coordinates selfish players; information design / Bayesian persuasion (Kamenica & Gentzkow) for
choosing what to tell players.

Prediction (Claude, 2026-12-03): possible but not likely with the current env; about 20–30% for real sustained
cooperation with the best broadcast. Reasons: information cannot create an incentive that does not exist; the trained
cleaning is a routine, not a state-based rule; and it is unknown whether the current dirt rate can be beaten at all.

Broadcast options discussed, and decisions:

| Option | Decision | Reason |
| --- | --- | --- |
| Reputation (each agent's recent cleaning / apples), to enable reciprocity or punishing free-riders with `zap_forward` | Drop for now | Needs a long chain (find free-rider, aim, zap, link to later gain); independent PPO is unlikely to learn it |
| Cause-and-effect values (dirt cells until apples grow, current growth rate) | Drop or minor variant | Below 0.4 growth is already linear in pollution; these only hard-code the 0.4 cutoff, which a ReLU network learns easily |
| Remove the time input (A3-t) | **Do** | Time had the largest effect in every test and likely enables the start-only routine |
| Personal turn-taking flag ("your cleaning turn: yes/no") (A5) | **Do** | Coordination signal like a traffic light; agents must still learn to follow it. Must be personal (the current suffix is the same for all agents), or include "whose turn" plus "which slot am I" |

Feasibility: instead of treating it as a gate, tune the env. Change the dirt spawn probability (currently 0.5 per step)
so that sustained cleaning is possible but needs cooperation: **1 cleaner fails, a small group (2–3) succeeds**.
Too high: impossible for everyone. Too low: one early cleaner keeps the river clean, no dilemma left. Document the
change like the start pollution, and use the same value in all conditions. (Andrew had said earlier not to change the
pollution rate yet; on 2026-12-03 he proposed this change himself.)

## Plan for the next session

1. **Scripted spawn-rate test (minutes, no training).** k = 1..7 always-cleaners (the rest eat or stay), at dirt spawn
   probabilities such as 0.1, 0.2, 0.3, 0.5. Also a rotation pattern (agents take turns). Measure: can pollution stay
   below 0.4 all episode, and the apples per cleaner vs. per non-cleaner. Pick the rate where 1 cleaner fails and 2–3 succeed.
   The env needs a `dirtSpawnProbability` override through `ENV_KWARGS` (constructor kwarg already exists in
   `clean_up.py`; check that Hydra passes it).
2. **Implement A3-t** (A3 without time) and **A5** (A3-t + personal turn flag) in `suffix/conditions.py`; add unit tests
   like `tests/test_suffix.py`. Decide the turn schedule (for example fixed-length shifts in agent order) before coding.
3. **Runs:** A0, A3, A3-t, A5 at the tuned spawn rate, start pollution 0.42 (or retune), 3 seeds, 1e8 steps.
   About 35 min per run on a 4090 without GIF; 12 runs ≈ 6–7 h ≈ $6. Ask Andrew before spending.
4. **Optional cheap probes on today's checkpoints** (copies are on Andrew's laptop):
   reset the river **and** agent positions at step 300 (tests the "start situation triggers the routine" idea);
   render the no-reset GIF of the same probe episode for a side-by-side; map GIF colors to agent indices.

## Where things are (local only)

- Raw runs, logs, plots: `results_local/runpod_2026-12-03/` (git-ignored). `runs/` has 8 run dirs: 2 quick 3e7 runs and the
  6-run sweep, with checkpoints and `metrics.jsonl`. `pod_scripts_and_logs/` has the drivers (`run042.sh`, `run6.sh`,
  `status.py`) and all logs.
- This folder: summary figures, GIFs and the text outputs of the checks.
- New or changed scripts (uncommitted): `notes/branches/andrew-noinv-results/scripts/random_agent_test.py`, `scripts/render_gif.py`, `notes/branches/andrew-noinv-results/scripts/reset_probe.py`,
  `scripts/diag_rollout.py`.
- The pod is terminated. Nothing is left on RunPod.
