# Results: Does a global-state suffix reduce free-riding in Cleanup? (N=2, independent PPO)

Date: 2026-12-06. Status: working results. At most 3 seeds per condition. Read section 7 before you cite any claim.

Source of numbers: `results_facts.md` (computed from each run's `metrics.jsonl`), the saved plots, and team notes. Numbers are for the last 10% of training unless stated.

## 0. Summary

- **Setting where the effect appears.** The river starts at 0.42 pollution. That is just above the 0.4 level where apples stop growing. 2 agents. Individual reward only.
- **Result.** A3 (true river state + time) beat A0 and A1 in all 3 seeds, in all 3 dead-start blocks. A3 held pollution near 0.4 for most of the episode in `deadhist_` (all 3 seeds) and in 2 of 3 `deadnocount_` seeds.
- **Size of the effect.** Collective return 0.58 to 0.85 for A3 (without the apple counter) against 0.06 to 0.07 for A0 and A1.
- **Reward history does not help.** B (history only) matched A1. A3B matched A3.
- **The in-view apple counter matters.** With the counter present, A3 reached only 0.21.
- **The default-like blocks are null.** With a random start of 0 to 0.15, no condition cleaned. A3 matched A1.
- **Evidence limits.** 3 seeds. No A2 control. No confidence intervals. Cleanup only. A modified environment. The pre-registered gate G2 is **not** formally passed.

## 1. Question

Does it reduce free-riding in a public-goods dilemma if we show self-interested agents the true state of the shared resource, and we do not change their rewards?

In Cleanup, agents earn reward only from apples. Apples grow only while pollution is below 0.4. Cleaning gives no direct reward.

This file covers experiment A only (no suffix vs. true suffix). Experiments C (noisy, biased, strategic reports) and D (VLM) were not run. Commons Harvest was not run.

## 2. Setup common to all runs

| Item | Value |
| --- | --- |
| Environment | SocialJax Cleanup (`clean_up`), 1000-step episodes, 7x7 view (`obs_size=7`) |
| Agents | 2 (the N=7 pilot in section 6.3 used 7) |
| Algorithm | IPPO. A separate network per agent (`PARAMETER_SHARING=False`). Each agent samples actions with its own random key |
| Reward | `reward=individual` in every run (the launch command contains it). +1 per apple, multiplied by the number of agents by the stock environment (see section 5) |
| Budget | 1e8 environment steps, 256 parallel environments, 390 PPO updates |
| Hardware | RTX 4090 (RunPod). About 9.5 minutes per N=2 run (563 to 585 s in the driver log) |
| Software | Python 3.10, JAX 0.6.2 (CUDA build on the pod) |
| Upstream | SocialJax commit `67383704d5e54fb4d49a3dbc7f50afa92ccfa6db` |

## 3. Conditions

The suffix is a short vector. It is joined to the CNN features before the actor and critic heads. It is the only thing that changes between conditions.

Suffix slots, in order: `[pollution, apples, agents_at_river, time]`, and with history on, `[..., own_recent, group_recent]`.

- `pollution`: dirt cells / 167.
- `apples`: apples on the map / apple-capable cells.
- `agents_at_river`: share of agents within 2 cells of river or dirt cells.
- `time`: step / 1000.
- `own_recent`, `group_recent`: apples eaten in about the last 50 steps (by this agent, and the mean over agents). Scaled by `history_cap` = 60 and clipped to [0, 1].

| ID | Suffix values | Purpose |
| --- | --- | --- |
| A0 | No suffix. Stock network | Baseline |
| A1 | Zeros, except the real time slot | Controls for extra inputs and parameters |
| A3 | True river slots and time. History slots zero (if present) | Core test |
| B | River slots zero. Real time and history | Tests reward history alone |
| A3B | All slots real | Tests river state plus history |

A2 (shuffled values from another episode) was **not** implemented. So the plan's control for "realistic input statistics" is missing.

## 4. Blocks

| Tag prefix | Start pollution | Apple counter in view | Suffix slots | Dirt growth | Conditions | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| `base_` | random, 0 to 0.15 | kept | 4 | normal | A0, A1, A3 | 0 |
| `slowdirt_` | random, 0 to 0.15 | kept | 4 | half (`dirt_spawn_scale=0.5`) | A0, A1, A3 | 0 |
| `hist_` | random, 0 to 0.15 | removed | 6 | normal | A0, A1, A3, B, A3B | 0 |
| `all_` | random, 0 to 0.15 | removed | 6 | half | A0, A1, A3B | 0 |
| `deadbase_` | fixed 0.42 | kept | 4 | normal | A0, A1, A3 | 0, 1, 2 |
| `deadnocount_` | fixed 0.42 | removed | 4 | normal | A0, A1, A3 | 0, 1, 2 |
| `deadhist_` | fixed 0.42 | removed | 6 | normal | A0, A1, A3, B, A3B | 0, 1, 2 |

Notes:

- "Counter removed" means the observation channels derived from inventory are zeroed: own inventory, shown inventory of others, and the pickup flag. The real inventory and the reward are unchanged.
- A fixed 0.42 start is 70 of 167 dirt cells (0.419).
- 47 runs are reported. Two other runs (a smoke test and a cap-40 `all_A3B`) are in `runs_oldcap/` and are not used.
- Seeds 3 and 4 were not run.

## 5. Metrics and units

- **Collective return** = sum of the agents' episode returns / 1000. The stock environment pays N reward per apple (N = number of agents). At N=2, return 0.85 means about 425 apples eaten by both agents together (apples = return x 500). At N=7, apples = return x 1000 / 7. **Do not compare return across different N.**
- **Cleaning rate** = share of steps on which an agent chose the clean-beam action, averaged over agents. It is **not** the plan's "successful hits on dirt". Random choice among 9 actions would give about 0.111.
- **Equality** = 1 - Gini of the agents' returns. For 2 agents it is 1 - |r0 - r1| / (2 (r0 + r1)). The minimum is 0.5. Read it together with return, because 2 agents who both earn almost nothing look "equal".
- **Steps polluted** = share of steps with pollution >= 0.4.
- **Bins** = mean over each tenth of the episode (bin 0 is steps 0 to 99).
- A1 = control for inputs. A0 differs from A1 in two ways (no suffix network, no time input). So an A0 vs. A1 gap cannot be assigned to one cause.

## 6. Results

### 6.1 Fixed 0.42 start (3 seeds)

Collective return per seed (0 / 1 / 2) and the mean:

| Block | Cond. | Return | Cleaning rate (mean) | Steps polluted (mean) |
| --- | --- | --- | --- | --- |
| `deadbase_` (counter kept) | A0 | 0.110 / 0.136 / 0.117 (0.121) | 0.088 | 0.92 |
| | A1 | 0.074 / 0.079 / 0.071 (0.075) | 0.100 | 0.94 |
| | A3 | 0.218 / 0.184 / 0.224 (0.209) | 0.102 | 0.90 |
| `deadnocount_` (counter removed, 4 slots) | A0 | 0.076 / 0.073 / 0.060 (0.070) | 0.113 | 0.95 |
| | A1 | 0.056 / 0.067 / 0.062 (0.061) | 0.099 | 0.95 |
| | A3 | 0.329 / 0.679 / 0.726 (0.578) | 0.124 | 0.61 |
| `deadhist_` (counter removed, 6 slots) | A0 | 0.080 / 0.073 / 0.069 (0.074) | 0.106 | 0.95 |
| | A1 | 0.037 / 0.069 / 0.064 (0.057) | 0.098 | 0.95 |
| | B | 0.077 / 0.096 / 0.145 (0.106) | 0.099 | 0.93 |
| | A3 | 0.844 / 0.712 / 0.981 (0.845) | 0.122 | 0.47 |
| | A3B | 0.944 / 0.729 / 0.876 (0.849) | 0.123 | 0.47 |

Observations:

- In each block, the lowest A3 (or A3B) seed is above the highest A0, A1 and B seed. The seeds are independent runs, not pairs.
- The cleaning rate differs little: about 0.12 for A3 and A3B, about 0.10 to 0.11 for the rest. A random policy gives 0.111. So A0 and A1 clean at about the random rate, and A3 slightly above it.
- Some runs were still rising at 1e8 steps. Final-update returns for `deadnocount_A3` are 0.435 / 0.722 / 0.753 (mean 0.637), higher than the last-10% mean of 0.578. Seed 0 of `deadnocount_A3` learned late (its return stayed near 0.2 until about 8e7 steps). `deadhist_B` and `deadbase_A0` were also still rising.
- Jump times differ by seed. In `deadnocount_A3`, seeds jump near 6e7, 8.5e7, and after 9e7 steps. So the 1e8 budget cuts some runs short.

River and apples (mean over seeds), by episode bin:

| Group | Pollution bin 0 / 5 / 9 | Apples bin 0 / 5 |
| --- | --- | --- |
| `deadhist_A1`, `deadhist_B`, A0 (all blocks) | 0.37 to 0.40 / 0.82 to 0.87 / 0.83 to 0.87 | 0.06 to 0.16 / 0.00 |
| `deadhist_A3` | 0.31 / 0.41 / 0.41 | 0.21 / 0.11 |
| `deadhist_A3B` | 0.30 / 0.40 / 0.41 | 0.22 / 0.11 |
| `deadnocount_A3` (seed 0 / 1 / 2, bin 9) | 0.31 / 0.46 / 0.55 | 0.22 / 0.07 |
| | bin 9 per seed: 0.77 / 0.45 / 0.42 | |
| `deadbase_A3` | 0.31 / 0.87 / 0.87 | 0.22 / 0.00 |

- A3 and A3B keep pollution at about 0.4, which is the apple threshold. They do not make the river clean. Apples stay on the map through the whole episode in these runs.
- `deadbase_A3` cleans early (bin-0 pollution 0.31, against 0.36 to 0.39 for A0 and A1) and then the river collapses. This matches a teammate's report of "one cleaner who only cleans at the start" (see section 6.3).
- In `deadnocount_A3`, seed 0 only partly holds the river (bin 9 pollution 0.77).

Per-agent returns (reward units, 2 per apple) for A3-type runs, last 10%:

| Group | Lower-earning agent | Higher-earning agent | High / low |
| --- | --- | --- | --- |
| `deadhist_A3` | 278 to 355 | 434 to 626 | 1.55 to 1.76 |
| `deadhist_A3B` | 290 to 346 | 439 to 598 | 1.51 to 1.73 |
| `deadnocount_A3` | 145 to 269 | 184 to 467 | 1.27 to 1.80 |
| `deadbase_A3` | 78 to 106 | 105 to 125 | 1.07 to 1.34 |
| A1 (`deadhist_`, `deadnocount_`) | 16 to 30 | 17 to 41 | 1.06 to 1.59 |

Ranges are over seeds 0 to 2. The lower-earning A3 agent still earns 4 to 20 times more than an A1 agent. Which agent earns more differs by seed. Return does not tell us which agent cleans.

### 6.2 Random start, 0 to 0.15 (seed 0 only, null)

| Block | Cond. | Return | Cleaning rate |
| --- | --- | --- | --- |
| `base_` | A0 / A1 / A3 | 0.521 / 0.529 / 0.532 | 0.069 / 0.083 / 0.089 |
| `slowdirt_` | A0 / A1 / A3 | 0.755 / 0.783 / 0.801 | 0.061 / 0.073 / 0.076 |
| `hist_` | A0 / A1 / A3 / B / A3B | 0.476 / 0.531 / 0.534 / 0.532 / 0.534 | 0.066 / 0.084 / 0.088 / 0.086 / 0.089 |
| `all_` | A0 / A1 / A3B | 0.721 / 0.798 / 0.810 | 0.054 / 0.072 / 0.075 |

- Steps polluted is the same for every condition within a block: 0.8399 (`base_`, `hist_`) and 0.7307 (`slowdirt_`, `all_`). It matches to 4 or more digits. So the agents had no measurable effect on the river.
- Pollution crosses 0.4 at about step 160 (normal dirt) or about step 270 (half dirt). By the middle of the episode, pollution is 0.79 to 0.88 and apples are about 0 in every condition, A3 included.
- Return in these blocks comes from eating the first apples. A1 is at or above A0 in all four blocks. A3 is within 0.02 of A1.
- Equality is about 0.99 in every run here.

### 6.3 Prior team work and the N=7 pilot (not produced by this analysis)

From `logistics/results/2026-12-02_pilot/README.md` and `diag_rollout_output.txt` (seed 0, 7 agents, start 0.3 fixed, 4-slot suffix, commit `150e39c`):

- A0 and A3 had the same river path. Pollution first reached 0.4 at step 86 (range 73 to 107). In 0 of 128 evaluation episodes did it come back below 0.4.
- Collective return 0.648 (A0) and 0.660 (A3). Critic explained variance 0.93 and 0.97.
- A3 agents were near the river 0.46 of the time (A0: 0.15), but their clean-action rate stayed at about 0.11 (A0: 0.09).
- Suffix edits (fixed pollution, apples, or time) moved where A3 agents stood (near-river 0.25 to 0.48). The clean-action rate stayed between 0.10 and 0.115.
- The pilot README says "about 93 apples per agent". By the reward rule in section 5, 656 summed reward / 7 agents is 93.7 **reward** per agent, which is about 13 apples per agent. The label looks wrong. This is inferred and not yet checked.

A teammate reported (in chat; no run data are in this file) that a 0.42 start gave one early cleaner, and that the trigger was the agent's in-view apple count. Their N, seeds and numbers are not recorded here. The `deadbase_` and `deadnocount_` blocks were designed to test this at N=2.

### 6.4 Observed behavior (GIFs, watched by eye)

GIFs: 1000 frames, evaluation seed 0, from the final checkpoints. One rollout per run. These are descriptions, not measurements.

- **A1** (`deadhist_`, `deadnocount_`): agents move around without sustained cleaning. In some runs one agent cleans a little and a few apples spawn. Not enough to keep apples.
- **A3** (`deadhist_` seeds 0 to 2, `deadnocount_` seeds 1 and 2): division of labor. One agent cleans. The other stays near the apples. The cleaner goes up to eat, then goes back down to clean when the apples are gone. It is the same agent each time.
- **A3** (`deadnocount_` seed 0): one main cleaner. The second agent helps for a short time, then leaves for the apples early. The cleaner cleans thoroughly, eats, and repeats.
- **Position jumps.** Agents seem to jump to other places in several GIFs. A team member believes this is the tag/zap action (`zap_forward`), which respawns the target agent at once. This was not verified (section 8).

## 7. What the evidence supports

| Claim | Evidence | Status |
| --- | --- | --- |
| With a start of 0 to 0.15, A3 does not beat A1 (4 blocks) | 1 seed per cell. Same river path in all conditions | Supported, low power |
| With a 0.42 start and no counter, A3 beats A0 and A1 in return and holds pollution near 0.4 | 3 of 3 seeds (`deadhist_`), 2 of 3 fully (`deadnocount_`) | Supported at n=3. Cleanup only. 1e8 steps |
| With the counter kept, A3 gains little and does not hold the river | `deadbase_`, 3 seeds | Supported at n=3 |
| Removing the counter is what unlocks the large effect | `deadbase_` vs. `deadnocount_` (same 4 slots, same start) | Supported at n=3. Different seeds, not paired |
| Reward history adds nothing beyond river state, and alone does not help | A3B ~ A3. B ~ A1 (`deadhist_`) | Supported at n=3 |
| In A3 runs, one agent cleans and the other free-rides on the result | GIFs, equality 0.86 to 0.90, per-agent return ratios 1.3 to 1.8 | Described, not measured. The cleaner is not identified |
| Information makes the behavior possible (not only faster) | Jump times differ 3x by seed. `deadhist_B`, `deadbase_A0` still rising at 1e8 | **Unknown.** Needs a longer run |
| The gain comes from the information, not from the input statistics | A2 not run | **Not tested** |
| A3 agents use the suffix to decide to clean | No suffix edit test at N=2 | **Not tested** |
| Cleaning rate separates the conditions | 0.12 vs. 0.10. The metric counts actions, not hits | Weak |

## 8. Hypotheses (from the research plan)

| ID | Statement (short) | Status |
| --- | --- | --- |
| H1 | True suffix beats no suffix, zero and shuffled controls, in both environments | Partly. Cleanup only, a modified setting, A1 control only, no A2, n=3. Smaller view radius and the Harvest comparison were not tested |
| H2 | Benefit falls as noise grows | Not run |
| H3 | Bias: alarmist helps early, complacent speeds collapse | Not run |
| H4 | A self-interested reporter learns to misreport | Not run |
| H5 | A VLM flags contradicting reports | Not run |

Gate G2 (HANDOFF section 6) needs A3 better than A1 **and** A2, with confidence intervals, at 5 or more seeds. It is not met: no A2, 3 seeds, no intervals, one environment.

## 9. Deviations from the plan and the HANDOFF rules

- **Start pollution.** The main positive result uses a fixed 0.42 start (suggested in `logistics/plans/2026-12-03_can_A3_learn_to_clean.md`). It does not use the plan's default.
- **Number of agents.** N=2 (the plan default) for all blocks in this file. The pilot used N=7. We did not run N=7 at 0.42, so N and the start level are confounded.
- **Dirt spawn rate.** The plan file says not to change the dirt spawn rate. The `slowdirt_` and `all_` blocks halve it. They are extras, and both are null.
- **Observation changes beyond the suffix.** `remove_apple_counter` and the history slots are not in the research plan. They edit the upstream file `socialjax/environments/cleanup/clean_up.py`.
- **Extra conditions.** B and A3B are new. A2 is missing.
- **Metrics.** Cleaning rate counts clean actions, not successful hits. Restraint, time-to-collapse and suffix reliance were not computed.
- **Statistics.** 3 seeds at most, no IQM or bootstrap intervals. The plan asks for 5 or more.
- **Spawn-rate suffix.** A 5-slot suffix with a spawn-rate entry exists behind a flag. No reported run uses it. The entry is a fixed function of pollution.
- **History cap.** It was 40, then 60. A check on the first `all_A3B` showed 5.6% of values at the cap. That run is in `runs_oldcap/` and is not used. In the reported runs the unclipped maximum is at most 48, and the share at the cap is 0 for every run that uses real history slots (the history slots are zeros in A1 and A3, unused in A0).

## 10. Open issues

1. **Position jumps.** Cause believed to be `zap_forward`. In the code, the one-step and two-step targets have no bounds check. An outward zap at a map edge may read the agent's own cell or the opposite edge, and then respawn an agent. `edge_test.py` was proposed and not run. How often agents use `zap_forward` was not measured.
2. **Who cleans.** Per-agent clean-action rates and the suffix edit test (`scripts/inspect_policy.py`) were not run on the N=2 policies.
3. **Late learners.** Several runs were still improving at 1e8 steps. It is not known whether A0 or A1 would reach the same result with more steps.
4. **A0 is not exactly reproducible.** `deadnocount_A0` seed 1 matches `deadhist_A0` seed 1 to 6 digits. Seeds 0 and 2 differ (return difference 0.004 and 0.008). A0 ignores the suffix, so all three should match. The cause is unknown. A row-by-row comparison flagged a difference at update 1 for all seeds, probably in a non-training field. This is not resolved.
5. **Pilot README units.** See section 6.3.
6. **Default behavior check.** With all new flags off, the new code gave the same 100-step digest as commit `63f01c9` (`bde49d6a...`). The stored hash in `tests/test_suffix.py` was updated to this value. 16 tests pass on the pod.
7. **Single-agent and N=7 at 0.42 checks** were not run.

## 11. Reproducibility

- **Provenance.** All 47 runs have `git_dirty=false` in `run_meta.json`. 43 runs used commit `7aa37017b3158bc19619ae21f78d6198028b737d`. Four early runs (`all_A0`, `all_A1`, `hist_A0`, `hist_A1`) used `af1039f1d3f93a0a2d52ea6a8806417f2fe803db`. The only diff between them is `history_cap` 40 vs. 60 in the YAML. That does not change what A0 or A1 see.
- **Dead-start run** (replace the tag, condition, seed and the two flags; no-count runs use `suffix_include_history=false`):

```
python -u scripts/launch.py --env cleanup_suffix --condition <A0|A1|A3|B|A3B> --seed <s> --tag <tag> --no-gif -- \
  ENV_KWARGS.num_agents=2 ENV_KWARGS.randomize_start_pollution=false ENV_KWARGS.initial_dirt_fraction=0.42 \
  ENV_KWARGS.dirt_spawn_scale=1.0 history_window=50 \
  ENV_KWARGS.remove_apple_counter=<true|false> suffix_include_history=<true|false>
```

- **Random-start blocks:** `SEEDS="0" bash scripts/run_overnight.sh` (14 runs per seed).
- **Summaries:** `python scripts/summarize_runs.py results_local/runs --tag-prefix <prefix>`. Plots: `python scripts/plot_runs.py --tag-prefix <prefix>`. GIFs: `python scripts/render_gif.py <run folder> --frames 1000 --seed 0 --output <path>`.
- **Data location.** `results_local/runs/` (47 runs, with checkpoints), `results_local/runs_oldcap/`, `results_local/plots_*`, `results_local/gifs/`, `results_local/overnight_driver.log`. Run outputs are git-ignored. The pod had no persistent volume and is gone. **The local copies are the only copies.** Back them up.

## 12. Suggested next steps (in order)

1. Run `scripts/inspect_policy.py` on `deadnocount_A3` and `deadhist_A3` (CPU is enough). Record per-agent clean rates, `zap_forward` use, and the effect of zeroing, shuffling or editing the suffix.
2. Run `deadnocount_A0`, `A1` and `A3` for 3e8 steps (seed 0). This separates "enables" from "speeds up".
3. Run seeds 3 and 4 of `deadnocount_` (and `deadhist_` A3 and A1) to reach 5 seeds. Report IQM with bootstrap intervals.
4. Implement A2, the shuffled control.
5. Run the edge test, and measure zap use.
6. Test N=7 at a 0.42 start, to separate N from the start level.
7. Run Harvest. Run C1 and C2 (noise, bias on the pollution entry) in the `deadnocount_` setting only if steps 1 to 4 hold.
