# Plan, 2026-12-04: information that gives selfish agents a reason to clean (options 1–3)

> **Superseded by `2026-12-04_observed_orchestrator.md`.** View gating was dropped (an orchestrator cannot widen a
> robot's sensors), and the orchestrator now knows only what the agents saw. Not run.

Owner: Caleb (and their agent). Written for agents and teammates. Read first: `notes/HANDOFF.md`,
`notes/plans/2026-12-03_reputation_and_ablations.md` (the previous block and its results).
Branch: `reputation-ablations`. Queue: `experiments/exploratory/queue_incentive_info.sh`.

## Why

The 2026-12-03/04 runs (3090, seed 0) showed:
- AZ (all-zero suffix) behaves like A0. So the A3 changes (agents spread out, incidental cleaning) come from the
  information, not from the bigger input. But collective return barely changes (0.659 vs. 0.649).
- γ = 0.999 changes nothing. Reputation planes change nothing: A3R ≈ A3Rs ≈ A3 on every metric, and zap
  targeting is the same in all three (0.525). Zap and clean beams fire at about the random rate (about 1 in 9 actions).
- In every run, pollution crosses 0.4 near step 86 and never comes back. Cleaning never pays, so there is
  nothing to enforce.

Information that only *describes* the world has nothing to act on. These three options try to make cleaning pay
for the cleaner itself (1), to coordinate enough cleaners (2), or to make the threshold visible (3).
Rewards stay unchanged in every condition.

## Conditions (new)

| ID | What changes | Option |
| --- | --- | --- |
| A3V | **Information as reward.** The visible window grows with the agent's *own* cleaning EMA: 5×5 at zero, 7×7 at EMA ≥ 0.1, 9×9 at EMA ≥ 0.2 dirt cells per step. Cells outside are zeroed; an extra "visible" plane marks the window. | 1 |
| A3Vs | Control for A3V: the window follows *another* agent's cleaning (random permutation each episode). Same distribution of view sizes, no link to the agent's own behavior. | 1 |
| A3C | **Role recommendations.** The orchestrator names 2 of 7 agents "clean now". The roles rotate every 100 steps (random order each episode). Each agent sees two private planes: its role, and progress through the shift. | 2 |
| A3T | **Threshold features.** Suffix + `clean_gap` (dirt cells to remove before apples grow again, normalized) and `growth` (the env's current apple growth chance, normalized). | 3 |
| A3CV | A3C + A3V: following the recommendation earns the bigger view. | 1 + 2 |

All runs: **restricted vision** (5×5 view: `obs_size=5`; the gated runs use a 9×9 window that is 5×5 at zero
cleaning), random start pollution U[0.2, 0.6] so cleaning *can* pay in some episodes, γ = 0.999, 3e8 steps, seed 0, 7 agents.
Baselines at the same settings: A3 and A0 (obs 5).

Design notes:
- The view-gating threshold (τ = 0.2) is about 4× the cleaning rate of the trained A3 agents (about 0.05 dirt cells
  per step, most of it incidental). So the full view needs deliberate cleaning.
- The 5×5 part of a gated 9×9 view is identical to a native 5×5 view, in every facing direction (tested).
- Upstream quirk (not changed): the agent sits 1 row from the top of its view for directions 0 and 2 and 1 row
  from the bottom for 1 and 3. The mask finds the agent's own cell, so it works in both cases.
- Roles are drawn in every condition but hidden unless `role_recommendation` is on. So `clean_rate_assigned` vs.
  `clean_rate_unassigned` in A3 / A0 is a built-in control (it should show no difference).

## Code (all env options default off; the default env is identical to the original, step for step)

| Item | Where |
| --- | --- |
| `view_gating`, `view_size_min`, `view_gating_tau`, `view_gating_shuffle`, `role_recommendation`, `role_num_cleaners`, `role_shift_len` | `socialjax/environments/cleanup/clean_up.py` (`# 599J`) |
| Info: `view_size`, `assigned`, `clean_hits_assigned` | same |
| Suffix features `clean_gap`, `growth` (only A3T uses them; other conditions keep the 4-value suffix and their old network shape) | `suffix/global_state.py`, `suffix/conditions.py` |
| Metrics: `view_size_mean`, `clean_rate_assigned`, `clean_rate_unassigned`, `gs_clean_gap`, `gs_growth` | `algorithms/IPPO/ippo_cnn_cleanup_suffix.py` |
| Tests | `tests/test_incentive_info.py` (22), full suite 72 pass on CPU |

## Runs (priority order)

| # | Condition | Window | Question |
| --- | --- | --- | --- |
| 0 | A3 | 5 | baseline at restricted vision |
| 1 | A3V | 5→9 | does earning a bigger view make agents clean? |
| 2 | A3Vs | 5→9 | control for 1 |
| 3 | A3C | 5 | do selfish agents follow "clean now" recommendations? |
| 4 | A3T | 5 | do threshold features help? |
| 5 | A3CV | 5→9 | recommendations + earned view |
| 6 | A0 | 5 | no-information baseline |

```bash
# on the pod, once the current queue printed ALL_DONE and the results are copied off
cd /workspace/599J-Project && git pull /workspace/next.bundle reputation-ablations
tmux new -d -s q2 'ONLY="0 1 2 3 4 5 6" MAX_HOURS=<budget hours> EST_3E8=110 bash experiments/exploratory/queue_incentive_info.sh > /workspace/queue2.log 2>&1'
```

## Cost (RTX 3090 at $0.50/hr; speeds are estimates until the first job reports)

- A 7×7 view ran at 6.4 s per update (3e8 = 1171 updates ≈ 125 min). Expect about 100–110 min for obs-5 jobs and
  about 175 min for the 9×9-window jobs.
- Whole queue: about 15.5 h ≈ **$8**. Jobs 0–3 only (options 1 and 2 with their control and baseline):
  about 9.5 h ≈ **$4.75**.
- Set `MAX_HOURS` to the hours your balance covers, minus about 2 h of margin for copying results.

## Success criteria (fixed before the runs; 1 seed = a lead)

- **Option 1 (A3V vs. A3Vs, A3):** `clean_hits_per_agent` clearly higher in A3V, and `view_size_mean` rises over
  training in A3V but not in A3Vs. A cooperative outcome would also show pollution going *back* below 0.4 after first
  crossing it (`diag_rollout.py`), and higher `collective_return`.
- **Option 2 (A3C vs. A3):** `clean_rate_assigned` clearly above `clean_rate_unassigned` in A3C, and the two equal in A3.
- **Option 3 (A3T vs. A3):** higher clean rate at start pollution near 0.4 (`diag_rollout.py` bins), or more
  recoveries below 0.4.
- **A3CV:** larger effect than A3C or A3V alone.
- Always report `equality`: a few cleaners can carry the rest.

## Copying results

Results live on the container disk; the pod has no network volume, so a stopped pod loses them.
On the laptop, `experiments/sync_from_pod.sh` copies runs every 10 min and checks file counts at `ALL_DONE`:
`nohup caffeinate -is bash experiments/sync_from_pod.sh <ip> <port> results_local/runpod_2026-12-05 queue2.log 24 >> results_local/runpod_2026-12-05/sync.log 2>&1 &`
