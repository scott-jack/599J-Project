# Plan, 2026-12-04: an orchestrator that only knows what the agents saw

Owner: Caleb (and their agent). Written for agents and teammates. Read first: `notes/HANDOFF.md`,
`notes/plans/2026-12-03_reputation_and_ablations.md` (previous block and its results).
Replaces `2026-12-04_incentive_information.md`, which was never run.
Branch: `reputation-ablations`. Queue: `experiments/exploratory/queue_observed_orchestrator.sh`.

## Why

- **Until now the orchestrator was all-knowing.** The A3 suffix is computed from the true global state: the exact
  dirt count over the whole river and the exact apple count. A real orchestrator (a fleet server) knows only what its
  robots report. From here on the main conditions use only that; A3 stays as an upper bound.
- **The orchestrator controls messages, not sensors.** It can decide what to send and to whom. It cannot widen a
  robot's view, so the earlier view-gating idea (A3V) is dropped.
- Results so far (3090, seed 0): AZ ≈ A0, so the A3 behavior change comes from the information. γ = 0.999,
  reputation planes (A3R ≈ A3Rs ≈ A3I ≈ A3) and random start pollution changed nothing that matters. Pollution
  crosses 0.4 near step 86 and never comes back. Information that only describes the world gives a selfish agent
  nothing to act on.

## What the orchestrator knows

- Each robot's 5×5 view every step, its own position and heading (odometry), its own actions, whether it ate an
  apple or was zapped.
- The fixed map layout (where the river and orchard are).
- Its own memory: last-seen contents of every cell and when it was last seen. Cells seen in the last K = 50 steps
  count as current. Memory is cleared at every episode reset. 7 robots × 25 cells cover at most a third of the
  19×28 map.

| Information | How it is derived |
| --- | --- |
| `o_pollution`, `o_apples` | Share of recently seen river / orchard cells that are dirty / hold an apple (pollution on the env's scale) |
| `o_river_cov`, `o_orchard_cov` | Share of river / orchard cells seen in the last K steps (how reliable the estimates are) |
| `agents_at_river`, `time` | Exact: reported positions, shared clock |
| Cleaning EMA (for access) | Exact: the beam's targets are inside the robot's own view |
| `o_clean_gap`, `o_growth` | From `o_pollution` |
| Apple pointer | Nearest apple seen by *any* robot in the last K steps, as an offset in the receiving robot's own frame |

The pointer passes on other robots' sightings, which a 5×5 robot cannot get any other way, so withholding it can
matter to a selfish agent. Withholding it is enforceable: the orchestrator decides what it sends.

## Conditions

| ID | Orchestrator sends | Question |
| --- | --- | --- |
| A3o | Observed suffix (6 values) | Does a realistic orchestrator change anything? |
| A3oP | + apple pointer to everyone | Is the pointer worth having? If not, withholding it cannot motivate |
| **A3oPg** | + apple pointer only while the robot's own cleaning EMA ≥ τ = 0.1 dirt cells/step | Do robots clean to earn it? |
| A3oPgs | Same, access set by another robot's cleaning (new permutation each episode) | Control for A3oPg: same access rate, no link to own behavior |
| A3oC | + "clean now" to 2 of 7 robots, rotating every 100 steps | Do selfish robots follow recommendations? |
| A3oT | + `o_clean_gap`, `o_growth` | Does seeing the threshold help? |
| A0 | Nothing | No-information baseline |
| A3 | All-knowing suffix | Upper bound: what does partial observation cost? |

All runs: 5×5 view, random start pollution U[0.2, 0.6], γ = 0.999, 3e8 steps, seed 0, 7 agents, individual
reward. Rewards and pollution rate unchanged.

Design notes:
- Pointer planes (4, constant over the image): access, has_target, row offset, column offset (divided by 28).
  All zero without access. The offset uses the same rotation as the image (tested in all 4 directions).
- τ = 0.1: under random behavior about 15% of agent-steps already have access (CPU smoke run), so robots can
  discover the link. Trained A3 robots clean about 0.05 per step, mostly by accident.
- `pointer_access_rate` and `clean_rate_assigned` / `clean_rate_unassigned` are logged in every condition
  (built-in controls: they show what a robot would get even when nothing is sent).

## Code (all options default off; the default env behaves exactly as before)

| Item | Where |
| --- | --- |
| Orchestrator memory `seen_item`, `seen_t`; `apple_pointer`, `pointer_gating`, `pointer_tau`, `pointer_shuffle`, `orchestrator_recent_steps` | `socialjax/environments/cleanup/clean_up.py` (`# 599J`) |
| Observed suffix values `o_*` | `suffix/global_state.py` |
| Conditions A3o, A3oP, A3oPg, A3oPgs, A3oC, A3oT | `suffix/conditions.py` |
| Metrics `pointer_access_rate`, `o_pollution_abs_err`, `gs_o_*` | `algorithms/IPPO/ippo_cnn_cleanup_suffix.py` |
| Tests | `tests/test_observed_orchestrator.py` (16); full suite 88 pass on CPU |

## Success criteria (fixed before the runs; 1 seed = a lead, not a finding)

- **Pointer value (A3oP vs. A3o):** higher `collective_return`. If not, A3oPg vs. A3oPgs cannot show anything.
- **Information as reward (A3oPg vs. A3oPgs, A3o):** `clean_hits_per_agent` clearly higher in A3oPg, and
  `pointer_access_rate` rising over training in A3oPg but not in A3oPgs. A cooperative outcome would also show
  pollution going back below 0.4 after first crossing it (`diag_rollout.py`) and higher return.
- **Recommendations (A3oC):** `clean_rate_assigned` clearly above `clean_rate_unassigned`, and the two equal in A3o.
- **Threshold (A3oT vs. A3o):** higher clean rate at start pollution near 0.4 (`diag_rollout.py` bins), or more
  recoveries below 0.4.
- **Cost of partial observation (A3 vs. A3o):** difference in return and cleaning; `o_pollution_abs_err` shows
  how far off the estimate is.
- Always report `equality`.

## Running

```bash
# pod: code from a git bundle (nothing is pushed), then the queue in tmux
cd /workspace/599J-Project && git pull /workspace/next.bundle reputation-ablations
tmux new -d -s q3 'MAX_HOURS=<hours the balance covers, minus 2> EST_3E8=110 bash experiments/exploratory/queue_observed_orchestrator.sh > /workspace/queue3.log 2>&1'
# laptop: copy runs every 10 min, final file-count check at ALL_DONE
mkdir -p results_local/runpod_2026-12-05 && nohup caffeinate -is bash experiments/sync_from_pod.sh <ip> <port> results_local/runpod_2026-12-05 queue3.log 24 >> results_local/runpod_2026-12-05/sync.log 2>&1 &
```

## Cost (RTX 3090 at $0.50/hr)

- Smoke stage about 10 min. Each job is estimated at 110 min (a 7×7 view took 125 min; the first job gives the real
  number). 8 jobs ≈ 15 h ≈ **$7.50**. Jobs run in priority order, so `MAX_HOURS` cuts the least important ones.
- The pod has no network volume: stopping it wipes the results. Copy them off first.
