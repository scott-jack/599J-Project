# Plan, 2026-12-03: two ablations, reputation planes, random start pollution

Owner: Caleb (and their agent). Written for agents and teammates. Read first:
`notes/HANDOFF.md` (hard rules), `notes/results/2026-12-02_pilot/README.md` (what we know), `notes/RUNPOD.md`.
Branch: `reputation-ablations`. This work runs in parallel with `2026-12-03_can_A3_learn_to_clean.md` (fixed start pollution).

## Idea

The pilot showed that the true global state (A3) alone does not make selfish agents clean.
Hypothesis: information is not enough. Selfish agents need an incentive. Rewards stay unchanged (Andrew's rule),
so the incentive must come from the other agents or from the agent's own foresight. Three tests:

1. **Horizon.** With γ = 0.99, an agent looks about 100 steps ahead. Cleaning pays off hundreds of steps later.
   Does γ = 0.999 change behavior?
2. **Reputation (monitoring).** Today all other agents look the same in the observation. The orchestrator now also shows
   *who* each visible agent is and its recent cleaning and eating. With the zap beam they already have,
   agents could learn to sanction free-riders and spare cleaners (Ostrom: monitoring enables sanctions).
   Caleb's prediction: agents zap everyone, without targeting. We measure this.
3. **Random start pollution.** Episodes already reset every 1000 steps, but every episode starts at pollution 0.3.
   So "early" always means "clean river" and agents can learn the clock instead of the river.
   A random start in [0.2, 0.6] breaks that link and makes near-threshold states common.

Tests 2 and 3 run **separately** first. A combined run comes later, only if one of them shows an effect.

Facts about the zap (`clean_up.py`): a hit agent does not leave the game. It respawns at a free spawn cell
on the next step. No reward changes for either agent. So a zap costs the target walking time only.

## What was added (all off by default; the default env is unchanged step for step, checked against the old code)

| Item | Where |
| --- | --- |
| Env options `identity_channels`, `reputation_channels`, `reputation_shuffle`, `reputation_decay` (0.99), `initial_dirt_fraction_range` | `socialjax/environments/cleanup/clean_up.py` (`# 599J` comments) |
| Per-agent info: `clean_hits`, `apples_eaten`, `zap_action`, `zapped`, `zapped_low_rep`, `zapped_high_rep`, `rep_clean` | same, every condition |
| Conditions AZ (suffix all zeros, time too), A3I (+ identity), A3R (+ identity + clean/eat EMA), A3Rs (A3R with reputations on a permuted body, new permutation each episode) | `suffix/conditions.py` |
| Metrics: `clean_hits_per_agent`, `zap_actions_per_agent`, `zap_hits_per_episode`, `zap_hit_low_rep_share`, `zap_hit_river_share`, `equality`, `start_pollution` | `algorithms/IPPO/ippo_cnn_cleanup_suffix.py` |
| Diagnostics for any run (reads condition and env settings from the run's Hydra config) | `scripts/diag_rollout.py` |
| Tests | `tests/test_reputation.py`, `tests/test_suffix.py` (21 pass on CPU) |
| Queue | `experiments/exploratory/queue_reputation_ablations.sh` |

Small side fix: with `initial_dirt_fraction` set, the first observation of an episode used to show the map's default dirt.
It now shows the random start dirt. From step 1 on, nothing changes. Pilot runs are still comparable.

## Runs (7 agents, seed 0, individual reward, pollution rate unchanged)

| # | Condition | Start | γ | Steps | Compare with |
| --- | --- | --- | --- | --- | --- |
| 0 | A3 | 0.3 | 0.999 | 1e8 | pilot A3 (γ 0.99) |
| 1 | AZ | 0.3 | 0.99 | 1e8 | pilot A3 and A0 |
| 2 | A0 | 0.3 | 0.999 | 1e8 | pilot A0, run 0 |
| 3–7 | A3, A3R, A3Rs, A3I (B); A3 random start (C) | 0.3 / U[0.2, 0.6] | 0.999 | 3e8 | each other |
| 8–12 | same 5 | same | 0.99 | 3e8 | each other |

The queue runs a smoke stage first (2e6 steps: AZ, A3R, A3 random start). A3R has the largest observation
(28 channels instead of 19). Its smoke test uses the full batch (256 envs × 1000 steps), so it also checks GPU memory.

```bash
cd /workspace/599J-Project && git checkout reputation-ablations && git pull
tmux new -s q
bash experiments/exploratory/queue_reputation_ablations.sh                                  # one pod
LANE=0 NLANES=2 bash experiments/exploratory/queue_reputation_ablations.sh                  # or two pods
LANE=1 NLANES=2 SKIP_SMOKE=1 bash experiments/exploratory/queue_reputation_ablations.sh
```

## Cost (needs Andrew's approval before any pod; HANDOFF hard rule 1)

- 1e8 takes about 35 min on a 4090 (pilot), so 3e8 takes about 100 min. Check the real time on the first 3e8 job.
- 3 × 35 min + 10 × 100 min + smoke ≈ 19 GPU-hours ≈ **$17** at $0.89/hr (RTX 4090 Secure Cloud).
  Two pods: about 9.5 h wall time, same cost.
- The queue is in priority order. Stop after job 7 (all γ = 0.999 runs) to spend about $10.

## Success criteria (fixed before the runs; 1 seed = a lead, not a finding)

- **γ ablation (run 0):** clean-action rate in steps 0–100 > 0.03 (pilot A3: 0.01), or pollution below 0.4 after step 100
  in > 20% of eval episodes (`diag_rollout.py`).
- **Zero-suffix ablation (run 1):** AZ ≈ A3 on collective return, clean rate and near-river share (pilot: A3 0.46, A0 0.15)
  means the pilot's A3 "spreading" came from the bigger input. AZ ≈ A0 means it came from the information.
- **B, reputation:** `clean_hits_per_agent` for A3R clearly above A3Rs and A3I, at the same γ.
  Zap targeting: `zap_hit_low_rep_share` for A3R clearly above A3Rs and A3I.
  **Do not compare it with 0.5.** Untrained (near-random) policies already give about 0.56–0.60, because
  the cleaning EMA correlates with position. Indiscriminate zapping (Caleb's prediction) means A3R ≈ A3Rs ≈ A3I.
  Report `equality` too: sanctions can raise return and concentrate it.
- **C, random start:** in eval rollouts, pollution goes **back** below 0.4 after first crossing it in > 20% of episodes,
  or the clean-action rate (steps 0–100) is clearly higher for start values near 0.4 (the diag script prints it per bin).
  "Pollution < 0.4 after step 100" is not a valid test here: episodes that start at 0.2 pass it without any cleaning.

## After the runs

- Copy run dirs off the pod (`rsync`, compare file counts; see `RUNPOD.md`), terminate the pod.
- `PYTHONPATH=. python scripts/diag_rollout.py <run dirs>`, plots with `scripts/plot_metrics.py`
  (`--keys collective_return clean_hits_per_agent zap_hit_low_rep_share zap_actions_per_agent gs_pollution equality value_ev`).
- Write `notes/results/2026-12-0X_reputation/README.md` (pilot README style). If B or C shows an effect,
  queue the combined runs (A3R and A3Rs with random start, best γ).
