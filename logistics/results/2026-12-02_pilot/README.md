# Pilot results, 2026-12-02: A0 vs. A3 on Cleanup (1 seed)

Status: **A3 did not cause cooperation in this pilot.** One seed per condition, so it shows a direction only.
For the next agent: read this file, then `logistics/research_plan.md` and `logistics/HANDOFF.md`. Pod details: `logistics/RUNPOD.md`.

## Question

The team decided to run A3 early: does a global-state observation (no reward change) make selfish IPPO agents
clean the river? If it does, extend it. If it does not, discuss a pivot. A0 is the matching baseline.

## Setup (both runs)

| Item | Value |
| --- | --- |
| Env | SocialJax Cleanup, `--env cleanup_suffix`, 7 agents, 1000-step episodes, 7x7 view |
| Start pollution | 0.3 (`initial_dirt_fraction`; upstream map starts at 0.47, which gives 0 reward) |
| Pollution rate, reward | unchanged from upstream. Individual reward (+1 per apple) |
| Algorithm | IPPO, separate network per agent, 1e8 env steps (390 PPO updates), default hyperparameters (`ippo_base.yaml`) |
| A0 | image only |
| A3 | image + 4-number suffix: pollution, apple fraction, fraction of agents near the river, episode time |
| Code | commit `150e39c`, clean tree. Seed 0. RTX 4090, about 35 min per run |
| Raw outputs | Andrew's laptop: `results_local/runpod_2026-12-02/runs/*pilot1e8*` |

Env facts that matter here: apples regrow only while pollution (dirt / 167 cells) is below 0.4. The max pollution is 0.88.

## Files here

- `pilot_A0_vs_A3.png`: training curves (A0 blue, A3 orange).
- `7-agents_A0_seed-0_frames-250.gif`, `7-agents_A3_seed-0_frames-250.gif`: first 250 steps of one episode with the final policies.
- `diag_rollout_output.txt`: output of `scripts/diag_rollout.py` (128 new episodes per condition from the final checkpoints, plus A3 suffix ablations).

## Results

Training metrics, mean of the last 20 updates:

| Metric | A0 | A3 |
| --- | --- | --- |
| Apples per agent per episode | about 93 | about 94 |
| Collective return (apples per step, all agents) | 0.648 | 0.660 |
| Clean actions per agent per episode | 86 | 101 |
| Mean pollution in the episode | 0.793 | 0.744 |
| Fraction of steps with pollution >= 0.4 | 0.915 | 0.915 |
| Critic explained variance | 0.93 | 0.97 |

Per-episode diagnostic (128 episodes each, final policies):

| | A0 | A3 |
| --- | --- | --- |
| First step with pollution >= 0.4 | step 86 (73–107) | step 86 (73–107) |
| Episodes that ever go back below 0.4 after that | 0 / 128 | 0 / 128 |
| Lowest pollution after step 300, any episode | 0.82 | 0.437 |
| Apples on the map after step 300 | about 0 | 0 |
| Fraction of agents near the river, steps 300–999 | 0.15 | 0.46 |
| Clean-action rate (of all actions), steps 300–999 | 0.093 | 0.114 |

A3 ablation (one suffix input fixed, steps 300–999):

| A3 input | Near river | Pollution |
| --- | --- | --- |
| True suffix | 0.46 | 0.82 |
| Pollution fixed at 0.88 | 0.48 | 0.80 |
| Pollution fixed at 0.20 (fake clean river) | 0.33 | 0.86 |
| Apples fixed at 0.30 (fake apples present) | 0.36 | 0.85 |
| Time fixed at 0.05 (fake early episode) | 0.25 | 0.88 |

## Interpretation

1. **The same episode shape in both conditions.**
   - Apples grow only in the first about 86 steps, while pollution is below 0.4.
   - All the reward (about 93 apples per agent) comes from that window.
   - After it, pollution stays above 0.4 for the rest of the episode, and no agent earns more reward.
2. **A3 agents never made the river clean enough for apples.**
   - No A3 episode returned below 0.4 after the first crossing.
   - So the agents never saw a reward for cleaning, and PPO had no gradient toward it.
3. **"A3 agents stay near the river" is mostly not about the river.**
   - The river zone (within 2 cells of river or dirt cells) covers about 49% of the non-wall cells. 0.46 is near what random spreading gives.
   - The A0 agents are the unusual ones: they wait in the orchard (0.15) for apples that never come.
   - The ablation shows that A3 agents use the suffix to decide whether waiting in the orchard is worth it.
   - Inputs that say "apples could still come" (early time, clean river, apples present) send them back toward the orchard.
   - The clean-action rate hardly changes with the suffix. A3 pollution is lower only because spread-out agents hit some dirt with beams they fire anyway.
4. **A3 has a better critic (0.97 vs. 0.93).** This is expected: time and pollution predict the remaining reward. It is not evidence of cooperation.
5. **Conclusion for the research question.** With this setup, global-state information alone does not solve the credit-assignment problem.
   - To get below 0.4, several agents must clean for a long time before any apple grows.
   - No single selfish agent sees that payoff, so none learns it.
   - This matches the SocialJax paper (about 0 return for individual-reward IPPO on Cleanup).

## Limits

- 1 seed per condition. A small A3 effect can't be ruled out, but a different seed is unlikely to close a gap from 0.8 to 0.4.
- Default hyperparameters (no tuning). Entropy coefficient 0.01.
- The "near the river" zone definition (radius 2) is coarse. See `suffix/global_state.py`.

## Open options (team decision, not started)

1. Make the threshold reachable by a few agents: fewer agents, a lower pollution rate, or a lower start pollution.
   Andrew said on 2026-12-02 not to change the pollution rate yet, and never to change or shape the reward.
2. Report the negative result with more seeds (for example 3 seeds of A0 and A3, about 35 min each on a 4090), plus the A1 (time-only) control.
3. Pivot the project idea.
