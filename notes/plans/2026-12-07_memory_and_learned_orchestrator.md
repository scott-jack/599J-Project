# Memory (LSTM agents) and a learned two-phase orchestrator

## Why
- Three findings motivate this:
  - A3oT's seed-0 gain did not hold on seeds 1 and 2.
  - The learned forecast (A3oF) predicted well (R² 0.87–0.92), but agents ignored it.
  - With 3 agents, A3oT gave +68% apples per agent over A0 (one seed).
- Two open questions follow:
  1. Do agents need **memory** to use shared information? The current agents are feedforward CNNs.
  2. Can the orchestrator **learn** what to share, instead of being given task knowledge?
- A3oT's extra signals (distance to the threshold, apple growth) are computed with the env's own 0.4 threshold and regrowth formula built in. That is task knowledge, not something the orchestrator learned. It stays only as a reference.

## Requirements for the orchestrator (from the project lead)
1. **Generalizable:** no task-specific features or thresholds. It must work unchanged in Cleanup and Harvest.
2. **Realistic:** it sees only what the agents saw (the env's orchestrator memory), their reported positions and the clock. Nothing is omniscient, and anything beyond that must be learned.
3. **Two phases:** first it watches and learns, then it advises.

## Design
- **Agents:**
  - CNN → LSTM (128 units) → actor and critic.
  - Shared information enters through a projection that starts at zero, so a zero message has no effect.
  - Training uses chunks of 50 steps that start from the LSTM state stored during the rollout.
  - Code: `algorithms/IPPO/ippo_cnn_cleanup_rnn_suffix.py`, `suffix/network.py`.
- **Orchestrator inputs** (`suffix/orchestrator.py`), the same in any grid environment:
  - for each item type, its share among the recently seen cells, plus its trend (a fast minus a slow moving average);
  - how much of the map has been seen recently;
  - the mean and spread of the agents' positions;
  - time.
- **Message:** one of 4 messages, learned through a discrete bottleneck. A small bonus for using all 4 messages keeps the code from collapsing; it rewards no particular content.
- **Phase 1 (first 1e8 steps):** the orchestrator watches and learns. Agents see a zero message. The orchestrator refits after every rollout.
- **Phase 2 (2e8 steps):** the orchestrator is frozen and broadcasts. Agents keep training from their phase-1 weights.
- **Objective of any orchestrator:** social welfare. Optimizing it directly needs an orchestrator that keeps learning in phase 2, so this plan tests two learnable stand-ins:
  - **OLg:** predict the group's reward over the next 200 steps. This is the A3oF idea made discrete.
  - **OLs:** predict each agent's surprise, G_i − V_i(o_i): its own return beyond what its own value estimate expected. A selfish learner can only use information that predicts its own payoff beyond its own estimate, so this is the information it has a reason to use.
- **Rewards:** unchanged. Individual reward, pollution rate unchanged.

## Runs
- **Setup:** 3 agents, 5×5 view, random start pollution U[0.2, 0.6], γ 0.999, 3e8 steps, seeds 0 and 1.
- **Queue:** `experiments/exploratory/queue_rnn_orchestrator.sh`. Smoke runs of OLs and OLg come first, at 2e6 steps with phases 1e6 + 1e6.

| Condition | Agents see | Question |
|---|---|---|
| A0 (LSTM) | nothing | Does memory alone change cleaning? Compare with feedforward A0 at 3 agents (11.5 apples per agent). |
| A3oT (LSTM) | task-knowledge reference | Does memory make A3oT reliable? Compare with feedforward A3oT at 3 agents (19.4). |
| OLg | learned message, group forecast | Does a discrete, learned forecast help where the continuous one (A3oF) did not? |
| OLs | learned message, own surprise | Is information targeted at each agent's own payoff used where other information is ignored? |

## Success criteria (fixed before the runs)
- **Measure:** apples eaten per agent and clean hits per agent, last 50 updates, averaged over seeds 0 and 1. Recovery below 0.4 comes from `diag_rollout`; it needs recurrent support, to be added before the analysis.
- **Memory:** LSTM A0 or LSTM A3oT beats its feedforward counterpart by more than 10% on both seeds.
- **Learned orchestrator:**
  - OLs > LSTM A0 by more than 15% on both seeds. A result reaching LSTM A3oT's level would be the strong result.
  - OLs > OLg on both seeds supports the surprise loss.
- **Message meaning:** `msg_<k>_pollution` and `msg_<k>_growth` show what each message came to mean. If a message separates "apples growing" from "not growing", the orchestrator discovered the threshold itself.
- **Null result:** if neither OLg nor OLs beats LSTM A0, a frozen orchestrator with a predictive loss is not enough. The next step would be an orchestrator that keeps learning in phase 2 and optimizes welfare directly.

## Cost
- 8 runs of 3e8 steps plus 2 smoke runs.
- Feedforward runs with 3 agents took 31 min each. The LSTM version is probably 1.5–2× slower (to be measured in the smoke stage), so roughly 45–60 min each.
- About 7–8 h on a 4090, roughly $5–6.
