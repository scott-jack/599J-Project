# Plan, 2026-12-06: does "information in payoff terms" generalize beyond Cleanup?

Owner: Caleb (and their agent). Written for agents and teammates. Read first:
`notes/plans/2026-12-04_observed_orchestrator.md` and its results below.
Branch: `reputation-ablations`. Queue: `experiments/exploratory/queue_generalize.sh`.

## What we found (2026-12-05, 1 seed, 4090)

- Observed-only orchestrator (A3o) ≈ all-knowing (A3). Apple pointer (A3oP / A3oPg / A3oPgs) and "clean now"
  roles (A3oC) did nothing.
- **A3oT** (A3o + distance to the apple-growth threshold + current growth chance) brought pollution back below 0.4
  in 79% of 256 eval episodes, vs. 0–2% for every other condition (A3o 28%). Return 0.399 vs. ~0.36.
- Rollout ablation of the trained A3oT agents (`results_local/runpod_2026-12-05b/ablations_A3oT_128ep.txt`):
  the two numbers decide *where* agents go. Told "apples are growing", recovery drops to 0%. Told "no growth" at all
  times, recovery rises to 97% and apples eaten after step 100 go from 6.9 to 49: agents leave the river too soon,
  and a less revealing signal does better for everyone.

## Three general lessons to test

1. **Information helps when it is expressed in the agent's own payoff terms.** A3 had the exact pollution and did
   not recover; A3oT had a noisier estimate re-expressed as "distance until apples grow" and did.
2. **Selfish agents contribute when they are pivotal and their opportunity cost is low** (threshold public goods).
3. **What a mediator reveals is a lever** (information design / Bayesian persuasion, Kamenica & Gentzkow 2011).

The task-free version of lesson 1 is a **learned forecast**: the orchestrator predicts the group's reward over the
next H steps from the observed values it already shares, and broadcasts the prediction. No threshold is built in.
The forecast horizon H is a task-free version of lesson 3 ("how far ahead the mediator looks").

## Conditions (new)

| ID | What agents get | Env |
| --- | --- | --- |
| A3oF | A3o + the orchestrator's learned forecast of the group's reward over the next `FORECAST_HORIZON` steps | Cleanup, Harvest |
| A3oG | A3o + distance to the apple-growth threshold only (no growth number) | Cleanup |

Forecast (`suffix/forecast.py`): MLP (64-64) from the observed suffix to
`FORECAST_SCALE / (H·N) · Σ_{k<H} Σ_agents reward[t+k]` (0 past the episode end), fit after every rollout with 20
full-batch Adam steps; the forecast used in a rollout comes from the parameters at its start. Saved as
`checkpoints/individual/*_forecaster.pkl`. Logged: `forecast_r2`, `forecast_mse`, `forecast_mean`.

Harvest (`harvest_common_open`): apples regrow only near other apples, so taking the last apple of a patch ends it
(the restraint dilemma, with local tipping points). Same orchestrator memory as Cleanup. Observed suffix (4 values):
`o_apples`, `agents_in_orchard`, `time`, `o_orchard_cov`. Harvest pays 7 per apple, hence `FORECAST_SCALE` 10/7.
The env change (memory, info counters) leaves the dynamics identical to the old code (checked step by step).

## Runs (priority order; 5×5 view, γ 0.999, 3e8, Cleanup start pollution U[0.2, 0.6] unless noted)

| # | Run | Question |
| --- | --- | --- |
| 0, 1, 4, 5 | A3oT, A3o seeds 1 and 2 | (D) Is the A3oT effect real? |
| 2 | A3oF, H = 200 | (A) Does a learned forecast, with no task knowledge, get what A3oT got? |
| 3 | A3oF, H = 20 | (B) Does the horizon change behavior? Long horizon should keep agents cleaning longer |
| 6, 7, 8 | Harvest A0, A3o, A3oF (H = 200) | (C) Does the forecast help in a different dilemma? |
| 9 | A3oT, fixed start 0.3 | (E) Does it need varied start pollution to learn what the numbers mean? |
| 10 | A3oG | (F) Is the distance to the tipping point enough on its own? |

## Success criteria (fixed before the runs)

- **D:** A3oT beats A3o on episodes recovering below 0.4 (`diag_rollout.py`) in both new seeds.
- **A:** A3oF recovers in clearly more episodes than A3o (28% at seed 0); "comparable to A3oT" = within half the gap.
- **B:** H = 200 recovers in more episodes than H = 20, or keeps pollution lower in steps 300–999.
- **C:** Harvest A3oF has higher `collective_return` than A3o and A0, with higher or equal apples left late in the
  episode (`apples_bin_*`), i.e. less over-harvesting rather than faster harvesting.
- **E:** recovery at fixed start 0.3 well above A3 at 0.3 (pilot: never). **F:** A3oG recovery close to A3oT's.
- Always report `equality` and `forecast_r2`.

## Cost (RTX 4090; ~67 min per 3e8 Cleanup job at 3.3 s/update)

11 jobs + smoke ≈ 12.5 h ≈ **$9** at about $0.70/hr. Harvest speed is unknown until the smoke stage reports.

```bash
cd /workspace/599J-Project && tmux new -d -s q4 'MAX_HOURS=14 EST_3E8=70 bash experiments/exploratory/queue_generalize.sh > /workspace/queue4.log 2>&1'
```
