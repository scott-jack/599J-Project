# Reputation block: is knowing who cleans enough?

**Question.** With rewards unchanged, does showing every agent who has recently cleaned and who has recently eaten let selfish agents sustain the commons? And does it add anything to shared river information?

**Why it matters for the paper.** Shared river information is Ostrom's monitoring of the *resource*. Reputation is monitoring of *behaviour*: each agent's recent conduct is visible to the others. In Cleanup, agents can zap one another (the zapped agent is removed for a few steps), so reputation could support sanctioning, another of Ostrom's design principles, without any change to rewards. The Perolat et al. (2017) commons was saved by exclusion via zapping; here we ask whether zapping becomes targeted at free-riders once behaviour is visible.

## Design (2 × 2, 3 seeds per new cell)

| | Real reputation | Shuffled reputation (control) | No reputation (existing) |
| --- | --- | --- | --- |
| Nothing shared | A0R | A0Rs | A0-noinv, validation row 0, 6 seeds |
| Shared river information | A3-tR | A3-tRs | A3-t-noinv, validation row 0, 6 seeds |

- **Reputation** = identity planes (one image plane per agent, so agents can tell each other apart) plus 2 planes holding each visible agent's recent cleaning and recent eating, on that agent's cell. Each is an exponential moving average with about a 100-step memory, clipped to [0, 1]. The agent's own reputation is included.
- **Shuffled reputation** = the same planes, but the values belong to a different agent (a random permutation drawn every episode). Same input statistics, no link to behaviour.
- **Setting** = validation row 0: 7 agents, start pollution U[0.40, 0.50] at every reset, 7×7 view, γ 0.99, 1e8 steps, apple counters hidden, individual reward.

## What each comparison answers

- A0R vs A0-noinv and A0Rs: is reputation alone enough? (Real vs shuffled isolates the content.)
- A3-tR vs A3-t-noinv and A3-tRs: does reputation change the information outcome, for example its fairness (the cleaner eats about a third as much as the others)?
- Zap targeting (training metrics): `zap_hit_low_rep_share` is the share of zap hits landing on agents whose cleaning is below the median. About 0.5 = indiscriminate; well above 0.5 = free-riders are targeted.

## Caveat

The eating plane on the agent's own cell shows its own recent eating. That partly reintroduces the private signal the hidden apple counter removes (a short moving average, not a cumulative count). If reputation runs behave like the counter-visible runs, this is a candidate explanation.

## Running

`NLANES=3 LANE=k bash experiments/queue_reputation.sh` on three pods (k = 0, 1, 2): 4 runs per pod, about 2 hours plus evaluation. 12 runs, about 6 GPU-hours. Smoke stage (A0R and A3-tRs at 2e6 steps) on lane 0 only. Outputs: `eval/eval_rep_laneK.json` and `eval/zap_rep_laneK.txt`.
