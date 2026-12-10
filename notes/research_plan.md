# Shared State, Imperfect Reports: Can Information Alone Reduce Free-Riding in Cleanup and Commons Harvest?

Dec 1, 2026 · @Caleb Hsu

## Research question

**Does showing self-interested RL agents the true state of a shared resource, without changing their rewards, reduce free-riding in a public-goods dilemma (Cleanup) and a common-pool-resource dilemma (Commons Harvest)? And if it does, how does that benefit degrade as the reports get noisy, biased, or strategically manipulated?** The core experiment (A) takes about three days. The extension (C) runs only if A shows an effect.

**The real problem.** Many multi-agent systems are made of independently owned, self-interested agents sharing a resource: delivery robots from different companies on one sidewalk network, AI agents from different vendors on shared compute, EV chargers on one grid. A coordinator usually can't rewrite their objectives or control their actions. What it *can* control is what they see: dashboards, shared state, alerts. LLM/VLM orchestrators are increasingly placed in exactly that role. But real reports are imperfect. Sensors are noisy, humans are biased, and reporters may have their own incentives.

**The question, in two environments.** Agents earn reward only by eating apples. Apples regrow only while the river stays clean, and cleaning earns nothing directly, so selfish agents free-ride. We append a short **global-state suffix** (river pollution, apple count) to each agent's local observation and leave rewards untouched.

**Commons Harvest** is the common-pool contrast. Apples regrow only where enough remain nearby, so the dilemma is *restraint* (don't take the last apples), not *contribution* (pay to clean). The same suffix design applies, with Harvest's state instead of pollution. Running both lets us ask whether information helps restraint more than contribution.

- **A (core):** In both environments, does accurate shared state change cooperative behavior (cleaning in Cleanup, restraint in Harvest) and collective return compared with no information? Controls rule out architecture and input-statistics effects.
- **C (extension, gated on A):** A ladder of imperfect reports: random sensor noise → systematic bias → one self-interested agent that controls the report.
- **D (side, offline):** How accurately can an off-the-shelf VLM produce that report from agents' partial views? Where does its error fall on C's noise curve? And when the reported value contradicts what the VLM sees, does it notice the misinformation from context and shift to a more cautious strategy?

**Hypotheses (pre-registered):**

- **H1.** True-state suffixes raise cooperative behavior and collective return over the no-suffix, zero-padded and shuffled controls in both environments. The effect is larger with a smaller view radius. It is also larger in Harvest than in Cleanup: overharvesting damage is local and quickly visible, while cleaning's payoff is delayed and distant.
- **H2.** The benefit falls off monotonically as report noise σ grows.
- **H3.** Alarmist bias (overstated pollution) raises cleaning early, and that gain decays as agents learn the report doesn't match apple growth. Complacent bias (understated pollution) speeds up collapse.
- **H4.** A self-interested reporter learns to misreport, with no deception objective, in the direction that pushes others to clean. Its return share rises, equality falls, and other agents rely less on the suffix over training.
- **H5.** Given a running history of frames and reported values from C2/C3 rollouts, a VLM flags reports that contradict the visible river and recommends more cautious action, such as discounting the report or assigning a cleaner when uncertain. It does this more often as contradictions pile up in its context.

## Related work

Prior Cleanup work changes rewards. Prior signaling and adversarial-communication work doesn't test noisy or strategic *shared-state* reports in a pixel social dilemma. That gap is what this project tests.

| Work | Lever | Rewards changed? | Relation to this project |
| --- | --- | --- | --- |
| [Hughes et al. 2018](https://arxiv.org/abs/1803.08884); [Jaques et al. 2019](https://arxiv.org/abs/1810.08647) | Intrinsic inequity-aversion / social-influence reward | Yes | Hughes introduced Cleanup. Jaques is the standard reward-shaping comparison, and its message-channel ablations are related evidence |
| [Haupt, Christoffersen et al. 2023/2024](https://arxiv.org/abs/2208.10469) | Binding zero-sum reward transfers (contracts) | Yes | The mechanism alternative. Cite as what you'd need if information fails |
| [Lin et al. 2023](https://arxiv.org/abs/2305.06807) | Learned signaling to self-interested RL agents | No | Closest theory. Shows signals must satisfy obedience constraints to keep being followed |
| [Geng et al. 2025, L2M2](https://www.ijcai.org/proceedings/2025/12) | LLM assigns subtasks to RL agents | Yes (subtask reward) | Motivating architecture. Its agents are paid to comply, ours aren't |
| [Piatti et al. 2024, GovSim](https://arxiv.org/abs/2404.16698) | LLM agents managing a commons | n/a | LLM agents mostly fail to sustain shared resources. Supports the real-world framing |
| [Xue et al. 2022](https://arxiv.org/abs/2108.03803); [Blumenkamp & Prorok 2020](https://arxiv.org/abs/2008.02616) | Adversarial / manipulative communication | No | Closest to C3. Studied in cooperative tasks, not social dilemmas with a shared-state channel |
| [Guo et al. 2025, SocialJax](https://arxiv.org/abs/2503.14576) | JAX Cleanup + IPPO baselines | n/a | Infrastructure that makes a one-week timeline feasible |

## Setup

Every condition uses the same environment, network, PPO hyperparameters and training budget. Only the suffix values change.

**Environment.** SocialJax Cleanup and Commons Harvest, both with independent PPO and environment reward only. Start with N=2 agents and add N=5 only if a seed trains fast enough. Two view sizes, to vary partial observability: **7×7** (project default) and **5×5** (smaller). Both are egocentric windows. SocialJax's own default is 11×11. We use 7×7 so agents see only part of the river and orchard. We compare all conditions to our own A0 baseline, not to the paper curves.

**The suffix.** Each agent's local RGB window goes through a CNN. A short vector is concatenated onto the CNN features before the actor and critic heads:

`[river pollution fraction, apple count (normalized), # agents at river, time step]`

The time step is included in **every** condition, controls too. Pollution rises over an episode, so without it the true suffix would also be acting as a clock.

In Commons Harvest the suffix is `[fraction of apples remaining, # depleted patches, # agents in the orchard, time step]`. The C ladder perturbs the apple-stock value instead of pollution. A selfish reporter there might overstate the stock so others harvest more freely, or understate it to scare them off its patch. Run C in whichever environment shows the larger A effect, and in both if time allows.

**Conditions:**

| ID | Suffix values | Rules out / tests |
| --- | --- | --- |
| A0 | No suffix (plain IPPO) | Baseline |
| A1 | Zeros (time step only) | Gains from extra inputs or parameters |
| A2 | Shuffled: real values from a random step of a *different* episode | Gains from realistic input statistics alone |
| A3 | True current state | **Core test (H1)** |
| C1 | True + Gaussian noise, σ ∈ {0.05, 0.1, 0.2, 0.4} on pollution | Sensor noise (H2) |
| C2 | True ± 0.2 fixed offset ("alarmist" / "complacent") | Reporting bias (H3) |
| C3 | One agent sets the reported pollution within ±ε of truth via an extra action head, trained on its own reward | Self-interested reporter (H4) |
| D | Offline only: VLM estimates pollution and apples from the union of agents' views | Is a VLM a usable sensor? Its error maps onto C1's σ. Second test (H5): fed C2/C3 rollouts as a frame + report history, does it detect misinformation and recommend caution? |

The σ and offset values are starting points. Calibrate them on day 1 against the typical range of pollution fraction.

**C3 details.** Every agent sees the same reported value. That includes the reporter, which also gets the true value privately. The ε bound keeps lies plausible: with no bound they'd be trivially detectable. If time allows, run an anonymous vs. attributed report (sender ID visible) to see whether identity alone protects the channel.

## Metrics

There are two primary metrics, **collective return** and **cleaning rate**, both fixed before any runs. In Harvest, restraint replaces cleaning rate as the behavioral metric. The rest explain the result rather than define success.

| Metric | Definition | Role |
| --- | --- | --- |
| Collective return | Sum of agents' episode returns ÷ episode length | Primary |
| Cleaning rate | Successful clean-beam hits on polluted cells per agent per 1,000 steps | Primary |
| Equality | 1 − Gini of per-agent returns | Key for C3: manipulation can raise efficiency while concentrating reward |
| Time-to-collapse | First step after which apple regrowth stays at 0 for k steps | Sustainability |
| Value explained variance | 1 − Var(G − V(o)) / Var(G), with vs. without suffix | Tests whether the suffix helps agents predict their own future return |
| Suffix reliance | Return drop when a trained policy's suffix is zeroed or shuffled at test | Whether agents actually use the signal. For C3, tracked over training as "trust" |
| Honesty gap (C3) | Mean of (reported − true) pollution over training | Whether misreporting emerges, and in which direction |
| VLM error (D) | MAE of VLM-estimated pollution vs. truth on \~1–2k held-out frames | Places the VLM on the C1 noise curve |
| Misinformation detection (D) | Share of contradicting reports the VLM flags, false-flag rate on honest reports, and how often it recommends caution (e.g., assign a cleaner) as a function of how many contradictions are in its context | Tests H5: in-context skepticism toward the channel |
| Restraint (Harvest) | Share of apple picks that take one of the last apples in a patch (picks that stop regrowth), per agent | Primary cooperation behavior in Harvest, the counterpart of cleaning rate |

**Statistics.** At least 5 seeds per condition, 10 if the day-1 timing allows. Report IQM with 95% stratified-bootstrap CIs ([rliable](https://arxiv.org/abs/2108.13264)), over the last 10% of training.

## One-week plan

The week turns on the day-3 gate. If true state beats both controls, the C ladder runs. If not, days 4–5 go into making the null result solid, which is a publishable finding by itself ("selfish learners free-ride even with perfect information").

&#91;embedded content: One-week plan · 4 stages, 3 gates\]

With agentic coding, the plan assumes SocialJax runs out of the box and the suffix is a few lines in the network. The real bottleneck is GPU time. Do the day-1 timing before committing to N=5 or 10 seeds.

| Risk | Early signal | Fallback |
| --- | --- | --- |
| Runs too slow for 5+ seeds × all conditions | Day-1 seed timing | Drop N=5, then the smaller view radius. Keep A0–A3 in both environments |
| A is null | A3 ≈ A1/A2 on day 3 | Run the null analysis (bigger N contrast, value explained variance) and skip C |
| A3 gain is just a clock effect | A1 (time step only) matches A3 | That's why time is in every condition. Report it honestly |
| C3 reporter never learns to lie | Honesty gap ≈ 0 | Widen ε or give the reporter an extra reward share. Either way, report that misreporting didn't emerge at that bound |
| VLM can't read grid frames | High MAE in D | Report it as a finding. A VLM report that noisy sits at the high-σ end of C1 |

## Future work

Out of scope this week. Each is roughly a week or more on its own:

- Stag Hunt (coordination game) as the positive control. Information should fix coordination failures but not incentive failures, so a null result here would point to a pipeline problem. Melting Pot has a Stag Hunt substrate; check whether SocialJax has one.
- VLM in the training loop (or a translator distilled from it), plus fine-tuning the orchestrator as a learned information designer.
- Role recommendations ("agent 2: clean") as a coordination signal, instead of state reports.
- Reward-changing baselines: contracts, social influence, L2M2-style subtask rewards.
- Defenses for the reporting channel: cross-checking overlapping views, reputation, costly reports.
- Coins as a fast 2-player sanity check of the suffix pipeline.

## Sources

ArXiv links for Hughes 2018, Jaques 2019 and rliable are from memory. Check them before citing.

- [Hughes et al. 2018, Inequity aversion improves cooperation in intertemporal social dilemmas](https://arxiv.org/abs/1803.08884)
- [Jaques et al. 2019, Social Influence as Intrinsic Motivation for Multi-Agent Deep RL](https://arxiv.org/abs/1810.08647)
- [Haupt, Christoffersen et al., Formal Contracts Mitigate Social Dilemmas in MARL](https://arxiv.org/abs/2208.10469)
- [Lin et al. 2023, Information Design in Multi-Agent RL (NeurIPS)](https://arxiv.org/abs/2305.06807)
- [Geng et al. 2025, L2M2 (IJCAI)](https://www.ijcai.org/proceedings/2025/12)
- [Piatti et al. 2024, Cooperate or Collapse / GovSim](https://arxiv.org/abs/2404.16698)
- [Xue et al. 2022, Mis-spoke or mis-lead: Robustness in Multi-Agent Communicative RL (AAMAS)](https://arxiv.org/abs/2108.03803)
- [Blumenkamp & Prorok 2020, The Emergence of Adversarial Communication in MARL](https://arxiv.org/abs/2008.02616)
- [Guo et al. 2025, SocialJax (ICLR 2026)](https://arxiv.org/abs/2503.14576) · [code](https://github.com/cooperativex/SocialJax)
- [Agarwal et al. 2021, rliable](https://arxiv.org/abs/2108.13264)
