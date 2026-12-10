# Cleanup results so far: information alone lets IPPO-IR agents keep the river clean (draft for co-authors)

Status 2026-12-06. Andrew's part of the project (Cleanup, Experiment A). Sources: `notes/results/*/README.md`.
All numbers are **apples per episode summed over 7 agents** (reward / 7) unless stated. Citations are from memory:
check them before they go in the paper.

---

## 1. The line for the paper (one paragraph)

Prior work says that self-interested learners in Cleanup do not clean the river. Hughes et al. (2018) and Jaques
et al. (2019) fix this by changing the reward (inequity aversion, social-influence reward). SocialJax (Guo et al.,
2025) reports about zero return for independent PPO with individual reward (IPPO-IR) on Cleanup. We keep the reward
and the learning algorithm unchanged, and change **only what the agents observe**. When agents see a short vector of
true global state (pollution, apple stock, agents near the river) and do **not** see a private "clock" (episode time
or their own apple count), stock IPPO-IR agents hold the river below the apple-growth threshold for the whole episode
in **6 of 6 seeds** (997 apples per episode on average, vs. 41 for the same agents without the suffix: about 24x).
The learned outcome has the structure of the **pure-strategy Nash equilibrium of a volunteer's dilemma**: exactly one
agent becomes a full-time cleaner, the other six only eat, and which agent volunteers is decided by symmetry breaking
during training. The cleaner earns about 35% of what an eater earns, but about 9x what it would earn if nobody cleaned.
So it cleans out of self-interest, and a second cleaner does not pay for itself.

---

## 2. Methods

### 2.1 Environment

SocialJax Cleanup (JAX port of the Hughes et al. 2018 substrate), upstream commit `67383704`. 7 agents, 1000-step
episodes, 9 actions (4 moves, 2 turns, stay, zap beam, clean beam).

- Apples grow only while pollution (dirt cells / 167 river cells) is below 0.4. Growth rate falls linearly to 0 at 0.4.
- Dirt spawns with p = 0.5 per step from step 50 (upstream default, unchanged).
- **Individual reward** (`shared_rewards=False`): an agent is paid only for apples it eats. Cleaning pays nothing
  directly. The env pays 7 per apple (1 x N); we report apples.

Changes from upstream, the same in every condition:

| Setting | Upstream | Ours | Why |
| --- | --- | --- | --- |
| Start pollution | 0.47 (79 dirt cells) | **0.42** (70 cells, random positions per reset) | At 0.47 random agents almost never see an apple (no learning signal). At 0.42 random agents reach apple growth in 54% of episodes |
| View | 11x11 | 7x7 egocentric | Agents see only part of the river and the orchard |
| Parameters | shared | **one network per agent** | Truly independent learners |
| Reward | common (config default) | individual | The social dilemma |

Dirt spawn rate check (scripted, perfect-aim agents, no learning): at p = 0.5, one cleaner holds the river in 66% of
episodes and two hold it in 100%. So at the default rate **one volunteer is (nearly) enough**: this is what makes the
game a volunteer's dilemma rather than a threshold public good needing many contributors.

Known upstream env bug (kept, same in all conditions): an agent at the map edge can zap itself and respawn at a spawn
cell. One N = 3 cleaner uses it as a teleport. Must be mentioned in the paper.

### 2.2 Learning algorithm

Stock SocialJax IPPO, no changes to PPO or its schedule (for comparability with prior work): 1e8 env steps, 256
parallel envs x 1000-step rollouts (390 updates), LR 5e-4 linear anneal to 0, Adam, $\gamma = 0.99$,
GAE $\lambda = 0.95$, clip 0.2, entropy 0.01, 2 epochs, 500 minibatches. Network per agent: CNN (32-5x5, 32-3x3,
32-3x3) -> Dense 64; the suffix is concatenated after the Dense 64; actor and critic heads Dense 64. One run takes
about 25 min on an RTX 4090.

### 2.3 Observation conditions (the only thing we change)

The **suffix** is a short vector of true global state appended to each agent's CNN features:

| Index | Name | Definition |
| --- | --- | --- |
| 0 | pollution | dirt cells / 167 (the quantity the env uses for apple growth) |
| 1 | apples | apples on the map / apple-capable cells |
| 2 | agents_at_river | fraction of agents within 2 cells of the river |
| 3 | time | step / 1000 |

A key finding during the study (section 3.2): the stock Cleanup observation already contains a **private clock**,
each agent's own apple count for the episode (obs channels 16-17), plus other agents' "has eaten" flags (channel 15).
So we also vary whether these channels are visible.

| Condition | Suffix | Time in suffix | Apple-count channels | Role |
| --- | --- | --- | --- | --- |
| A0 | none | - | visible | Stock IPPO-IR baseline |
| A3 | 4 values | yes | visible | Global state (first design) |
| A3-t | 4 values, time = 0 | no | visible | A3 without time |
| A0-noinv | none | - | hidden | Control: clocks hidden, no information |
| A3-noinv | 4 values | yes | hidden | Control: information + time clock |
| **A3-t-noinv** | 4 values, time = 0 | no | hidden | **Main: information, no clock** |

Explored and dropped (1 seed each): A5a (a personal "designated cleaner" bit; ignored by the policy) and A3-t-hunger
(A3-t-noinv plus recent-eating trackers; no gain over A3-t-noinv).

### 2.4 Metrics and probes

- **River held**: late pollution (mean of episode tenths 6-10) < 0.4, measured over the last 10 PPO updates.
- Apples per episode (all agents and per agent); **cleaner intake ratio** $\rho$ = cleaner's apples / mean eater's apples.
- Effective clean shots (clean-beam hits that remove dirt).
- **Trigger probes** (`notes/branches/andrew-noinv-results/scripts/trigger_probe.py`): roll out a trained policy for 128 episodes; at step 300 change one
  thing (river dirt, positions, apple counts, time); compare with a control that uses the same random keys. This tells
  what state the cleaner's behavior depends on.
- Stats: all seeds reported; exact two-sided rank test between conditions. IQM + bootstrap CIs (rliable) still to do.

---

## 3. Results

### 3.1 Baseline: IPPO-IR does not sustain cleaning, with or without global state (counts visible)

Start pollution 0.42, 1e8 steps, 3 seeds:

| | A0 | A3 |
| --- | --- | --- |
| Apples per episode (s0 / s1 / s2) | 45 / 76 / 50 | 117 / 103 / 86 |
| Late pollution | 0.88 | 0.78 |
| River held | 0 / 3 | 0 / 3 |

- A3 beats A0 in every seed (about 1.8x) and learns earlier, but both lose the river by step ~200-300.
- In both, **one agent does the cleaning**, and only at the start of the episode. It earns ~40% fewer apples.
  Even here the volunteer's-dilemma shape appears, but only for a short "volunteer" window.
- This reproduces the prior-work result: individual-reward learners do not sustain the public good
  (Hughes et al. 2018; SocialJax). Our first pilot (start pollution 0.3) had the same outcome.

### 3.2 Why cleaning stops: agents use a private clock

Trigger probe at step 300 on the counts-visible policies (cleaner's effective shots in steps 300-400; control in brackets):

| Reset at step 300 | A3 (1e8) | A0 (1e8) |
| --- | --- | --- |
| none | 1.4 (start of episode: 15.4) | 0.8 (9.9) |
| river back to start level | 0.8 | 0.7 |
| agent positions to spawn | 1.6 | 1.1 |
| **own apple counts to 0** | **13.9** | **4.5** |

- The cleaner does **not** react to a dirty river. It reacts to its own apple count. The learned rule is
  "clean until I have eaten". Cleaning makes apples grow, the cleaner eats, its count rises, and it stops.
- The count works as a per-agent clock that lets the policy implement an open-loop routine instead of a
  state-dependent one.
- When the count is hidden but time is visible (A3-noinv), some seeds switch to time as the clock: setting
  time back to 0 restarts cleaning (s0: 4.2 -> 17.4 shots; s2: 3.4 -> 18.5) and a river reset does nothing.
- **Agents use whichever clock they can see.**

### 3.3 Main result: with global state and no clock, the river is held in every seed

N = 7, 1e8 steps, seeds 0-5, apples hidden in all three conditions:

| Condition | River held | Apples per episode (seeds 0-5) | Mean | Step where late pollution first < 0.4 |
| --- | --- | --- | --- | --- |
| **A3-t-noinv** (state, no clock) | **6 / 6** | 1056, 965, 971, 1006, 948, 1033 | **997** | 34-41 M |
| A3-noinv (state + time) | 3 / 6 | 138, 340, 113, 838, 911, 731 | 512 | 59-76 M (held seeds) |
| A0-noinv (no state) | 0 / 6 | 46, 38, 45, 36, 32, 49 | 41 | never |

- No overlap: the worst A3-t-noinv seed (948) beats every seed of both controls. Exact two-sided rank test:
  p = 0.002 vs each control.
- A3-t-noinv late pollution is 0.33-0.35, flat over the last 20% of training (converged).
- About 24x the apples of A0-noinv and about 10x the counts-visible A3 runs (102).
- **Both ingredients are needed.** Hiding the clock without information (A0-noinv) gives nothing. Information with a
  clock (A3, A3-noinv) gives start-of-episode cleaning; time makes success seed-dependent and 20-40 M steps slower.
- For reference: the scripted perfect-cleaner upper bound is ~18,000 apples; learned agents are far below it, so
  there is room left.

### 3.4 The cleaner now responds to the river (closed-loop, not a routine)

Trigger probe on A3-t-noinv seeds 0 and 3 (steps 300-400):

| Change at step 300 | s0 fire rate / shots | s3 fire rate / shots |
| --- | --- | --- |
| none | 0.240 / 23.9 | 0.225 / 22.2 |
| river cleaned (0 dirt) | **0.004 / 0.3** | **0.001 / 0.1** |
| river back to 70 dirt | **0.325 / 32.5** | **0.316 / 31.4** |
| positions or apple counts | 0.23-0.25 / 22-25 | 0.23-0.24 / 22-24 |

- On a clean river the cleaner stops firing; on a dirtier river it fires more. It ignores positions and counts.
- It is busy all episode because, at dirt spawn 0.5, the river always needs work. It is a state-contingent
  policy, not "always clean".
- After a river reset, pollution gets back below 0.4 in 94-98% of episodes (counts-visible A3-t: 13%).
- Not yet separated: the cleaner may read pollution from the suffix or from the dirt in its own 7x7 view.

### 3.5 The outcome is the pure-strategy equilibrium of a volunteer's dilemma

**Game.** A volunteer's dilemma (Diekmann 1985): N players; the public good is produced if at least one player
volunteers at cost $c$; everyone receives benefit $b > c$. It has N asymmetric **pure-strategy Nash equilibria**
(exactly one volunteer) and one symmetric mixed equilibrium. In Cleanup at dirt spawn 0.5, one competent cleaner is
nearly enough to hold the river (scripted test above), so the volunteer's dilemma is the right model.

**Evidence that the learned outcome is the one-volunteer pure equilibrium:**

1. **Exactly one full-time cleaner** in every held run (A3-t-noinv s0-s4, A3-noinv s3-s5). The other six fire ~0 clean
   shots. Per-agent apples: cleaner 53-56, eaters 142-172 (A3-t-noinv).
2. **The volunteer's identity is random** (A3-t-noinv cleaners: a2, a3, a3, a4, a6, a1). All agents are
   symmetric, so this is symmetry breaking during training: the learners select one of the N pure equilibria.
3. **The cleaner has no profitable deviation to defecting.** Cleaner intake ratio $\rho \approx 0.35$ (0.32-0.37).
   The cleaner eats ~55 apples. If nobody cleans (A0-noinv), each agent eats ~6. So volunteering is the cleaner's best
   response given that the others eat.
4. **An eater has no profitable deviation to becoming a second cleaner** (estimate from training data, not yet a
   probe). A fitted growth model predicts the measured total (990 vs. 997 apples). It says a second cleaner gains
   only if the group total rises 2.57x; with the learned shot rates it rises about 2.43x. So the second volunteer does
   not pay, even though the group would gain. This is the social dilemma inside the equilibrium.
5. **The model predicts the N dependence.** With fewer agents apples stay on the map longer, so cleaners can also eat
   and the break-even $\rho$ shifts (0.39 at N = 7, 0.59 at N = 3). At N = 3 (1 seed) we see one main cleaner, one
   part-time cleaner ($\rho$ = 0.61, 0.76) and one eater: the same total cleaning, split.
6. One A3-t-noinv seed (s5) splits the same cleaning between two agents ($\rho$ 0.49 and 0.70). Total cleaning and
   total apples are unchanged (240 shots, 1032 apples), so it is a division of the single volunteer's job, not extra
   provision.

**Interpretation.** The state suffix does not change incentives. The one-volunteer equilibrium exists in every
condition. What the suffix does is make that equilibrium **learnable and stable** for independent learners: the
volunteer can condition its cleaning on the river's state instead of on a private clock. With a clock visible,
policies find a cheaper open-loop routine ("clean until I eat" / "clean early") that collapses the public good later
in the episode.

---

## 4. Connection to prior work

| Work | What it changes | Cleanup outcome | Relation to ours |
| --- | --- | --- | --- |
| Leibo et al. 2017, sequential social dilemmas | - | Defines SSDs; cooperation depends on env parameters | Our dirt-rate and start-pollution checks are SSD parameter choices |
| Hughes et al. 2018, inequity aversion | Reward (intrinsic inequity aversion) | Selfish A3C agents fail; inequity-averse agents clean | We get sustained cleaning with **no reward change**. Their selfish baseline matches our A0 |
| Jaques et al. 2019, social influence | Reward (influence on others' actions); also message channels | Influence reward improves Cleanup return | Ours is the "observation only" counterpart: no intrinsic reward, no learned communication. Their message-channel results suggest information can matter |
| Guo et al. 2025, SocialJax | - | IPPO with individual reward ~0 on Cleanup | Our A0 baseline reproduces this; same code base and stock IPPO |
| Diekmann 1985, volunteer's dilemma | - | - | Game-theoretic model of our learned outcome |
| Information design: Aumann (correlated eq.), Kamenica & Gentzkow 2011, Lin et al. 2023 | What players see | - | Our suffix is a fixed public signal that selects/stabilises an equilibrium without changing payoffs |

Possible claim: prior work treats the failure of IPPO-IR on Cleanup as an **incentive** problem and solves it with
reward shaping. Our results show that at least part of it is an **information/observability** problem: given the
right observation and no private clock, the selfish equilibrium that already exists (one volunteer) is learned
reliably.

Be careful with the wording: our setting differs from the prior-work defaults (start pollution 0.42, 7x7 view,
separate parameters). We do not claim to beat Hughes or Jaques in their setting.

---

## 5. Limits and open items (please read before you write the joint story)

1. **Env changes.** Start pollution 0.42 (not 0.47) is needed for any learning signal. All conditions share it.
2. **Missing control: shuffled suffix with no clock** (A2-style). Without it we cannot fully separate "true
   information" from "any extra input". A0-noinv vs A3-t-noinv shows the suffix matters, not that it must be true.
3. **Equilibrium claim is partly estimated.** Points 4-5 of 3.5 use a fitted model, not a deviation probe. Planned:
   force the cleaner to stop at step 300, and force an eater to clean, and measure each one's return.
4. **Suffix vs. own view** not separated for the cleaner's river response (3.4). Planned: suffix-only probe.
5. **Statistics.** 6 seeds per main condition, 3 for counts-visible A0/A3, 1 for N = 3. IQM with bootstrap CIs not
   computed yet.
6. **Self-zap env bug** present in all runs (upstream). Documented.
7. **Sensitivity** not done: entropy coefficient, dirt spawn rate, N.
8. Commons Harvest and experiments C/D: not run on my side.

## 6. Figures available

- `results/2026-12-06_seeds_0-5/seeds_0-5_three_conditions.png`: late pollution and apples over training, 18 runs (main figure).
- `results/2026-12-05_A3t_noinv_seeds_N3/per_agent_apples_A3t_noinv_1e8.png`: one cleaner, six eaters.
- `results/2026-12-03_start_pollution/A0_vs_A3_3seeds_1e8.png`: counts-visible baseline.
- Full-episode GIFs: `results/2026-12-06_seeds_0-5/*.gif` (held vs polluted episodes).
