# A3-t-noinv: 3 seeds at 1e8 (N = 7) and N = 3, 2026-12-05

Follow-up to `../2026-12-04_noinv/` (one full-time cleaner with A3-t-noinv, seed 0, 5e7). Plan:
`notes/plans/2026-12-05_A3t_noinv_convergence_and_seeds.md`. Settings as in `../2026-12-04_noinv/settings.md`
except `TOTAL_TIMESTEPS=1e8` and, for N = 3, `ENV_KWARGS.num_agents=3`. Stock IPPO and LR schedule (Andrew: no
changes to PPO, for consistency with prior work). Start pollution 0.42, dirt spawn 0.5, individual reward.

Raw runs (checkpoints, metrics.jsonl, full 1000-frame GIFs, logs): `results_local/runpod_2026-12-05/runs/`
(copied once at the end, checked with an `rsync -c` dry-run: 94 files, no differences). Pod drivers, logs and probe
scripts: `results_local/runpod_2026-12-05/pod_scripts_and_logs/`. Code: commit 3bf5c16 + the uncommitted working tree
(rsynced to the pod; `run_meta.json` shows `git_dirty: true`). RTX 4090, 25.3 min per N = 7 run, 11.7 min per N = 3
run (1e8), 9.4 / 5 min per 1000-frame GIF.

Units: the env pays N reward per apple (1 x num_agents). All numbers below are apples (reward / N).

## Files

- `curves_A3t_noinv_N7_N3_1e8.png`: apples per agent, late pollution, effective clean shots over training.
- `per_agent_apples_A3t_noinv_1e8.png`: apples per agent at the end of training.
- `A3-t-noinv_N7_s{0,1,2}_1e8_full_episode_every4.gif`, `A3-t-noinv_N3_s0_{1e8,5e7}_full_episode_every4.gif`:
  one full episode each (every 4th frame; full GIFs are in the raw run dirs).
- `clean_bouts_N3_1e8_output.txt`, `self_zap_N3_1e8_output.txt`: per-agent cleaning and the self-zap check (N = 3).
- `plot_figures.py`: makes both figures from `results_local/runpod_2026-12-05/runs`.

## 1. N = 7: the full-time cleaner appears in 3 of 3 seeds

Mean of the last 10 updates.

| | Seed 0 | Seed 1 | Seed 2 | 5e7 pilot (seed 0, 2026-12-04) |
| --- | --- | --- | --- | --- |
| Apples per episode, all 7 | 1056 | 965 | 971 | 678 |
| Pollution, tenths 2-10 of the episode | 0.32-0.34 | 0.33-0.35 | 0.33-0.35 | ~0.37 |
| Share of steps polluted (>= 0.4) | 0.13 | 0.18 | 0.15 | 0.34 |
| Cleaner: its apples / mean of the other 6 | a2: 53 / 167 | a3: 56 / 152 | a3: 56 / 152 | a5: 29 / 107 |
| Env steps where late pollution reaches ~0.4 | 3e7-4e7 | 3e7-4e7 | 3e7-4e7 | 2.5e7-4e7 |

- All seeds hold the river under 0.4 on average for the whole episode, with one full-time cleaner; the other six do
  not clean. The cleaner earns about 35% of what an eater earns ($\rho \approx 0.35$).
- Which agent becomes the cleaner is random (a2, a3, a3; a5 in the pilot).
- Pollution is flat from ~6e7 steps; reward still rises a little at 1e8 (seed 0: 7087 -> 7411 reward over the last
  3e7 steps).
- The 13% of polluted steps are mostly at the start: every episode begins at 0.42 until the cleaner removes dirt.
- Dirt spawn is constant in time (p = 0.5 per step from step 50, `clean_up.py` lines 1089-1091), so late-episode
  cleaning needs the same ~0.5 cells per step as early cleaning.

## 2. Is a second cleaner worth it at N = 7? (estimate from the training data, no probe)

Model: below 0.4, apples grow at $p = 0.05 \cdot (0.4 - f)/0.4$ per empty apple cell per step (122 cells). The
orchard is ~95% empty, so apples eaten ≈ apples grown; this predicts ~990 apples per episode at $f = 0.33$
(measured: 997). A regression of dirt removed per effective shot on pollution (8,190 update x tenth points, 3 seeds)
gives $f \approx 0.23$ with two cleaners at the same shot rate (the scripted test gives 0.05). With 5 eaters and a
cleaner intake ratio $\rho = 0.35$, a second cleaner gains only if the group total rises by
$(N - 1.3)/(0.35\,(N - 0.65))$ = 2.57x at N = 7. Estimated: 2.43x at $f = 0.23$ (no), ~3x at $f = 0.05$ if eaters
eat as fast as the scripted perfect eaters (barely yes). So $s \cdot \Delta G \lesssim c$ for the learned agents,
while $\Delta G$ is large (eaters would go from ~157 to ~430-500 apples). A social dilemma: the group gains, the
volunteer does not.

The answer depends on $\rho$. With fewer agents, apples stay on the map longer, so cleaners can also eat and $\rho$
rises. Break-even $\rho$ by the same model: 0.39 (N = 7), 0.35 (N = 5), 0.41 (N = 4), 0.59 (N = 3).

## 3. N = 3: two cleaners

| | a0 | a1 | a2 |
| --- | --- | --- | --- |
| Effective clean shots per episode | 0 | 76 | 152 |
| Apples per episode | 305 | 233 | 186 |
| $\rho$ (apples / eater's apples) | eater | 0.76 | 0.61 |

128 new episodes from the final 1e8 policy (`clean_bouts_N3_1e8_output.txt`).

| | N = 3 (1e8) | N = 7 (1e8, 3-seed mean) |
| --- | --- | --- |
| Pollution, tenths 2-10 | 0.35-0.37 | 0.33-0.35 |
| Share of steps polluted | 0.30 | 0.15 |
| Apples per episode, all / per agent | 719 / 240 | 997 / 142 |
| Total effective clean shots per episode | 229 | ~232 |
| Apple cells holding an apple | 12.8% | 4.7% |

- One main cleaner (a2), one part-time cleaner (a1), one eater (a0). Both cleaners' $\rho$ is above the 0.59
  break-even estimate. Apples stay on the map longer (12.8% of cells full vs 4.7%), so cleaners can also eat.
- Total cleaning is about the same as at N = 7; it is split between two agents.
- Converged by the plan's check: over the last 20% of updates late pollution 0.357 -> 0.356, effective shots flat at
  ~76 per agent; apples +1.5%.
- The 5e7 N = 3 run had not converged (late pollution 0.69 -> 0.43 over its last 1e7 steps, LR at 0). It also showed
  two cleaners (a0, a2) and one eater (a1).
- One seed. The break-even model was built from N = 7 data, so it is a consistency check here, not a test.

## 4. Env bug: agents can zap themselves at the map edge (kept, documented)

`_interact_fire_zapping` in `socialjax/environments/cleanup/clean_up.py` checks the zap beam's side cells for
out-of-bounds, but not its two forward cells. JAX clamps an out-of-range index, so an agent on the edge that fires
outward hits its own cell, is "zapped" and respawns on a spawn cell. The N = 3 main cleaner uses this as a teleport
back to the spawn area: 14.9 self-zaps per episode; 95% of its jumps happen on a step where it fires zap itself, 99%
start on the map edge, 97% land on a spawn cell (`self_zap_N3_1e8_output.txt`). Found by Andrew in the GIF.

- Upstream SocialJax bug, not a 599J change. Our only edit to `clean_up.py` is `initial_dirt_fraction`.
- **Decision (Andrew, 2026-12-05): keep the env as is and document the exploit.** All conditions use the same env,
  so comparisons stay fair; the report must mention it.
- Earlier "respawn" counts (`notes/branches/andrew-noinv-results/scripts/clean_bouts.py`: position jump > 1 cell) mix real zaps and self-zaps. Claims
  like "cleaning bouts follow a respawn" (`../2026-12-04_A3t/`) may partly be self-zaps. Not checked for N = 7.
- A negative index also wraps to the far side of the array (top / left edges); not tested.

## Next

Overnight: A3-t-noinv seeds 3-5, A3-noinv seeds 1-5, A0-noinv seeds 1-5 (N = 7, 1e8; 13 runs, ~5.5 h on a 4090).
