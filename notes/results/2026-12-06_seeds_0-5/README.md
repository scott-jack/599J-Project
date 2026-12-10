# A3-t-noinv vs A3-noinv vs A0-noinv, seeds 0-5 at 1e8 (N = 7), 2026-12-06

Plan: `notes/plans/2026-12-05_A3t_noinv_convergence_and_seeds.md` (extended to seeds 0-5). Settings as in
`../2026-12-04_noinv/settings.md` except `TOTAL_TIMESTEPS=1e8`: N = 7, start pollution 0.42, dirt spawn 0.5,
individual reward, stock IPPO and LR schedule, `ENT_COEF` 0.01. The self-zap env bug (`../2026-12-05_A3t_noinv_seeds_N3/`,
section 4) is present in every run.

Runs (18 in total, all `*_start042_1e8_*`):
- New overnight batch, 13 runs: A3-t-noinv seeds 3-5, A3-noinv seeds 1-5, A0-noinv seeds 1-5.
  `results_local/runpod_2026-12-06/runs/` (RTX 3090, ~45 min per run, all rc = 0; 182 files, `rsync -c` dry-run
  clean). Driver and log: `results_local/runpod_2026-12-06/pod_scripts_and_logs/`.
- A3-t-noinv seeds 0-2: `results_local/runpod_2026-12-05/runs/`.
- A3-noinv and A0-noinv seed 0: `results_local/runpod_2026-12-04/runs/`.

Units: apples per episode (reward / 7). "Late pollution" = mean of episode tenths 6-10. All numbers are the mean of
the last 10 PPO updates unless stated. No trigger probes for the new runs yet.

## Files

- `seeds_0-5_three_conditions.png`: late pollution and apples over training (all 18 runs), apples at the end per seed.
- `plot_figures.py`: makes the figure from the three `results_local/runpod_2026-12-0{4,5,6}/runs` folders.
- Full-episode GIFs (every 4th frame of a 1000-step episode; full 1000-frame GIFs are in each run's
  `evaluation/cleanup/`). Rendered on the laptop CPU, ~100 s each (faster than the 4090's ~9 min: the GIF loop steps
  one env at a time):
  - `A3-t-noinv_N7_s3_1e8_held_...`: one full-time cleaner (a4).
  - `A3-t-noinv_N7_s5_1e8_held_parttime_...`: two cleaners (a1, a6), see below.
  - `A3-noinv_N7_s4_1e8_held_...`: time visible, river held (one cleaner, a6).
  - `A3-noinv_N7_s2_1e8_polluted_...`: time visible, river stays polluted.
  - `A0-noinv_N7_s1_1e8_polluted_...`, `A0-noinv_N7_s2_1e8_polluted_...`: no suffix, river stays polluted.
- `clean_bouts_A3t_noinv_s5_s3_output.txt`: per-agent cleaning in 64 new episodes from the final policy
  (`notes/branches/andrew-noinv-results/scripts/clean_bouts.py`). Its "apples" lines are reward units (divide by 7).

## Result

| Condition | Seeds holding the river (late pollution < 0.4) | Apples per episode, all 7 (per seed 0-5) | Env step where late pollution first < 0.4 |
| --- | --- | --- | --- |
| A3-t-noinv (no time, counts hidden) | **6 / 6** | 1056, 965, 971, 1006, 948, 1033 (mean 997) | 34-41 M |
| A3-noinv (time visible, counts hidden) | 3 / 6 (seeds 3, 4, 5) | 138, 340, 113, 838, 911, 731 | 59-76 M (held seeds) |
| A0-noinv (no suffix, counts hidden) | 0 / 6 | 46, 38, 45, 36, 32, 49 | never |

- **A3-t-noinv is the only condition that works in every seed.** Its worst seed (948) beats the best A3-noinv seed
  (911) and every A0-noinv seed. With 6 vs 6 seeds and no overlap, an exact two-sided rank test gives p = 0.002 for
  A3-t-noinv vs each control.
- **A3-noinv is bimodal.** Three seeds learn the same one-cleaner solution, but 20-40 M steps later than A3-t-noinv,
  and end with fewer apples (731-911) and slightly higher pollution (0.34-0.36 vs 0.33). The other three stay polluted
  (0.66-0.83). Seed 1 is still falling at the end (late pollution 0.79 -> 0.66 over the last 20% of updates,
  apples 223 -> 340), so with the LR annealed to 0 it is unconverged rather than a clear fail.
- **A0-noinv never learns to clean.** Late pollution 0.82-0.87, 32-49 apples, 44-92 effective clean shots per
  episode (vs ~230 for runs that hold the river).
- Revises the 2026-12-04 one-seed result "A3-noinv fails because time becomes the clock": that holds for some seeds,
  not all. Time slows the switch and makes it seed-dependent, but does not block it.

## Per-agent split (apples per episode, sorted)

| | Lowest (cleaner) | Other six |
| --- | --- | --- |
| A3-t-noinv s0-s4 | 53-56 | 142-172 |
| A3-t-noinv s5 | 81 (a1), 119 (next) | 162-172 |
| A3-noinv s3-s5 | 38-51 | 113-149 |

- Every run that holds the river has one full-time cleaner; which agent it is is random (A3-t-noinv: a2, a3, a3, a4,
  a6, a1; A3-noinv: a5, a6, a4).
- **A3-t-noinv seed 5 has two cleaners** (64 rollout episodes, `clean_bouts_A3t_noinv_s5_s3_output.txt`):

  | | Cleaner 1 | Cleaner 2 | Five eaters (mean) | Total effective shots | Apples, all 7 |
  | --- | --- | --- | --- | --- | --- |
  | s5 | a1: 141 shots, 82 apples ($\rho$ 0.49) | a6: 99 shots, 117 apples ($\rho$ 0.70) | 167 | 240 | 1032 |
  | s3 (reference) | a4: 226 shots, 55 apples ($\rho$ 0.34) | - | 161 | 230 | 1016 |

  Total cleaning is the same as with one cleaner; it is split between two agents, as at N = 3
  (`../2026-12-05_A3t_noinv_seeds_N3/`, section 3). Both cleaners earn more than a lone full-time cleaner, and the
  group total is about the same. So at N = 7 a split of the same cleaning work is also a stable outcome (1 of 6
  seeds); it does not add cleaning, so it is not the "second cleaner raises the group total" case of the 2026-12-05
  estimate.
- Cleaner intake ratio $\rho$: 0.32-0.37 for A3-t-noinv s0-s4, 0.33-0.36 for A3-noinv's held seeds. Same as
  section 2 of `../2026-12-05_A3t_noinv_seeds_N3/`.

## Trigger probes: what makes the cleaner clean? (2026-12-06, laptop CPU)

`notes/branches/andrew-noinv-results/scripts/trigger_probe.py`, 128 episodes per variant, one change at step 300, same random keys as the control up to
then. "Fire" = share of steps the cleaner fires the clean beam at all (hit or not); "shots" = fires that hit dirt.
Window: steps 300-400. Full outputs: `trigger_probe_*.txt`.

**A3-t-noinv seeds 0 and 3: the cleaner responds to the river, in both directions.**

| Change at step 300 | s0 fire | s0 shots | s3 fire | s3 shots | Share of agents near river |
| --- | --- | --- | --- | --- | --- |
| None (control) | 0.240 | 23.9 | 0.225 | 22.2 | 0.22 |
| River cleaned (0 dirt; `--reset-dirt 0`) | **0.004** | 0.3 | **0.001** | 0.1 | 0.10 |
| River reset to 70 dirt (start level) | **0.325** | 32.5 | **0.316** | 31.4 | 0.27-0.28 |
| Positions, apple counts | 0.24-0.25 | 23-25 | 0.23-0.24 | 22-24 | 0.23-0.25 |

- On a clean river the cleaner stops firing almost completely and fewer agents stay near the river; on a dirtier river
  it fires more. It returns to its usual rate within 100 steps as dirt respawns. So it is not a "clean no matter
  what" policy: it is busy all episode because at dirt spawn 0.5 the river always needs cleaning.
- Not separated: the reset changes both the pollution value in the suffix and the dirt the cleaner sees in its 7x7
  view. Which of the two it uses needs a probe that edits only the suffix.

**A3-noinv: the failed seed uses time, the held seed uses the river.**

| Change at step 300 | s2 (river lost) fire | s2 shots | s4 (river held) fire | s4 shots |
| --- | --- | --- | --- | --- |
| None (control) | 0.122 | 3.4 | 0.220 | 22.0 |
| Time set back to 0 | **0.220** | **18.5** | 0.139 | 13.7 |
| River reset to 70 dirt | 0.126 | 3.8 | **0.291** | **28.9** |
| River + time | 0.146 | 14.1 | 0.210 | 20.2 |
| Restart (everything; sanity check) | 0.151 | 14.6 | 0.211 | 21.0 |

- Seed 2 cleans at the start of each episode (pollution 0.33, 652 reward in steps 0-100) and loses the river by
  step ~300. Setting the clock back restarts its cleaning (3.4 -> 18.5 shots); resetting the river does nothing.
  Same as the seed-0 time probe on 2026-12-04. Its cleaner keeps firing ~12% of steps after the river is lost, but
  mostly misses (3-6 hits per 100 steps).
- Seed 4 behaves like A3-t-noinv: more dirt, more cleaning. A clock reset lowers its cleaning, likely because no dirt
  spawns for 50 steps after `inner_t` is set to 0 (pollution 0.26 vs 0.34), so time is not a trigger for it.
- So with time visible, seeds latch onto either cue: time (s0, s2) or river state (s4). Both are learned outcomes of
  the same training setup, not a bug. Seeds 1, 3, 5 not probed.

## Convergence

Last 20% of updates: A3-t-noinv late pollution changes by at most 0.003 and apples rise 1-4% in every seed (flat, as
in the 2026-12-05 seeds). A3-noinv seeds 3 and 5 are still settling (late pollution -0.014 and -0.012, apples +15-16%),
seed 1 is mid-switch (above). A0-noinv is flat.

## Next (not started)

- Suffix-only probe: change the pollution value in the suffix but not the river, to tell whether A3-t-noinv's
  cleaner reads the suffix or its own view.
- Deviation probe on A3-t-noinv seed 5 (stop one of the two cleaners).
- Report: IQM with bootstrap CIs (rliable) over the 6 seeds per condition.
- Later list in the plan (entropy sensitivity, shuffled-suffix control, deviation probe, fewer agents, A5a retry).
