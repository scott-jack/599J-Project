# Hiding the apple count, 2026-12-04: A3-t-noinv and A3-t-hunger

Follow-up to `../2026-12-04_trigger/` (the trained cleaner cleans while its own apple count is low).
Seed 0, 5e7 steps, start pollution 0.42, dirt spawn 0.5 (default), individual rewards. Pod runs:
`20261205T025437Z_cleanup_suffix_A3-t-noinv_s0_start042_5e7_a1cbb42fc9ac`,
`20261205T030736Z_cleanup_suffix_A3-t-hunger_s0_start042_5e7_a1cbb42fc9ac`. Code: `suffix/conditions.py`.

- **A3-t-noinv**: A3-t suffix; observation channels 15-17 zeroed (other agents' "has eaten" flag, own apple count).
- **A3-t-hunger**: A3-t-noinv plus 3 suffix inputs: own apples recently (decaying sum, ~50 steps), group apples
  recently (~50 steps), effective clean shots by all agents recently (~20 steps). Reset each episode.

## Training (mean of the last 10 updates)

Units: reward. The env pays 7 reward per apple (1 x num_agents), so apples = reward / 7.

| | A3-t | A3-t-noinv | A3-t-hunger |
| --- | --- | --- | --- |
| reward per episode, all 7 (apples) | 422 (60) | 4746 (678) | 4532 (647) |
| share of steps polluted (>= 0.4) | 0.92 | 0.34 | 0.29 |
| pollution, tenths 1-10 of the episode | 0.36 0.57 0.78 0.80 0.76 0.75 0.75 0.75 0.75 0.75 | 0.32 0.39 0.37 0.37 0.37 0.37 0.37 0.37 0.37 0.37 | 0.31 0.38 0.36 0.36 0.37 0.36 0.37 0.36 0.37 0.36 |
| reward per agent per episode (/7 = apples) | 65 64 68 63 61 67 **34** | 799 748 746 708 760 **202** 783 | **225** 671 700 727 733 723 752 |

Late-episode pollution (tenths 6-10) over training, A3-t-noinv: 0.77 0.83 0.73 0.72 0.67 0.47 0.41 0.37 0.37
(it drops between about 2.5e7 and 4e7 steps). A3-t-hunger: 0.77 0.85 0.75 0.64 0.50 0.42 0.39 0.37 0.36.

## Trigger probe (`trigger_probe_output.txt`, 128 episodes, reset at step 300)

Cleaner's effective shots; A3-t from the same probe for comparison.

| Variant | A3-t (cleaner a6) | A3-t-noinv (cleaner a5) | A3-t-hunger (cleaner a0) |
| --- | --- | --- | --- |
| none, steps 0-100 | 13.0 | 17.5 | 16.8 |
| none, steps 300-400 | 4.2 | 22.8 | 23.3 |
| river reset, 300-400 | 3.0 | **28.6** | **28.6** |
| apple counts to 0, 300-400 | 10.0 | 22.8 (hidden: no effect, as expected) | 23.3 |
| tracker to 0, 300-400 | - | - | 25.1 |
| pollution < 0.4 at some step in 300-400 after a river reset | 13% | 94% | 98% |

The probe's "apples (all)" column is also reward units (/7). Other agents fire ~0.1-0.3 effective shots per 100 steps in both new runs.

## Findings

- **Hiding the apple count was enough.** Both runs keep pollution just under 0.4 for the whole episode and collect
  about 11x the apples of A3-t (~680 vs ~60 apples per episode). A3-t-hunger's extra inputs added nothing visible on top (similar numbers).
- **The pattern is one full-time cleaner, not shared cleaning.** One agent cleans ~23 shots per 100 steps all
  episode; the other six almost never clean. The cleaner earns ~200-225 reward (~30 apples) per episode vs ~750 (~107 apples) for the others,
  but still about 3-6x what any agent earns in A3-t, so cleaning full-time is the cleaner's own best option here.
- **The cleaner now responds to the river.** A river reset at step 300 raises its cleaning (22.8 -> 28.6) and
  pollution gets back under 0.4 in 94-98% of episodes; in A3-t the same reset did nothing (13%).
- Caveats: one seed per condition (the two runs differ only in the 3 extra inputs, so they act roughly as two
  seeds of "count hidden"); A3-t has one seed at 5e7; whether this holds with the count visible but longer
  training is untested (yesterday's 1e8 A3 / A0 runs, 3 seeds each, all lost the river).

## Follow-up: A0-noinv and A3-noinv, 1e8 steps (seed 0)

Runs: `20261205T042255Z_cleanup_suffix_A0-noinv_s0_start042_1e8_a1cbb42fc9ac`,
`20261205T044838Z_cleanup_suffix_A3-noinv_s0_start042_1e8_a1cbb42fc9ac`. Same settings as `settings.md` except
condition and TOTAL_TIMESTEPS 1e8 (so LR anneals over 1e8, not 5e7).

| Counts hidden | Steps | reward / episode | late pollution (tenths 6-10) | river held |
| --- | --- | --- | --- | --- |
| A3-t-noinv (no time) | 5e7 | 4746 | 0.37 | yes |
| A3-noinv (time kept) | 1e8 | 969 (457 at 5e7) | 0.83 | no |
| A0-noinv (no suffix) | 1e8 | 328 (44 at 5e7) | 0.87 | no |
| ref: A3, counts visible, s0/s1/s2 | 1e8 | 822 / 724 / 599 | 0.78 | no |
| ref: A0, counts visible, s0/s1/s2 | 1e8 | 318 / 532 / 347 | 0.88 | no |

Trigger probe with time-only resets (`trigger_probe_1e8_output.txt`; "time" = env time back to 0, which also pauses
new dirt for 50 steps). Cleaner's effective shots in steps 300-400; in brackets: share of episodes with pollution
< 0.4 at some step in 300-400.

| Variant | A3-noinv (cleaner a1) | A0-noinv (cleaner a6) | A3, counts visible (cleaner a2) |
| --- | --- | --- | --- |
| none, steps 0-100 | 16.0 | 6.8 | 15.4 |
| none | 4.2 (5%) | 2.7 (0%) | 1.4 (0%) |
| river | 5.9 (27%) | 8.1 (30%) | 0.8 (4%) |
| apple counts to 0 | 4.2 (5%) | 2.7 (0%) | **13.9** (2%) |
| **time to 0** | **17.4** (27%) | 2.6 (2%) | 0.8 (0%) |
| river + time | 12.8 (**86%**) | 6.2 (70%) | 0.0 (2%) |
| river + apple counts | 5.9 (27%) | 8.4 (30%) | 19.0 (73%) |

Findings:
- **Agents use whichever clock they can see.** With counts visible (A3), the count is the trigger and time does
  nothing. With counts hidden but time visible (A3-noinv), time is the trigger (4.2 -> 17.4 shots) and the count
  does nothing. Only with neither clock (A3-t-noinv) does a full-time cleaner appear.
- **A0-noinv has no clock but cleans weakly.** Its cleaner fires 6.8 effective shots at the start (vs ~16 for the
  A3 family) and reacts somewhat to a river reset (2.7 -> 8.1), but never holds the river. No clock is not enough;
  the suffix (pollution / apples) seems needed to learn strong cleaning in the first place.
- One seed each; LR schedules differ between the 5e7 and 1e8 runs.

The A3-noinv GIF shows no apples at all: that episode is a rare (~1-2%) failure of the start cleaning, not typical.
See `gif_episode_check.txt`.
