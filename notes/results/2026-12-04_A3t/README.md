# A3-t vs A3, 2026-12-04 (seed 0, 5e7 steps, start pollution 0.42, dirt spawn 0.5)

A3-t = A3 suffix with the time input fixed at 0. Runs: `results_local/runpod_2026-12-04/runs/20261204T211736Z_cleanup_suffix_A3-t_s0_start042_5e7_a1cbb42fc9ac`
and `.../20261204T213025Z_cleanup_suffix_A3_s0_start042_5e7_a1cbb42fc9ac`.

- Almost identical: 421 vs 420 reward per episode (7 reward per apple, so ~60 apples), same pattern (one cleaner at the
  start, river lost by ~step 200-300). With apple counts visible, removing time changes nothing.
- Repeat cleaning bouts exist in all A3-family policies (cleaner: ~4-5 bouts per episode); only 15-19% of later bouts
  follow a respawn (A0: 58%). Output: `results_local/runpod_2026-12-04/pod_scripts_and_logs/clean_bouts_output.txt`.
- GIF: `A3-t_s0_5e7_steps0-250.gif`.
- Later finding (`../2026-12-04_trigger/`, `../2026-12-04_noinv/`): time matters once the apple count is hidden.
