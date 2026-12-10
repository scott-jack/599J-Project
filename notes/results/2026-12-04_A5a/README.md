# A5a: personal "designated cleaner" bit, 2026-12-04 (seed 0, 5e7 steps)

A5a = A3-t suffix + one bit, 1 for this episode's designated agent (drawn uniformly at each reset). Run:
`results_local/runpod_2026-12-04/runs/20261204T222308Z_cleanup_suffix_A5a_s0_start042_5e7_a1cbb42fc9ac`.
Probe: `notes/branches/andrew-noinv-results/scripts/a5a_probe.py`, output `a5a_probe_output.txt` (128 episodes; compare = A3-t run).

- The bit is ignored. The designated agent is the top cleaner in 16% of episodes (normal play) and 12% (counterfactual:
  same episodes, each agent forced to be designated), against 14% chance. Agent 2 is the cleaner regardless.
- Being designated slightly reduced an agent's cleaning.
- collective_return 0.52 vs 0.43 (= 520 vs 430 reward per episode), A5a vs A3-t; 1 seed, not meaningful.
- Plots: `A5a_designated_s0_5e7.png`, `A5a_vs_A3t_s0_5e7.png`. GIF: `A5a_s0_5e7_designated-1_steps0-250.gif`.
- Likely reason (found later): the policy keys cleaning on the apple count (`../2026-12-04_trigger/`); a role bit adds
  nothing to a start-only habit. Untested with the count hidden.
