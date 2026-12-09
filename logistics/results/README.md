# Results index

One folder per question. Each has a README with numbers, run names and caveats. Raw run directories (checkpoints,
`metrics.jsonl`, `run_meta.json`, logs, full GIFs) are git-ignored on Andrew's laptop under `results_local/runpod_<date>/runs/`;
the pod driver scripts, probe outputs and plots are next to them in `pod_scripts_and_logs/`.

Units: Cleanup pays 7 reward per apple (1 x num_agents). "collective_return" x 1000 = reward per episode.
Numbers before 2026-12-04 evening that say "apples" from returns are reward units (divide by 7).

| Folder | Question | Short answer |
| --- | --- | --- |
| `2026-12-02_pilot/` | Does the A3 suffix help, start pollution 0.3? | No cleaning learned; apples only before pollution crosses 0.4 |
| `2026-12-03_start_pollution/` | Can agents learn to clean if the river starts at 0.42? | Yes, one agent cleans at the start of each episode; river lost by ~step 200-300. A3 > A0 (3 seeds, 1e8) |
| `2026-12-04_spawn_rate/` | Can scripted cleaners hold the river at dirt spawn 0.5 / 0.7? | At 0.5, one cleaner holds it in 66% of episodes, two in 100%. Kept 0.5 |
| `2026-12-04_A3t/` | Does removing the time input change A3? | No (with apple counts visible) |
| `2026-12-04_A5a/` | Does a "designated cleaner" bit assign the role? | No, the bit is ignored |
| `2026-12-04_trigger/` | What restarts cleaning in a trained policy? | The agent's own apple count (visible in its observation), not river, position or time |
| `2026-12-04_noinv/` | Hide the apple count: does cleaning last all episode? | **Yes for A3-t-noinv** (river held all episode, ~11x apples, one full-time cleaner). No for A3-noinv (time becomes the clock) or A0-noinv (no suffix). 1 seed each. Exact settings: `settings.md` |
| `2026-12-05_A3t_noinv_seeds_N3/` | A3-t-noinv over seeds (1e8), and with N = 3? | **3 of 3 seeds hold the river** with one full-time cleaner (N = 7). N = 3: two cleaners (main + part-time), river held. Env bug: agents zap themselves at the map edge to teleport to spawn (kept, documented) |
| `2026-12-06_seeds_0-5/` | A3-t-noinv vs A3-noinv vs A0-noinv over seeds 0-5 (1e8)? | **A3-t-noinv holds the river in 6/6 seeds**, A3-noinv in 3/6 (20-40 M steps later, fewer apples), A0-noinv in 0/6. No overlap in apples between A3-t-noinv and either control. One A3-t-noinv seed splits the cleaning between two agents |

Plans: `logistics/plans/`. Next: `2026-12-05_A3t_noinv_convergence_and_seeds.md`.
