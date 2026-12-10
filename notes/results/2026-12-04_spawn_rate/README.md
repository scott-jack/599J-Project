# Spawn-rate test, 2026-12-04 (scripted agents, no learning)

Script: `notes/branches/andrew-noinv-results/scripts/spawn_rate_test.py`. Output: `spawn_rate_test_output.txt`. Pod RTX 4090, about 1 min total.
Start pollution 0.42 (70 dirt cells), 7 agents, 1000-step episodes, 128 episodes per row, dirt spawn from step 50.

Policies: k scripted cleaners (each owns a column strip; fire if the beam hits dirt, else turn, else walk to the
nearest dirt), the rest are greedy apple eaters; 5% random moves. "rot" = k on duty, duty set shifts every 100 steps.
Cleaners have full map knowledge and aim perfectly, so these are **upper bounds** on what learned cleaners can do.

"Held" = pollution < 0.4 at every step 100–999.

| Spawn p | 1 cleaner held | 2 cleaners held | 3 cleaners held | 1 cleaner late pollution |
| --- | --- | --- | --- | --- |
| 0.3 | 98% | 100% | 100% | 0.08 |
| 0.5 (default) | 66% | 100% | 100% | 0.29 |
| 0.6 | 1% | 98% | 100% | 0.46 |
| **0.7** | **0%** | **98%** | **100%** | 0.65 |
| 0.8 | 0% | 91% | 100% | 0.77 |
| 0.9 | 0% | 81% | 99% | 0.82 |
| 1.0 | 0% | 67% | 99% | 0.84 |

Findings:
- At the default 0.5, **one** good cleaner already holds the river in 2/3 of episodes. The learned agents' failure
  at 0.5 is a skill problem (7x7 view, poor aim, start-only routine), not that one cleaner can't keep up.
- From 0.7 up, 1 cleaner always fails and 2 almost always succeed: the "1 fails, 2–3 succeed" target.
  0.7 is the lowest such rate; 0.8 makes 2 cleaners marginal (91%), so 3 are safer.
- The dilemma is strong: cleaners eat ~0 apples, eaters ~3,700–4,400 each. With 2 cleaners at 0.7, the
  episode total is ~18,800 apples vs ~1,260 with 1 cleaner.
- Rotation (shared duty) costs throughput (walking between orchard and river): at 0.7, rot 2 holds 100% but late
  pollution is higher (0.16 vs 0.10); at 1.0, rot 2 fails. Rot 3 holds at every rate tested.
- Scale gap: scripted totals (~18,000 apples) are ~25x the best learned A3 run (~720). Learned agents are far from
  these bounds, and a higher spawn rate makes learning harder.

**Decision (Andrew, 2026-12-04): keep the default 0.5.** A faster dirt rate would make learning harder without
helping cooperation; at 0.5 the learned agents' failure is a skill problem, and the volunteer's dilemma (one cleaner
gives up its apples) is still there. 0.7 was briefly set in the config and reverted the same day; no runs used it.
To override it, Hydra needs the `+` prefix (the key is not in the yaml): `+ENV_KWARGS.dirtSpawnProbability=<p>`
(checked on the pod).
