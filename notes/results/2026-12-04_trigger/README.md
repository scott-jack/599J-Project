# Trigger probe, 2026-12-04: what makes the trained cleaner clean?

Script: `notes/branches/andrew-noinv-results/scripts/trigger_probe.py`. Output: `trigger_probe_output.txt`. 128 episodes per variant, start pollution 0.42,
dirt spawn 0.5. At step 300 part of the situation is reset; same random keys up to step 300.

Key discovery while building it: **each agent's observation contains its own apple count for the episode**
(`agent_invs`, drawn into its own cell by `combine_channels` in `clean_up.py`), and other agents carry a "has eaten"
flag. At a real start all counts are 0. A "restart" without resetting the counts did NOT reproduce start behavior;
with it, it does (sanity check passes in all 5 policies).

Cleaner's effective clean shots in steps 300-400 (control at step 0-100 in brackets):

| Variant at step 300 | A3-t 5e7 | A3 5e7 | A5a 5e7 | A3 1e8 | A0 1e8 |
| --- | --- | --- | --- | --- | --- |
| none (control) | 4.2 (start 13.0) | 3.4 (9.2) | 4.3 (11.8) | 1.4 (15.4) | 0.8 (9.9) |
| river reset | 3.0 | 3.2 | 2.0 | 0.8 | 0.7 |
| all positions to spawn | 3.7 | 4.0 | 4.3 | 1.6 | 1.1 |
| cleaner position only | 3.4 | 3.3 | 3.9 | 1.9 | 1.3 |
| **apple counts to 0** | **9.9** | **7.2** | **17.0** | **13.9** | **4.5** |
| river + positions | 2.7 | 3.7 | 1.9 | 0.9 | 1.5 |
| **river + apple counts** | **17.5** | **13.4** | **20.0** | **19.1** | **12.7** |
| positions + apple counts | 9.6 | 8.0 | 14.9 | 18.4 | 8.1 |
| full restart (sanity) | 12.0 | 10.7 | 12.6 | 14.9 | 9.6 |

Pollution < 0.4 at some step in 300-400 after "river + apple counts": 65% / 41% / 77% / 72% / 16%
(river reset alone: 13% / 11% / 12% / 4% / 2%).

Findings:
- **The trigger is the apple count, not position, river state, or time.** In all 5 policies, resetting the counts to
  0 brings the cleaner back to cleaning (2-10x the control); river or position resets do nothing. The effect grows
  over steps 400-600 (e.g. A3 1e8: 32 shots vs 3.7 control).
- Likely rule: "clean while I have not eaten yet". This also explains why cleaning stops: cleaning makes apples
  grow, the cleaner eats, its count goes up, and it switches to eating. The "start-of-episode habit" is really an
  "until I've eaten" habit; the count works as a hidden per-agent clock.
- Not separated yet: own count vs. the other agents' "has eaten" flags (the probe zeroes both).
- The suffix studies so far (A3, A3-t, A5a) all share this hidden channel; any information study needs to account
  for it (e.g. a condition that hides the count).
- Env quirk: `agent_invs` is `int8`, so a count above 127 wraps to negative (only the best 1e8 A3 agents get close).
