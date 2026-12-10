# Validation block: implementation of the team's 24-hour compute plan

Source: the team synthesis "Cleanup paper: synthesis and 24-hour compute plan" (Dec 6). This file records how each row was implemented on `reputation-ablations`, the choices made, and what is still open.

## Row 0: were the apple counts visible in Caleb's runs?
**Yes.** This branch had no way to hide them, so every earlier run (A0–A3, A3o*, A3oT, A3oF, OL*, fewer-agent runs) showed each agent its own apple count.
- The count sits in observation channels 16–17 at the agent's own cell; channel 15 is "picked up".
- Caleb's conclusions need rewording before the joint story: "incentive, not information" was tested with the private clock visible.

## What was added
- **`remove_apple_counter` env flag ("noinv").** Same semantics as `jack-xp`: zeroes the picked-up and apple-count channels (15–17) for every agent. A test checks that dynamics, rewards and all other channels are unchanged.
- **A3-t:** A3 without time (pollution, apples, agents at the river).
- **A2 / A2-t:** the shuffled control from the research plan and HANDOFF: "real values from a random step of a *different* episode".
  - The trainer keeps the previous rollout's true global states. For each env and step it takes the state of a random step of another env; time stays real in A2.
  - A2-t is the same without time.
  - A sample of that buffer is saved with the checkpoints (`*_a2_bank.pkl`), so evaluation uses states from other episodes too.
- **Inequity aversion (Hughes et al. 2018):** `inequity_aversion_smoothing=0.975`.
  - Formula: u_i = r_i − α/(N−1) Σ_j max(e_j − e_i, 0) − β/(N−1) Σ_j max(e_i − e_j, 0), with e_i the smoothed reward (λ = 0.975), α = 5, β = 0.05.
  - SocialJax already had an IA option, but it applies no smoothing and gives every agent −(α+β)(N−1) ≈ −30 on any step when nobody eats. So it is not used here.
- **SVO 45° and common reward:** SocialJax's own options (`svo=True`, w 0.5; `reward=common`), unchanged.
- **`scripts/eval_runs.py`:**
  - Per seed, from 256 evaluation episodes: apples per agent, the lowest agent's apples, Gini, clean hits, number of cleaners. River held comes from training metrics, as in earlier work (below).
  - Per condition: IQM with a 95% bootstrap CI over seeds.
  - `--compare A B`: exact two-sided rank-sum test (6 vs 6 with complete separation gives p = 0.0022).
- **`scripts/probe_runs.py` (row 2):**
  - Forced deviations: the cleaner runs the eater's network, or the eater runs the cleaner's.
  - Masking: the cleaner's suffix shows a clean river, or dirt is hidden from its view.
  - Trigger sweeps: suffix pollution, and own apple count when visible.
- **`experiments/queue_validation.sh`:** smoke runs, then 51 runs in priority order, then evaluation. After evaluation, each lane runs the row-2 probes on its own row-0 shared-information runs (`probes_laneK.txt`). `NLANES=3 LANE=k` splits the runs across three pods.

## Runs (default: N=7, start pollution uniform 0.40–0.50 per episode reset, 7×7 view, γ 0.99, 1e8 steps)
The team chose a random start instead of the fixed 0.42 (Dec 7), so every run starts in the dead-start regime (67–84 dirty cells, always above the threshold) without the same start every episode. The headline pair is rerun in this setting first, so row 1's control has a same-setting reference.

| Plan row | Runs | Seeds | Note |
| --- | --- | --- | --- |
| 0 (new) | A3-t-noinv and A0-noinv | 6 each | The headline comparison in the new start setting |
| 1 | A2-t-noinv | 6 | Compare with row 0's A3-t-noinv |
| 3 | dropped | | Longer training of the no-information baseline: past papers already report it |
| 4 | A0 + common / SVO 45° / IA, counter visible | 3 each | Shaped baselines, stock observation |
| 5 | The same, noinv | 3 each | |
| 6 | A3-t-noinv + IA | 3 | |
| 7 | dropped | | The fixed 0.47 map start lies inside the new range |
| 8 | A3-t-noinv and A0-noinv in Caleb's setting (U[0.2,0.6] start, 5×5, γ 0.999, 3e8) | 3 each | Kept at 0.2–0.6 on purpose: it reproduces the earlier setting |
| 9 | A3-t-noinv and A0-noinv, N=2 | 3 each | Shared information vs nothing shared with 2 agents |
| 10 (added Dec 7) | A0-noinv + SVO 45°, A0-noinv, A3-t-noinv, start U[0.25, 0.35] | 3 each | Below the threshold, so apples grow from step 0. Tests whether SVO's failure from the dead start (0 apples, seed 2 of row 4) comes from the start or from SVO itself |

**Cost.** 51 runs, about 32 GPU-hours at the pilot's speed (35 min per 1e8 N=7 run), roughly $22. On three pods: about 10–11 hours each. The smoke stage measures the real speed.

## Open items
- **River held** follows the earlier write-ups: the mean of `pollution_bin_9` (the last tenth of the episode) over the last 10 training updates, held if at most 0.5. No exact cutoff is written down there; their held seeds sit at 0.41–0.46 and unheld ones at 0.77–0.87, so any cutoff from 0.47 to 0.76 gives the same calls (`--held-max`, `--held-updates`).
- **Probes** run on our own row-0 shared-information checkpoints (2 per lane, 6 in all); outside checkpoints are not assumed.
- **IA parameters.** α = 5, β = 0.05, λ = 0.975 are Hughes et al. defaults; confirm with the team.
- **Units.** All evaluation numbers are apples per agent per episode, as the team proposed.
