# Work from other team branches

The paper's code is on this branch. Earlier exploration happened on other branches, whose environment and trainer
code differ from the final code. Their write-ups and one-off scripts are copied here so everything is in one place.
**The scripts here are an archive:** they ran against the commit named below, not against this branch. To rerun
one, check out that commit (`git checkout <commit>`); the branches stay on GitHub.

| Folder | Branch, commit | Who | What |
| --- | --- | --- | --- |
| [`andrew-noinv-results/`](andrew-noinv-results/) | `andrew-noinv-results`, `bac3621` | Zitong Chen | Seven-agent runs that found the main setting: start pollution just above the threshold (0.42), the hidden apple counter ("noinv"), and the A3-t suffix without time. Write-ups are in [`../results/`](../results/) (2026-12-03 to 2026-12-06) |
| [`jack-xp/`](jack-xp/) | `jack-xp`, `d1deb86` | Jack Scott | Two-agent runs: A3 vs A0/A1 with dead starts, reward-history suffix, counter removal ([`results.md`](jack-xp/results.md), raw numbers in [`results_facts.md`](jack-xp/results_facts.md)) |

## andrew-noinv-results/scripts

Run from the repo root of commit `bac3621` with `PYTHONPATH=.`. Each docstring has its usage.

| Script | What it does | Write-up |
| --- | --- | --- |
| `random_agent_test.py` | Random policies at several start pollutions (no learning) | `results/2026-12-03_start_pollution` |
| `reset_probe.py` | Reset the river mid-episode: does a trained cleaner react? | `results/2026-12-03_start_pollution` |
| `spawn_rate_test.py` | Scripted cleaners against the dirt spawn rate | `results/2026-12-04_spawn_rate` |
| `clean_bouts.py` | Cleaning bouts per agent, and whether they follow a respawn | `results/2026-12-05_A3t_noinv_seeds_N3`, `2026-12-06_seeds_0-5` |
| `a5a_probe.py` | Does the A5a "designated cleaner" bit move the cleaning? | `results/2026-12-04_A5a` |
| `trigger_probe.py` | Reset part of the state at step 300; which reset restarts cleaning? | `results/2026-12-04_trigger`, `2026-12-04_noinv` |
| `trigger_gif.py` | Side-by-side GIF: control vs apple-count reset at step 300 | `results/2026-12-04_trigger` |

## jack-xp/scripts

Run from commit `d1deb86`. `run_overnight.sh` is the run queue; `summarize_runs.py` and `plot_runs.py`
summarize and plot its `metrics.jsonl` files; `collect_facts.py` writes `results_facts.md`; `inspect_policy.py`
rolls out saved policies with suffix interventions.
