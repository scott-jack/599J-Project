# scripts/

Run everything from the repo root with `PYTHONPATH=.`. Each script's docstring has its full usage.

| Script | What it does |
| --- | --- |
| `launch.py` | Start one training run in its own run directory (run_meta.json, train.log, metrics.jsonl). Entry point for all runs |
| `train_logged.py` | Stock `algorithms/train.py` plus the metrics.jsonl writer (called by launch.py) |
| `setup_env.sh` | Create the venv (CPU or CUDA) |
| `pilot_A0_A3.sh` | Pod driver used for the 2026-12-02 pilot (example of the tmux driver pattern) |
| `plot_metrics.py` | Training curves from metrics.jsonl |
| `render_gif.py` | Render one episode GIF from a finished run's checkpoints |
| `diag_rollout.py` | Per-phase rollout diagnostics (pollution, apples, cleaning) for trained A0/A3/A3-t runs |
| `random_agent_test.py` | Random policies at several start pollutions (no learning) |
| `reset_probe.py` | Reset the river mid-episode; does a trained cleaner react? (2026-12-03) |
| `spawn_rate_test.py` | Scripted cleaners vs dirt spawn rate (2026-12-04) |
| `clean_bouts.py` | Count cleaning bouts per agent and whether they follow a respawn (2026-12-04) |
| `a5a_probe.py` | Does the A5a designated bit move the cleaning? (2026-12-04) |
| `trigger_probe.py` | Reset part of the state at step 300 (river, positions, apple counts, time, tracker); which reset restarts cleaning? |
| `trigger_gif.py` | Side-by-side GIF: control vs apple-count reset at step 300 |
