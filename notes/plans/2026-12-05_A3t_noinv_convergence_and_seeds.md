# Plan, 2026-12-05: A3-t-noinv and its controls, 5 seeds at 1e8

Written for agents. Read first: `notes/HANDOFF.md` (hard rules: no spending without Andrew's OK),
`notes/results/2026-12-04_noinv/README.md` (the result) and `settings.md` (exact settings), `notes/RUNPOD.md`.

## Why

On 2026-12-04, A3-t-noinv (A3 suffix without time, apple-count observation channels 15-17 hidden) kept the river
clean for the whole episode: ~680 apples per episode vs ~60 for A3-t, with one full-time cleaner. Controls: A3-noinv
(time visible) and A0-noinv (no suffix) did not. Open questions:
1. Does the full-time cleaner appear in other seeds?
2. Do the controls fail in other seeds too, at the same budget?

## Fixed rules for these runs (Andrew, 2026-12-05)

- **No changes to PPO or the training code.** Stock IPPO, stock linear LR anneal to 0 over `TOTAL_TIMESTEPS`, so the
  setup stays consistent with prior work. Do not add a separate LR schedule or periodic checkpoints.
- **One budget for every compared run: `TOTAL_TIMESTEPS=1e8`** (the stock SocialJax budget). The LR schedule depends on
  `TOTAL_TIMESTEPS`, so runs at different budgets are not comparable at any step. The 2026-12-04 A3-t-noinv seed-0 run
  (5e7) is a pilot; it is rerun at 1e8 here.
- `ENT_COEF` stays at 0.01 (default). An entropy sweep is a later, labelled sensitivity check for all conditions.
- No 5e8 run. A longer budget is a different experiment, not the convergence of the 1e8 runs.

## Runs

All: `--env cleanup_suffix --no-gif -- ENV_KWARGS.initial_dirt_fraction=0.42 TOTAL_TIMESTEPS=1e8`, dirt spawn 0.5
(default), individual reward, 7 agents. Everything else as in `../results/2026-12-04_noinv/settings.md`.

| Condition | Seeds | Runs | Note |
| --- | --- | --- | --- |
| A3-t-noinv | 0, 1, 2, 3, 4 | 5 | Main condition |
| A3-noinv | 1, 2, 3, 4 | 4 | Control: time visible. Seed 0 at 1e8 exists (2026-12-04) |
| A0-noinv | 1, 2, 3, 4 | 4 | Control: no suffix. Seed 0 at 1e8 exists (2026-12-04) |

Time on one 4090: ~26 min per run (390 updates x 4.0 s) plus ~1-2 min JIT; 13 runs = ~5.6 h. Trigger probes and
5 full-episode GIFs add ~1 h. About $6 at $0.89/h (Secure Cloud 4090; check the price). Run A3-t-noinv first, so the
main question has an answer even if the session ends early.

Seed-0 control runs on the laptop (copy to the pod only if a probe needs them):
`results_local/runpod_2026-12-04/runs/20261205T044838Z_cleanup_suffix_A3-noinv_s0_start042_1e8_a1cbb42fc9ac`,
`results_local/runpod_2026-12-04/runs/20261205T042255Z_cleanup_suffix_A0-noinv_s0_start042_1e8_a1cbb42fc9ac`.

Driver (on the pod, from `/workspace/599J-Project`, in tmux; pattern from `RUNPOD.md`):

```bash
PY=/workspace/venv/bin/python
run() {  # condition seed
  start=$(date +%s)
  PYTHONPATH=. $PY scripts/launch.py --env cleanup_suffix --condition $1 --seed $2 --no-gif --out-root /workspace/599j \
      --tag start042_1e8 -- ENV_KWARGS.initial_dirt_fraction=0.42 TOTAL_TIMESTEPS=1e8
  echo "RESULT cond=$1 seed=$2 rc=$? secs=$(( $(date +%s) - start ))"
}
for S in 0 1 2 3 4; do run A3-t-noinv $S; done
for S in 1 2 3 4; do run A3-noinv $S; done
for S in 1 2 3 4; do run A0-noinv $S; done
echo ALL_DONE
```

## Things to know before starting

- **The code is not committed or pushed.** The pod clones from GitHub (commit 3bf5c16), so either commit/push first
  (Andrew decides) or rsync the working tree to the pod:
  `rsync -az -e "ssh -p <port>" suffix algorithms scripts tests root@<ip>:/workspace/599J-Project/` plus
  `socialjax/environments/cleanup/clean_up.py`. Then run `PYTHONPATH=. python -m pytest -q tests/test_suffix.py` on the pod.
- **Checkpoints are saved only at the end of a run.** If a run dies, only `metrics.jsonl` is kept (~26 min lost at most).
- Rewards: 7 per apple (`collective_return` x 1000 = reward per episode; / 7 = apples).

## What to report

- Seed table per condition: reward per episode, late pollution (tenths 6-10), share of steps polluted, per-agent reward
  (is there one full-time cleaner? which agent?), and the env step at which late pollution first falls below 0.4.
- Count of seeds that hold the river (late pollution < 0.4) per condition. With 5 vs 5 seeds, report all seeds, not
  only means; IQM with bootstrap CIs (rliable) once there are enough seeds.
- Compare the new A3-t-noinv seed 0 (1e8) with the 5e7 pilot: same cleaner, same switch point in env steps?
- Trigger probe on all runs (`notes/branches/andrew-noinv-results/scripts/trigger_probe.py --time-variants`) and one full-episode GIF per A3-t-noinv seed
  (`scripts/render_gif.py <run_dir> --frames 1000`, ~10 min each with 7 agents).
- Copy everything off the pod once, at the end of the session (Andrew's preference), and verify with a checksum dry-run.

## Later (not tomorrow)

- Entropy sensitivity: `ENT_COEF` in {0.003, 0.01, 0.03}, A3-t-noinv and A3-noinv, 2 seeds each, 1e8.
- A shuffled-suffix control with counts hidden and no time (A2-style), to separate the suffix's information from an
  extra input.
- Deviation probe: force the full-time cleaner to stop cleaning at step 300; is full-time cleaning its own best response?
- Fewer agents (N = 2, 3) or a higher dirt spawn rate, where one cleaner may not be enough.
- Retry the A5a role bit with the count hidden.
