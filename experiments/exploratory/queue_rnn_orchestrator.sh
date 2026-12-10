#!/usr/bin/env bash
# Queue for notes/plans/2026-12-07_memory_and_learned_orchestrator.md.
# LSTM agents (--env cleanup_rnn_suffix), 3 agents, 5x5 view, random start U[0.2,0.6], gamma 0.999, 3e8 steps,
# individual reward, pollution rate unchanged. Seeds 0 and 1.
#   A0    memory alone            A3oT  task-knowledge reference
#   OLg   learned message, group forecast      OLs  learned message, agents' own surprise
# OLg / OLs: the orchestrator watches for the first 1e8 steps (ORCH_WATCH_STEPS), then broadcasts.
#
# Usage on a pod (inside tmux):
#   bash experiments/exploratory/queue_rnn_orchestrator.sh
#   ONLY="0 1" MAX_HOURS=10 EST_3E8=60 SKIP_SMOKE=1 DRY_RUN=1   WAIT_FOR=<log> (start after that log's ALL_DONE)
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}

if [ -n "$WAIT_FOR" ]; then
  echo "waiting for the end of $WAIT_FOR ($(date -u +%H:%MZ))"
  until grep -qx ALL_DONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
  echo "previous queue done at $(date -u +%H:%MZ)"
fi
T0=$(date +%s)  # MAX_HOURS counts from here

BASE="GAMMA=0.999 TOTAL_TIMESTEPS=3e8 GIF_NUM_FRAMES=0 ENV_KWARGS.obs_size=5"
RAND="ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6]"
CL="$BASE $RAND"

N=3
# "condition|seed"   (priority order)
JOBS=(
  "OLs|0" "OLg|0" "A0|0" "A3oT|0"   # 0-3
  "OLs|1" "OLg|1" "A0|1" "A3oT|1"   # 4-7
)
TAG="n3_v5_rand_g999_3e8"

run() {  # cond seed tag overrides...
  local cond=$1 seed=$2 tag=$3; shift 3
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $cond s$seed $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env cleanup_rnn_suffix --condition "$cond" --seed "$seed" --out-root "$OUT" --tag "$tag" -- $@ ENV_KWARGS.num_agents=$N
  local rc=$?
  echo "RESULT env=cleanup_rnn_suffix cond=$cond seed=$seed tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

smoke_check() {  # run_dir n
  $PY - "$1" "$2" <<"PYEOF"
import json, sys, glob
R, n = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "apples_eaten_per_agent", "clean_hits_per_agent", "value_ev", "orch_r2", "orch_phase"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/*/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*_[0-9].pkl")) == n
ok = ok and len(glob.glob(R + "/checkpoints/individual/*_orchestrator.pkl")) == 1
ok = ok and rows[0]["orch_phase"] == 0 and rows[-1]["orch_phase"] == 1  # watched, then broadcast
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows))
print("last:", {k: (round(rows[-1][k], 3) if rows[-1].get(k) is not None else None) for k in need})
w = [r["wall_time_s"] for r in rows]
print("s/update:", [round(b - a, 1) for a, b in zip(w, w[1:])])
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ]; then
  for cond in OLs OLg; do  # 7 updates: 3 watching, 4 broadcasting
    # shellcheck disable=SC2086
    run "$cond" 0 "n3_smoke2e6" $CL TOTAL_TIMESTEPS=2e6 ORCH_WATCH_STEPS=1e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_rnn_suffix_${cond}_s0_n3_smoke2e6_* | head -1)
    smoke_check "$R" "$N" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else ORDER=("${!JOBS[@]}"); fi
for i in "${ORDER[@]}"; do
  IFS='|' read -r cond seed <<< "${JOBS[$i]}"
  est=${EST_3E8:-60}
  if [ -n "$MAX_HOURS" ]; then
    end_min=$(( ( $(date +%s) - T0 ) / 60 + est ))
    if [ "$end_min" -gt "$(awk "BEGIN{print int($MAX_HOURS*60)}")" ]; then
      echo "SKIP job $i ($cond s$seed): would end at ~${end_min} min > MAX_HOURS=$MAX_HOURS"; continue
    fi
  fi
  echo "JOB $i/${#JOBS[@]}: $cond s$seed $TAG (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$seed" "$TAG" $CL
done
echo ALL_DONE
