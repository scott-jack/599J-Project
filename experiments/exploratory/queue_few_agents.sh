#!/usr/bin/env bash
# Queue: does shared information help when each agent matters more? (fewer agents = more pivotal)
# Same setup as the observed-orchestrator block (5x5 view, random start U[0.2,0.6], gamma 0.999, 3e8,
# individual reward, pollution rate unchanged) with num_agents = 3 and 2. Seed 0.
# Prediction if the barrier is the incentive: the A3oT/A3o gain over A0 grows as N falls.
#
# Usage on a pod (inside tmux):
#   bash experiments/exploratory/queue_few_agents.sh
#   WAIT_FOR=/workspace/queue4.log bash experiments/exploratory/queue_few_agents.sh   # start after that log shows ALL_DONE
#   ONLY="0 1" MAX_HOURS=8 EST_3E8=45 SKIP_SMOKE=1 DRY_RUN=1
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

# "condition|num_agents|tag"   (priority order)
JOBS=(
  "A0|3|n3_v5_rand_g999_3e8"     # 0
  "A3oT|3|n3_v5_rand_g999_3e8"   # 1
  "A3o|3|n3_v5_rand_g999_3e8"    # 2
  "A0|2|n2_v5_rand_g999_3e8"     # 3
  "A3oT|2|n2_v5_rand_g999_3e8"   # 4
  "A3o|2|n2_v5_rand_g999_3e8"    # 5
  "A3|3|n3_v5_rand_g999_3e8"     # 6  all-knowing upper bound
  "A3|2|n2_v5_rand_g999_3e8"     # 7
)

run() {  # cond n tag overrides...
  local cond=$1 n=$2 tag=$3; shift 3
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $cond n$n $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env cleanup_suffix --condition "$cond" --seed 0 --out-root "$OUT" --tag "$tag" -- $@ ENV_KWARGS.num_agents=$n
  local rc=$?
  echo "RESULT env=cleanup_suffix cond=$cond n=$n tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

smoke_check() {  # run_dir n
  $PY - "$1" "$2" <<"PYEOF"
import json, sys, glob
R, n = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "apples_eaten_per_agent", "clean_hits_per_agent", "value_ev"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/*/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*_[0-9].pkl")) == n
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows))
print("last:", {k: (round(rows[-1][k], 3) if rows[-1].get(k) is not None else None) for k in need})
w = [r["wall_time_s"] for r in rows]
print("s/update:", [round(b - a, 1) for a, b in zip(w, w[1:])])
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ]; then
  for n in 2 3; do
    # shellcheck disable=SC2086
    run A3oT "$n" "n${n}_smoke2e6" $CL TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED n$n"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_suffix_A3oT_s0_n${n}_smoke2e6_* | head -1)
    smoke_check "$R" "$n" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else ORDER=("${!JOBS[@]}"); fi
for i in "${ORDER[@]}"; do
  IFS='|' read -r cond n tag <<< "${JOBS[$i]}"
  est=${EST_3E8:-60}
  if [ -n "$MAX_HOURS" ]; then
    end_min=$(( ( $(date +%s) - T0 ) / 60 + est ))
    if [ "$end_min" -gt "$(awk "BEGIN{print int($MAX_HOURS*60)}")" ]; then
      echo "SKIP job $i ($cond n$n $tag): would end at ~${end_min} min > MAX_HOURS=$MAX_HOURS"; continue
    fi
  fi
  echo "JOB $i/${#JOBS[@]}: $cond n$n $tag (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$n" "$tag" $CL
done
echo ALL_DONE
