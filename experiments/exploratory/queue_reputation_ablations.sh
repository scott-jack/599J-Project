#!/usr/bin/env bash
# Queue for notes/plans/2026-12-03_reputation_and_ablations.md.
# Ablations (1e8) + reputation block B and random-start block C (3e8, both gammas). Seed 0, 7 agents.
#
# Usage on a pod (inside tmux):
#   bash experiments/exploratory/queue_reputation_ablations.sh            # whole queue, one GPU
#   LANE=0 NLANES=2 bash experiments/exploratory/queue_reputation_ablations.sh   # pod 1: jobs 0, 2, 4, ...
#   LANE=1 NLANES=2 bash experiments/exploratory/queue_reputation_ablations.sh   # pod 2: jobs 1, 3, 5, ...
#   SKIP_SMOKE=1 ...  to skip the smoke stage (e.g. on the second pod once the first passed)
#   DRY_RUN=1 ...     print the jobs only
#   ONLY="0 1 4 5"    run only these job indices, in this order (overrides LANE)
#   MAX_HOURS=9       do not start a job that would end after this many hours (estimated
#                     EST_1E8 (default 35) min per 1e8 job, EST_3E8 (default 100) per 3e8 job; 4090 numbers), from queue start
#   STOP_POD=1        stop this RunPod pod when the queue ends (runpodctl stop pod $RUNPOD_POD_ID),
#                     so an unattended pod does not keep billing GPU time. /workspace is kept.
# Jobs are in priority order: stop the queue at any point and the most important runs are done.
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}
LANE=${LANE:-0}
NLANES=${NLANES:-1}
T0=$(date +%s)  # MAX_HOURS counts from here, smoke stage included

RAND="ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6]"
G999="GAMMA=0.999"
L3="TOTAL_TIMESTEPS=3e8 GIF_NUM_FRAMES=0"  # no GIF on long runs (saves ~8 min each); render from checkpoints later

# "condition|tag|hydra overrides"
JOBS=(
  # Ablations, 1e8, pilot setup (start pollution 0.3). Baselines: pilot A0 / A3 runs.
  "A3|g999|$G999"
  "AZ|zero|"
  "A0|g999|$G999"
  # gamma 0.999, 3e8. B: reputation (start 0.3). C: random start.
  "A3|B_g999_3e8|$G999 $L3"
  "A3R|B_g999_3e8|$G999 $L3"
  "A3Rs|B_g999_3e8|$G999 $L3"
  "A3I|B_g999_3e8|$G999 $L3"
  "A3|C_rand_g999_3e8|$G999 $L3 $RAND"
  # gamma 0.99, 3e8. Same 5 runs.
  "A3|B_g99_3e8|$L3"
  "A3R|B_g99_3e8|$L3"
  "A3Rs|B_g99_3e8|$L3"
  "A3I|B_g99_3e8|$L3"
  "A3|C_rand_g99_3e8|$L3 $RAND"
)

run() {  # cond tag overrides...
  local cond=$1 tag=$2; shift 2
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $cond $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env cleanup_suffix --condition "$cond" --seed 0 --out-root "$OUT" --tag "$tag" -- $@
  local rc=$?
  echo "RESULT cond=$cond tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

smoke_check() {  # run_dir
  $PY - "$1" <<"PYEOF"
import json, sys, glob
R = sys.argv[1]
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "clean_hits_per_agent", "zap_hit_low_rep_share", "zap_hit_river_share",
        "equality", "start_pollution", "value_ev"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/cleanup/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*.pkl")) == 7
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows), "wall", rows[-1].get("wall_time_s"))
print("last:", {k: (round(rows[-1][k], 3) if rows[-1].get(k) is not None else None) for k in need})
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ]; then
  for spec in "AZ|smoke2e6|" "A3R|smoke2e6|" "A3|smoke2e6_rand|$G999 $RAND"; do
    IFS='|' read -r cond tag ov <<< "$spec"
    # shellcheck disable=SC2086
    run "$cond" "$tag" TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 $ov || { echo "SMOKE_RUN_FAILED $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s0_${tag}_* | head -1)
    smoke_check "$R" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else
  ORDER=(); for i in "${!JOBS[@]}"; do [ $(( i % NLANES )) -eq "$LANE" ] && ORDER+=("$i"); done
fi
for i in "${ORDER[@]}"; do
  IFS='|' read -r cond tag ov <<< "${JOBS[$i]}"
  est=${EST_1E8:-35}; [[ "$ov" == *3e8* ]] && est=${EST_3E8:-100}
  if [ -n "$MAX_HOURS" ]; then
    end_min=$(( ( $(date +%s) - T0 ) / 60 + est ))
    if [ "$end_min" -gt "$(awk "BEGIN{print int($MAX_HOURS*60)}")" ]; then
      echo "SKIP job $i ($cond $tag): would end at ~${end_min} min > MAX_HOURS=$MAX_HOURS"; continue
    fi
  fi
  echo "JOB $i/${#JOBS[@]}: $cond $tag (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$tag" $ov
done
echo ALL_DONE
if [ -n "$STOP_POD" ] && [ -z "$DRY_RUN" ]; then
  echo "Stopping pod ${RUNPOD_POD_ID:-?} in 60 s (STOP_POD=1)"; sleep 60
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "STOP_POD_FAILED: stop the pod by hand"
fi
