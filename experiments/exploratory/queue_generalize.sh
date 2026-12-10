#!/usr/bin/env bash
# Queue for notes/plans/2026-12-06_generalizable_information.md.
# Does the A3oT result generalize? Seeds (D), learned forecast (A) and its horizon (B), Harvest (C),
# fixed start (E), gap only (F). 5x5 view, gamma 0.999, 3e8 steps, 7 agents, individual reward.
#
# Usage on a pod (inside tmux):
#   bash experiments/exploratory/queue_generalize.sh
#   ONLY="0 1 2" MAX_HOURS=12 EST_3E8=70 bash experiments/exploratory/queue_generalize.sh
#   SKIP_SMOKE=1 / DRY_RUN=1 / STOP_POD=1 (only with a network volume!)
# Jobs are in priority order.
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}
T0=$(date +%s)  # MAX_HOURS counts from here, smoke stage included

BASE="GAMMA=0.999 TOTAL_TIMESTEPS=3e8 GIF_NUM_FRAMES=0 ENV_KWARGS.obs_size=5"
RAND="ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6]"
CL="$BASE $RAND"   # Cleanup, random start pollution U[0.2, 0.6] (as in the observed-orchestrator block)
HV="$BASE"         # Harvest

# "env|condition|seed|tag|hydra overrides"
JOBS=(
  "cleanup_suffix|A3oT|1|v5_rand_g999_3e8|$CL"                         # 0  D: seed 1
  "cleanup_suffix|A3o|1|v5_rand_g999_3e8|$CL"                          # 1  D: seed 1
  "cleanup_suffix|A3oF|0|H200_v5_rand_g999_3e8|$CL FORECAST_HORIZON=200" # 2  A: learned forecast, long horizon
  "cleanup_suffix|A3oF|0|H20_v5_rand_g999_3e8|$CL FORECAST_HORIZON=20"   # 3  B: short horizon
  "cleanup_suffix|A3oT|2|v5_rand_g999_3e8|$CL"                         # 4  D: seed 2
  "cleanup_suffix|A3o|2|v5_rand_g999_3e8|$CL"                          # 5  D: seed 2
  "harvest_suffix|A0|0|v5_g999_3e8|$HV"                                # 6  C: Harvest baseline
  "harvest_suffix|A3o|0|v5_g999_3e8|$HV"                               # 7  C: Harvest observed suffix
  "harvest_suffix|A3oF|0|H200_v5_g999_3e8|$HV FORECAST_HORIZON=200"    # 8  C: Harvest learned forecast
  "cleanup_suffix|A3oT|0|v5_fixed03_g999_3e8|$BASE ENV_KWARGS.initial_dirt_fraction=0.3"  # 9  E: fixed start 0.3
  "cleanup_suffix|A3oG|0|v5_rand_g999_3e8|$CL"                         # 10 F: distance to the tipping point only
)

run() {  # env cond seed tag overrides...
  local env=$1 cond=$2 seed=$3 tag=$4; shift 4
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $env $cond s$seed $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env "$env" --condition "$cond" --seed "$seed" --out-root "$OUT" --tag "$tag" -- $@
  local rc=$?
  echo "RESULT env=$env cond=$cond seed=$seed tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

smoke_check() {  # run_dir
  $PY - "$1" <<"PYEOF"
import json, sys, glob
R = sys.argv[1]
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "apples_eaten_per_agent", "equality", "value_ev", "forecast_r2", "forecast_mean"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/*/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*_[0-9].pkl")) == 7
ok = ok and len(glob.glob(R + "/checkpoints/individual/*_forecaster.pkl")) == 1
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows), "wall", rows[-1].get("wall_time_s"))
print("last:", {k: (round(rows[-1][k], 3) if rows[-1].get(k) is not None else None) for k in need})
w = [r["wall_time_s"] for r in rows]
print("s/update:", [round(b - a, 1) for a, b in zip(w, w[1:])])
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ]; then
  for spec in "cleanup_suffix|A3oF|smoke2e6|$CL" "harvest_suffix|A3oF|smoke2e6|$HV"; do
    IFS='|' read -r env cond tag ov <<< "$spec"
    # shellcheck disable=SC2086
    run "$env" "$cond" 0 "$tag" $ov TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED $env $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*${env}_${cond}_s0_${tag}_* | head -1)
    smoke_check "$R" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else ORDER=("${!JOBS[@]}"); fi
for i in "${ORDER[@]}"; do
  IFS='|' read -r env cond seed tag ov <<< "${JOBS[$i]}"
  est=${EST_3E8:-70}
  if [ -n "$MAX_HOURS" ]; then
    end_min=$(( ( $(date +%s) - T0 ) / 60 + est ))
    if [ "$end_min" -gt "$(awk "BEGIN{print int($MAX_HOURS*60)}")" ]; then
      echo "SKIP job $i ($env $cond s$seed $tag): would end at ~${end_min} min > MAX_HOURS=$MAX_HOURS"; continue
    fi
  fi
  echo "JOB $i/${#JOBS[@]}: $env $cond s$seed $tag (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$env" "$cond" "$seed" "$tag" $ov
done
echo ALL_DONE
if [ -n "$STOP_POD" ] && [ -z "$DRY_RUN" ]; then
  echo "Stopping pod ${RUNPOD_POD_ID:-?} in 60 s (STOP_POD=1)"; sleep 60
  runpodctl stop pod "$RUNPOD_POD_ID" || echo "STOP_POD_FAILED: stop the pod by hand"
fi
