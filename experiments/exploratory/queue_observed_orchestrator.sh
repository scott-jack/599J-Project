#!/usr/bin/env bash
# Queue for notes/plans/2026-12-04_observed_orchestrator.md.
# The orchestrator knows only what the agents saw (union of their 5x5 views with a last-seen memory),
# their reported positions and the clock. 5x5 view for everyone, random start pollution U[0.2, 0.6],
# gamma 0.999, 3e8 steps, seed 0, 7 agents. Rewards unchanged.
#
# Usage on a pod (inside tmux):
#   bash experiments/exploratory/queue_observed_orchestrator.sh
#   ONLY="0 1 2 3" MAX_HOURS=9 EST_3E8=110 bash experiments/exploratory/queue_observed_orchestrator.sh
#   LANE=0 NLANES=2 ... / SKIP_SMOKE=1 / DRY_RUN=1 / STOP_POD=1 (only with a network volume!)
# Jobs are in priority order.
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}
LANE=${LANE:-0}
NLANES=${NLANES:-1}
T0=$(date +%s)  # MAX_HOURS counts from here, smoke stage included

COMMON="GAMMA=0.999 TOTAL_TIMESTEPS=3e8 GIF_NUM_FRAMES=0 ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6] ENV_KWARGS.obs_size=5"

# "condition|tag|hydra overrides"
JOBS=(
  "A3o|v5_rand_g999_3e8|$COMMON"     # 0 baseline: observed-only suffix (+ coverage)
  "A3oP|v5_rand_g999_3e8|$COMMON"    # 1 apple pointer to everyone: is the pointer worth having?
  "A3oPg|v5_rand_g999_3e8|$COMMON"   # 2 pointer only while own cleaning EMA >= 0.1 (information as reward)
  "A3oPgs|v5_rand_g999_3e8|$COMMON"  # 3 control for 2: access set by another agent's cleaning
  "A3oC|v5_rand_g999_3e8|$COMMON"    # 4 rotating "clean now" recommendations
  "A3oT|v5_rand_g999_3e8|$COMMON"    # 5 observed distance-to-threshold + growth chance
  "A0|v5_rand_g999_3e8|$COMMON"      # 6 no-information baseline
  "A3|v5_rand_g999_3e8|$COMMON"      # 7 all-knowing suffix (upper bound on what partial observation costs)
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
need = ["collective_return", "clean_hits_per_agent", "pointer_access_rate", "clean_rate_assigned",
        "clean_rate_unassigned", "gs_o_pollution", "o_pollution_abs_err", "gs_o_river_cov",
        "equality", "start_pollution", "value_ev"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/cleanup/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*.pkl")) == 7
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows), "wall", rows[-1].get("wall_time_s"))
print("last:", {k: (round(rows[-1][k], 3) if rows[-1].get(k) is not None else None) for k in need})
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ]; then
  for spec in "A3oPg|smoke2e6|$COMMON" "A3oC|smoke2e6|$COMMON" "A3oT|smoke2e6|$COMMON"; do
    IFS='|' read -r cond tag ov <<< "$spec"
    # shellcheck disable=SC2086
    run "$cond" "$tag" $ov TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s0_${tag}_* | head -1)
    smoke_check "$R" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else
  ORDER=(); for i in "${!JOBS[@]}"; do [ $(( i % NLANES )) -eq "$LANE" ] && ORDER+=("$i"); done
fi
for i in "${ORDER[@]}"; do
  IFS='|' read -r cond tag ov <<< "${JOBS[$i]}"
  est=${EST_3E8:-110}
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
