#!/usr/bin/env bash
# Agent-count sweep: where does "show the agents the river's state" stop working?
# Main setting (start pollution U[0.40, 0.50], 7x7 view, gamma 0.99, 1e8 steps, apple counters hidden,
# individual reward) at N = 3, 4, 5, 10, 14 agents with pollution shown (A3-t), plus pollution not shown (A0)
# at 14 as a reference. N = 2 and 7 already exist (validation rows 9 and 0). 3 seeds each.
# Lane k runs seed k of every configuration, longest first, so the lanes finish together.
#
# Usage on a pod (inside tmux):
#   NLANES=3 LANE=k [WAIT_FOR=<queue log that ends in ALL_DONE>] bash experiments/queue_agents.sh
#   DRY_RUN=1 SKIP_EVAL=1
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}

if [ -n "$WAIT_FOR" ]; then
  echo "waiting for the end of $WAIT_FOR ($(date -u +%H:%MZ))"
  until grep -qx ALL_DONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi

V="GAMMA=0.99 TOTAL_TIMESTEPS=1e8 GIF_NUM_FRAMES=0 ENV_KWARGS.obs_size=7 ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.4,0.5] ENV_KWARGS.remove_apple_counter=true"

# "condition|agents|est_min_per_run"   (longest first)
JOBS=(
  "A3-t|14|51"
  "A0|14|51"
  "A3-t|10|38"
  "A3-t|5|21"
  "A3-t|4|17"
  "A3-t|3|14"
)
SEED=${LANE:-0}

run() {  # cond seed tag overrides...
  local cond=$1 seed=$2 tag=$3; shift 3
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $cond s$seed $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env cleanup_suffix --condition "$cond" --seed "$seed" --reward individual --out-root "$OUT" --tag "$tag" -- $@
  local rc=$?
  echo "RESULT cond=$cond seed=$seed tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

echo "runs: ${#JOBS[@]} (lane ${LANE:-0}, seed $SEED)"
for j in "${JOBS[@]}"; do
  IFS='|' read -r cond n est <<< "$j"
  echo "RUN $cond N=$n s$SEED (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$SEED" "noinv_n${n}_v7_r4050_1e8" $V ENV_KWARGS.num_agents=$n
done

if [ -z "$SKIP_EVAL" ] && [ -z "$DRY_RUN" ]; then
  mkdir -p "$OUT/eval"
  echo "EVAL start $(date -u +%H:%MZ)"
  LIST="$OUT/eval/runs_agents_lane${LANE:-0}.txt"; : > "$LIST"
  for j in "${JOBS[@]}"; do
    IFS='|' read -r cond n est <<< "$j"
    ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s${SEED}_noinv_n${n}_v7_r4050_1e8_* 2>/dev/null | head -1 >> "$LIST"
  done
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY scripts/eval_runs.py --episodes 256 --json "$OUT/eval/eval_agents_lane${LANE:-0}.json" \
    $(cat "$LIST") 2>&1 | grep -v -i warn
  # Who cleans, and blind the cleaner (as Fig. 2), for the pollution-shown runs
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY scripts/fig2_rollouts.py $(grep _A3-t_ "$LIST") --out "$OUT/eval/figS_agents" 2>&1 | grep -E "^FIG2|Error|Traceback"
  echo "EVAL done $(date -u +%H:%MZ)"
fi
echo ALL_DONE
