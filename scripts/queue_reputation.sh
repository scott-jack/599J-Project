#!/usr/bin/env bash
# Queue for the reputation block (logistics/plans/2026-12-08_reputation.md).
# Question: is reputation information (who has recently cleaned, who has recently eaten) enough for selfish
# agents to sustain the commons, with rewards unchanged? A 2x2 over the validation block's headline setting:
#   shared river information (no / yes) x reputation (real / shuffled onto the wrong bodies).
# The no-reputation cells are the validation block's headline runs (A0-noinv, A3-t-noinv; 6 seeds each).
# Setting, as validation row 0: 7 agents, start pollution U[0.40, 0.50] redrawn at every reset, 7x7 view,
# gamma 0.99, 1e8 steps, apple counters hidden, individual reward.
#
# Usage on a pod (inside tmux):
#   NLANES=3 LANE=k bash scripts/queue_reputation.sh   # k = 0, 1, 2; the smoke stage runs on lane 0 only
#   ONLY="0 1" SKIP_SMOKE=1 SKIP_EVAL=1 DRY_RUN=1 WAIT_FOR=<log>
#   SEEDS="3 4 5" EVAL_NAME=rep2 SKIP_SMOKE=1   # more seeds; eval outputs eval/eval_rep2_laneK.json etc.
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}

if [ -n "$WAIT_FOR" ]; then
  echo "waiting for the end of $WAIT_FOR ($(date -u +%H:%MZ))"
  until grep -qx ALL_DONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi

V="GAMMA=0.99 TOTAL_TIMESTEPS=1e8 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=7 ENV_KWARGS.obs_size=7 ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.4,0.5] ENV_KWARGS.remove_apple_counter=true"
TAG=noinv_v7_r4050_1e8  # the condition name in the run dir already tells the four cells apart

# "condition|seeds|est_min_per_run"   (priority order: seeds interleave so every lane gets one seed of each)
JOBS=(
  "A0R|0 1 2|30"
  "A0Rs|0 1 2|30"
  "A3-tR|0 1 2|30"
  "A3-tRs|0 1 2|30"
)
RUNS=()
for j in "${JOBS[@]}"; do
  IFS='|' read -r cond seeds est <<< "$j"
  seeds=${SEEDS:-$seeds}
  for s in $seeds; do RUNS+=("$cond|$s|$est"); done
done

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

smoke_check() {  # run_dir
  $PY - "$1" <<"PYEOF"
import json, sys, glob
R = sys.argv[1]
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "apples_eaten_per_agent", "clean_hits_per_agent", "value_ev", "zap_hit_low_rep_share"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/*/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*_[0-9].pkl")) == 7
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows))
print("last:", {k: round(rows[-1][k], 3) for k in need if rows[-1].get(k) is not None})
w = [r["wall_time_s"] for r in rows]
print("s/update:", [round(b - a, 1) for a, b in zip(w, w[1:])])
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ] && [ "${LANE:-0}" = "0" ]; then
  for cond in A0R A3-tRs; do
    # shellcheck disable=SC2086
    run "$cond" 0 smoke2e6 $V TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s0_smoke2e6_* | head -1)
    smoke_check "$R" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else ORDER=("${!RUNS[@]}"); fi
mine() { [ -z "$LANE" ] || [ $(( $1 % ${NLANES:-3} )) = "$LANE" ]; }
echo "runs: ${#RUNS[@]} (lane ${LANE:-all})"
for i in "${ORDER[@]}"; do
  mine "$i" || continue
  IFS='|' read -r cond seed est <<< "${RUNS[$i]}"
  echo "RUN $i/${#RUNS[@]}: $cond s$seed (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$seed" "$TAG" $V
done

if [ -z "$SKIP_EVAL" ] && [ -z "$DRY_RUN" ]; then
  mkdir -p "$OUT/eval"
  echo "EVAL start $(date -u +%H:%MZ)"
  LIST="$OUT/eval/runs_${EVAL_NAME:-rep}_lane${LANE:-all}.txt"; : > "$LIST"
  for i in "${ORDER[@]}"; do
    mine "$i" || continue
    IFS='|' read -r cond seed est <<< "${RUNS[$i]}"
    ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s${seed}_${TAG}_* 2>/dev/null | head -1 >> "$LIST"
  done
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY scripts/eval_runs.py --episodes 256 --json "$OUT/eval/eval_${EVAL_NAME:-rep}_lane${LANE:-all}.json" \
    $(cat "$LIST") 2>&1 | grep -v -i warn
  # Zap targeting from training (mean of the last 10 updates): who gets zapped, by reputation.
  # zap_hit_low_rep_share ~0.5 = indiscriminate; well above 0.5 = low cleaners are targeted.
  $PY - $(cat "$LIST") <<"PYEOF" | tee "$OUT/eval/zap_${EVAL_NAME:-rep}_lane${LANE:-all}.txt"
import json, os, sys
keys = ["zap_hits_per_episode", "zap_hit_low_rep_share", "zap_hit_river_share", "zapped_low_rep", "zapped_high_rep"]
for R in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(R, "metrics.jsonl"))][-10:]
    vals = {k: round(sum(r.get(k, 0.0) for r in rows) / len(rows), 3) for k in keys}
    print("ZAP", os.path.basename(R), vals)
PYEOF
  # Who gets zapped, from evaluation rollouts (cleaners vs the rest; scripts/zap_targets.py)
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY scripts/zap_targets.py $(cat "$LIST") --episodes 64 \
    --json "$OUT/eval/zap_targets_${EVAL_NAME:-rep}_lane${LANE:-all}.json" 2>&1 | grep -E "^ZAP|^    " \
    | tee "$OUT/eval/zap_targets_${EVAL_NAME:-rep}_lane${LANE:-all}.txt"
  echo "EVAL done $(date -u +%H:%MZ)"
fi
echo ALL_DONE
