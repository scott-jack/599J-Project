#!/usr/bin/env bash
# Queue for the validation block (notes/plans/2026-12-07_validation.md, from the team's 24-hour plan).
# Default setting: 7 agents, start pollution drawn uniformly from 0.40-0.50 at every episode reset (67-84 dirty
# cells: always just above the 0.4 apple threshold), 7x7 view, stock IPPO (gamma 0.99), 1e8 steps, one network
# per agent. The headline pair (A3-t-noinv vs A0-noinv) is rerun in this setting first, since the earlier
# N=7 runs used a fixed 0.42 start. "noinv" = every agent's apple count hidden (remove_apple_counter).
# Shaped-reward baselines (common, SVO 45 deg, Hughes inequity aversion) are comparison methods only.
#
# Usage on a pod (inside tmux):
#   bash experiments/queue_validation.sh                 # smoke, then every job in priority order, then evaluation
#   LANE=0 bash experiments/queue_validation.sh          # split across pods: LANE=k runs every run i with i % NLANES == k
#   NLANES=3 LANE=2 bash experiments/queue_validation.sh # (NLANES defaults to 2; the smoke stage runs on lane 0 only)
#   ONLY="0 1 2" MAX_HOURS=12 SKIP_SMOKE=1 SKIP_EVAL=1 DRY_RUN=1 WAIT_FOR=<log> EVAL_NAME=<suffix>
# Row 10 as a follow-up on a pod whose lane is still running (3 runs per lane with NLANES=3):
#   ONLY="51 52 53 54 55 56 57 58 59" NLANES=3 LANE=k SKIP_SMOKE=1 EVAL_NAME=_row10 \
#     WAIT_FOR=/workspace/599j/queue_lanek.log bash <copy of this script>   (do not git pull under a running queue)
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}

if [ -n "$WAIT_FOR" ]; then
  echo "waiting for the end of $WAIT_FOR ($(date -u +%H:%MZ))"
  until grep -qx ALL_DONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
T0=$(date +%s)

V="GAMMA=0.99 TOTAL_TIMESTEPS=1e8 GIF_NUM_FRAMES=0 ENV_KWARGS.num_agents=7 ENV_KWARGS.obs_size=7 ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.4,0.5]"
NI="ENV_KWARGS.remove_apple_counter=true"
SVO="ENV_KWARGS.svo=true ENV_KWARGS.svo_ideal_angle_degrees=45 ENV_KWARGS.svo_w=0.5"
IA="ENV_KWARGS.inequity_aversion=true ENV_KWARGS.inequity_aversion_smoothing=0.975"
LOW="ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.25,0.35]"
CAL="GAMMA=0.999 TOTAL_TIMESTEPS=3e8 ENV_KWARGS.obs_size=5 ENV_KWARGS.initial_dirt_fraction=null ENV_KWARGS.initial_dirt_fraction_range=[0.2,0.6]"

# "plan_row|condition|seeds|reward|tag|est_min_per_run|overrides"   (priority order; later overrides win)
# Tags must differ between runs with the same condition and seed: the evaluation finds run dirs by tag.
# (Before 2026-12-08 the common-reward rows had no "common_" prefix, so row 5 shared row 0's tag.)
# Row 3 (no-information baseline at 3e8) is dropped: past papers already report it. Row 0 is the headline
# pair in the new start setting; row 7 (fixed 0.47 map start) is dropped: 0.47 is inside
# the new range. Row 8 keeps Caleb's earlier setting (U[0.2, 0.6]) on purpose.
JOBS=(
  "0|A3-t|0 1 2 3 4 5|individual|noinv_v7_r4050_1e8|35|$V $NI"
  "0|A0|0 1 2 3 4 5|individual|noinv_v7_r4050_1e8|35|$V $NI"
  "1|A2-t|0 1 2 3 4 5|individual|noinv_v7_r4050_1e8|35|$V $NI"
  "4|A0|0 1 2|common|common_v7_r4050_1e8|35|$V"
  "4|A0|0 1 2|individual|svo_v7_r4050_1e8|35|$V $SVO"
  "4|A0|0 1 2|individual|ia_v7_r4050_1e8|35|$V $IA"
  "5|A0|0 1 2|common|common_noinv_v7_r4050_1e8|35|$V $NI"
  "5|A0|0 1 2|individual|svo_noinv_v7_r4050_1e8|35|$V $NI $SVO"
  "5|A0|0 1 2|individual|ia_noinv_v7_r4050_1e8|35|$V $NI $IA"
  "6|A3-t|0 1 2|individual|ia_noinv_v7_r4050_1e8|35|$V $NI $IA"
  "8|A3-t|0 1 2|individual|noinv_v5_rand_g999_3e8|70|$V $NI $CAL"
  "8|A0|0 1 2|individual|noinv_v5_rand_g999_3e8|70|$V $NI $CAL"
  "9|A3-t|0 1 2|individual|noinv_n2_v7_r4050_1e8|12|$V $NI ENV_KWARGS.num_agents=2"
  "9|A0|0 1 2|individual|noinv_n2_v7_r4050_1e8|12|$V $NI ENV_KWARGS.num_agents=2"
  # Row 10 (added Dec 7): below-threshold start U[0.25, 0.35], where apples grow from step 0 and shaped rewards
  # get reward to work with. Tests whether SVO's failure from the dead start comes from the start or from SVO.
  # Appended last so runs 0-50 keep their indices (and lanes) in the queue already running.
  "10|A0|0 1 2|individual|svo_noinv_v7_r2535_1e8|35|$V $NI $SVO $LOW"
  "10|A0|0 1 2|individual|noinv_v7_r2535_1e8|35|$V $NI $LOW"
  "10|A3-t|0 1 2|individual|noinv_v7_r2535_1e8|35|$V $NI $LOW"
)

# Expand to one run per seed, keeping the priority order.
RUNS=()
for j in "${JOBS[@]}"; do
  IFS='|' read -r row cond seeds reward tag est ov <<< "$j"
  for s in $seeds; do RUNS+=("$row|$cond|$s|$reward|$tag|$est|$ov"); done
done

run() {  # cond seed reward tag overrides...
  local cond=$1 seed=$2 reward=$3 tag=$4; shift 4
  local s; s=$(date +%s)
  if [ -n "$DRY_RUN" ]; then echo "DRY $cond s$seed $reward $tag -- $*"; return 0; fi
  # shellcheck disable=SC2068
  $PY scripts/launch.py --env cleanup_suffix --condition "$cond" --seed "$seed" --reward "$reward" --out-root "$OUT" --tag "$tag" -- $@
  local rc=$?
  echo "RESULT cond=$cond seed=$seed reward=$reward tag=$tag rc=$rc secs=$(( $(date +%s) - s ))"
  return $rc
}

smoke_check() {  # run_dir [needs_bank]
  $PY - "$1" "$2" <<"PYEOF"
import json, sys, glob
R, bank = sys.argv[1], sys.argv[2] == "bank"
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "apples_eaten_per_agent", "clean_hits_per_agent", "value_ev"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need)
ok = ok and len(glob.glob(R + "/evaluation/*/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*_[0-9].pkl")) == 7
if bank:
    ok = ok and len(glob.glob(R + "/checkpoints/individual/*_a2_bank.pkl")) == 1
print("SMOKE_CHECK", "PASS" if ok else "FAIL", R.split("/")[-1], "updates", len(rows))
print("last:", {k: round(rows[-1][k], 3) for k in need if rows[-1].get(k) is not None})
w = [r["wall_time_s"] for r in rows]
print("s/update:", [round(b - a, 1) for a, b in zip(w, w[1:])])
sys.exit(0 if ok else 1)
PYEOF
}

if [ -z "$SKIP_SMOKE" ] && [ -z "$DRY_RUN" ] && [ "${LANE:-0}" = "0" ]; then
  for spec in "A2-t|individual|bank|$V $NI" "A0|individual||$V $NI $IA"; do
    IFS='|' read -r cond reward bank ov <<< "$spec"
    # shellcheck disable=SC2086
    run "$cond" 0 "$reward" smoke2e6 $ov TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20 || { echo "SMOKE_RUN_FAILED $cond"; echo ALL_DONE; exit 1; }
    R=$(ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s0_smoke2e6_* | head -1)
    smoke_check "$R" "$bank" || { echo "QUEUE_NOT_STARTED"; echo ALL_DONE; exit 1; }
  done
fi

if [ -n "$ONLY" ]; then ORDER=($ONLY); else ORDER=("${!RUNS[@]}"); fi
echo "runs: ${#RUNS[@]} (lane ${LANE:-all})"
for i in "${ORDER[@]}"; do
  if [ -n "$LANE" ] && [ $(( i % ${NLANES:-2} )) != "$LANE" ]; then continue; fi
  IFS='|' read -r row cond seed reward tag est ov <<< "${RUNS[$i]}"
  if [ -n "$MAX_HOURS" ]; then
    end_min=$(( ( $(date +%s) - T0 ) / 60 + est ))
    if [ "$end_min" -gt "$(awk "BEGIN{print int($MAX_HOURS*60)}")" ]; then
      echo "SKIP run $i (row $row $cond s$seed $tag): would end at ~${end_min} min > MAX_HOURS=$MAX_HOURS"; continue
    fi
  fi
  echo "RUN $i/${#RUNS[@]} row $row: $cond s$seed $reward $tag (est ${est} min) at $(date -u +%H:%MZ)"
  # shellcheck disable=SC2086
  run "$cond" "$seed" "$reward" "$tag" $ov
done

# Evaluation (256 episodes per run), on this pod's GPU. Results also go to the queue log.
if [ -z "$SKIP_EVAL" ] && [ -z "$DRY_RUN" ]; then
  mkdir -p "$OUT/eval"
  echo "EVAL start $(date -u +%H:%MZ)"
  LIST="$OUT/eval/runs_lane${LANE:-all}${EVAL_NAME}.txt"; : > "$LIST"
  for i in "${ORDER[@]}"; do  # exactly this queue's runs (older runs on the pod are left out)
    if [ -n "$LANE" ] && [ $(( i % ${NLANES:-2} )) != "$LANE" ]; then continue; fi
    IFS='|' read -r row cond seed reward tag est ov <<< "${RUNS[$i]}"
    ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s${seed}_${tag}_* 2>/dev/null | head -1 >> "$LIST"
  done
  # shellcheck disable=SC2046
  PYTHONPATH=. $PY scripts/eval_runs.py --episodes 256 --json "$OUT/eval/eval_lane${LANE:-all}${EVAL_NAME}.json" \
    $(cat "$LIST") 2>&1 | grep -v -i warn
  # Row 2 (probes): on this lane's row-0 shared-information runs (no outside checkpoints).
  PROBE=$(for i in "${ORDER[@]}"; do
    if [ -n "$LANE" ] && [ $(( i % ${NLANES:-2} )) != "$LANE" ]; then continue; fi
    IFS='|' read -r row cond seed reward tag est ov <<< "${RUNS[$i]}"
    [ "$row" = 0 ] && [ "$cond" = A3-t ] && ls -dt "$OUT"/runs/*cleanup_suffix_${cond}_s${seed}_${tag}_* 2>/dev/null | head -1
  done)
  if [ -n "$PROBE" ]; then
    echo "PROBES start $(date -u +%H:%MZ)"
    # shellcheck disable=SC2086
    PYTHONPATH=. $PY scripts/probe_runs.py --episodes 128 $PROBE 2>&1 | grep -v -i warn | tee "$OUT/eval/probes_lane${LANE:-all}${EVAL_NAME}.txt"
  fi
  echo "EVAL done $(date -u +%H:%MZ)"
fi
echo ALL_DONE
