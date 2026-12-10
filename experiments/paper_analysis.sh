#!/usr/bin/env bash
# Post-hoc analyses for the paper, run on each pod after its training queues have finished
# (experiments/queue_validation.sh, queue_reputation.sh, queue_agents.sh already write eval/eval_*.json,
# eval/probes_*.txt, eval/zap_targets_*.json and eval/figS_agents/).
#
# This script collects the analyses that were run by hand during the project, with the settings the paper
# reports, and writes them under the names scripts/paper_figures.py and scripts/paper_tables.py read:
#
#   eval/social_laneK.json            Fig. 5   social outcome metrics (scripts/social_metrics.py, 128 episodes)
#   eval/suffix_ablation_laneK.json   Tab. D.2 shared inputs held at their mean (scripts/suffix_ablation.py, 128)
#   eval/fig2/*.npz                   Fig. 4, Tab. B.1  roles + false "clean" reading, main setting (fig2_rollouts.py, 128)
#   eval/figS_n2/*.npz                Fig. B.2, Tab. B.1  the same with two agents
#   eval/fig4/*.npz                   Tab. B.1 alternate-setting row
#   eval/fig7_low/*.npz               (fig7_settings, not in the final paper) healthy-start runs
#   eval/transfer_laneK.json          Tab. D.3 trained policies at other start pollutions (scripts/transfer_eval.py)
#   eval/frames_A3-t_s0.npz, eval/frames/   Fig. 1  environment frame (lane 0 only)
#
# Usage on a pod (inside tmux), one lane per pod as in the queues:
#   NLANES=3 LANE=k bash experiments/paper_analysis.sh
#   ONLY="social ablation fig2 transfer frames" DRY_RUN=1   # pick steps; print the commands only
# Every step only sees the run dirs on this pod, so the lanes split the work the same way the queues did.
cd "${REPO:-/workspace/599J-Project}" || exit 1
PY=${PY:-/workspace/venv/bin/python}
OUT=${OUT:-/workspace/599j}
L=${LANE:-all}
STEPS=${ONLY:-"social ablation fig2 transfer frames"}
MAIN=noinv_v7_r4050_1e8

runs() {  # condition tag -> newest run dir per seed for that condition and tag (smoke runs excluded)
  for d in $(ls -d "$OUT"/runs/*cleanup_suffix_"$1"_s?_"$2"_* 2>/dev/null | grep -v smoke); do
    basename "$d" | sed -E "s/.*_cleanup_suffix_$1_(s[0-9])_.*/\1/"
  done | sort -u | while read -r s; do ls -dt "$OUT"/runs/*cleanup_suffix_"$1"_"$s"_"$2"_* | head -1; done
}
do_step() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
run() {  # command...
  echo "+ $*"
  [ -n "$DRY_RUN" ] && return 0
  PYTHONPATH=. "$@" 2>&1 | grep -v -i warn
}
mkdir -p "$OUT/eval"

A3=$(runs A3-t $MAIN)                    # shown the state, main setting
A0=$(runs A0 $MAIN)                      # not shown
COMMON=$(runs A0 common_$MAIN)           # shared group reward
A0R=$(runs A0R $MAIN); A3R=$(runs A3-tR $MAIN)
A3_N2=$(runs A3-t noinv_n2_v7_r4050_1e8)
A3_ALT=$(runs A3-t noinv_v5_rand_g999_3e8)
A3_LOW=$(runs A3-t noinv_v7_r2535_1e8)

# shellcheck disable=SC2086
if do_step social && [ -n "$A0$A3$COMMON$A0R$A3R" ]; then
  run $PY scripts/social_metrics.py $A0 $A3 $COMMON $A0R $A3R --episodes 128 --json "$OUT/eval/social_lane$L.json"
fi
# shellcheck disable=SC2086
if do_step ablation && [ -n "$A3" ]; then
  run $PY scripts/suffix_ablation.py $A3 --episodes 128 --json "$OUT/eval/suffix_ablation_lane$L.json"
fi
# shellcheck disable=SC2086
if do_step fig2; then
  [ -n "$A3" ] && run $PY scripts/fig2_rollouts.py $A3 --episodes 128 --out "$OUT/eval/fig2"
  [ -n "$A3_N2" ] && run $PY scripts/fig2_rollouts.py $A3_N2 --episodes 128 --out "$OUT/eval/figS_n2"
  [ -n "$A3_ALT" ] && run $PY scripts/fig2_rollouts.py $A3_ALT --episodes 128 --out "$OUT/eval/fig4"
  [ -n "$A3_LOW" ] && run $PY scripts/fig2_rollouts.py $A3_LOW --episodes 128 --out "$OUT/eval/fig7_low"
fi
# shellcheck disable=SC2086
if do_step transfer && [ -n "$A3$A3_LOW" ]; then
  run $PY scripts/transfer_eval.py $A3 $A3_LOW --episodes 32 --json "$OUT/eval/transfer_lane$L.json"
fi
if do_step frames && { [ "$L" = 0 ] || [ "$L" = all ]; }; then
  S0=$(echo "$A3" | grep "_A3-t_s0_" | head -1)
  if [ -n "$S0" ]; then
    run $PY scripts/dump_frames.py "$S0" --episodes 4 --out "$OUT/eval/frames_A3-t_s0.npz"
    run $PY scripts/render_frames.py "$OUT/eval/frames_A3-t_s0.npz" 3:256 --out "$OUT/eval/frames"
  fi
fi
echo ALL_DONE
