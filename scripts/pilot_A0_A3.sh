#!/usr/bin/env bash
# A3 smoke test (2e6 steps, 20-frame GIF). If it passes, run the 1-seed pilot: A0 then A3 at 1e8 with the GIF.
cd /workspace/599J-Project
PY=/workspace/venv/bin/python
OUT=/workspace/599j
S=$(date +%s)
$PY scripts/launch.py --env cleanup_suffix --condition A3 --seed 0 --out-root $OUT --tag smoke2e6 -- TOTAL_TIMESTEPS=2e6 GIF_NUM_FRAMES=20
RC=$?
echo "SMOKE rc=$RC secs=$(( $(date +%s) - S ))"
R=$(ls -dt $OUT/runs/*cleanup_suffix_A3_s0_smoke2e6* | head -1)
$PY - "$R" <<"PYEOF"
import json, sys, glob
R = sys.argv[1]
rows = [json.loads(l) for l in open(R + "/metrics.jsonl")]
need = ["collective_return", "gs_pollution", "pollution_bin_9", "value_ev", "clean_actions_per_agent"]
ok = len(rows) >= 7 and all(k in rows[-1] for k in need) and all(v is not None for r in rows for v in r.values())
ok = ok and len(glob.glob(R + "/evaluation/cleanup/*.gif")) == 1 and len(glob.glob(R + "/checkpoints/individual/*.pkl")) == 7
print("SMOKE_CHECK", "PASS" if ok else "FAIL", "updates", len(rows), "wall", rows[-1].get("wall_time_s"))
print("last:", {k: round(rows[-1][k], 3) for k in need})
sys.exit(0 if ok else 1)
PYEOF
CHK=$?
if [ $RC -ne 0 ] || [ $CHK -ne 0 ]; then echo "PILOT_NOT_STARTED"; echo ALL_DONE; exit 1; fi
for C in A0 A3; do
  S=$(date +%s)
  $PY scripts/launch.py --env cleanup_suffix --condition $C --seed 0 --out-root $OUT --tag pilot1e8
  echo "PILOT_RESULT cond=$C rc=$? secs=$(( $(date +%s) - S ))"
done
echo ALL_DONE
