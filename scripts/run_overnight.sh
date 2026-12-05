#!/usr/bin/env bash
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SEEDS="${SEEDS:-0}"
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
elif [[ "$#" -gt 0 ]]; then
    echo "Usage: SEEDS='0 1 2' $0 [--dry-run]" >&2
    exit 2
fi

read -r -a SEED_LIST <<< "${SEEDS//,/ }"
RUNS_DIR="${OUT_ROOT:-$REPO_ROOT/results_local}/runs"
LOG_PATH="$REPO_ROOT/results_local/overnight_driver.log"
if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$REPO_ROOT/results_local"
fi

is_finished_run() {
    python - "$RUNS_DIR" "$1" "$2" <<'PY'
import json
import math
import sys
from pathlib import Path

runs_dir, wanted_tag, wanted_seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for metadata_path in runs_dir.glob("*/run_meta.json"):
    run_dir = metadata_path.parent
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        continue
    if metadata.get("tag") != wanted_tag or metadata.get("seed") != wanted_seed:
        continue
    if metadata.get("return_code") != 0:
        continue
    config_path = run_dir / "resolved_config.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not config_path.is_file() or not metrics_path.is_file():
        continue
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with metrics_path.open(encoding="utf-8") as metrics_file:
            rows = [json.loads(line) for line in metrics_file if line.strip()]
        if not rows:
            continue
        total = float(config["TOTAL_TIMESTEPS"])
        num_steps = int(config["NUM_STEPS"])
        num_envs = int(config["NUM_ENVS"])
        num_agents = int(config["ENV_KWARGS"]["num_agents"])
        update_size = num_steps * num_envs
        full_budget = math.floor(total / update_size) * update_size
        final_env_step = int(rows[-1]["env_step"])
        checkpoints = list((run_dir / "checkpoints" / "individual").glob("*.pkl"))
        if final_env_step != full_budget or len(checkpoints) < num_agents:
            continue
        if metadata.get("condition") not in ("A0", "A1", "A3", "B", "A3B"):
            continue
        print(run_dir)
        raise SystemExit(0)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        continue
raise SystemExit(1)
PY
}

run_one() {
    local seed="$1"
    local tag="$2"
    local condition="$3"
    local remove_counter="$4"
    local include_history="$5"
    local dirt_scale="$6"
    local command=(
        python -u scripts/launch.py
        --env cleanup_suffix
        --condition "$condition"
        --seed "$seed"
        --tag "$tag"
        --no-gif
        --
        ENV_KWARGS.num_agents=2
        ENV_KWARGS.randomize_start_pollution=true
        ENV_KWARGS.start_pollution_max=0.15
        ENV_KWARGS.remove_apple_counter="$remove_counter"
        ENV_KWARGS.dirt_spawn_scale="$dirt_scale"
        suffix_include_history="$include_history"
        history_window=50
    )

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf 'run tag=%s seed=%s: ' "$tag" "$seed"
        printf '%q ' "${command[@]}"
        printf '\n'
        return
    fi

    if [[ -f "$REPO_ROOT/results_local/STOP" ]]; then
        echo "STOP file detected; exiting before tag=$tag seed=$seed"
        exit 0
    fi
    if is_finished_run "$tag" "$seed" >/dev/null; then
        printf '%s tag=%s seed=%s exit_code=SKIPPED wall_seconds=0\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$tag" "$seed" >> "$LOG_PATH"
        echo "Skipping finished run tag=$tag seed=$seed"
        return
    fi

    local start_time="$SECONDS"
    "${command[@]}"
    local exit_code="$?"
    local wall_seconds="$((SECONDS - start_time))"
    printf '%s tag=%s seed=%s exit_code=%s wall_seconds=%s\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$tag" "$seed" "$exit_code" "$wall_seconds" \
        >> "$LOG_PATH"
    echo "Completed tag=$tag seed=$seed exit_code=$exit_code wall_seconds=$wall_seconds"
}

for seed in "${SEED_LIST[@]}"; do
    run_one "$seed" "all_A0" "A0" true true 0.5
    run_one "$seed" "all_A1" "A1" true true 0.5
    run_one "$seed" "all_A3B" "A3B" true true 0.5

    run_one "$seed" "hist_A0" "A0" true true 1.0
    run_one "$seed" "hist_A1" "A1" true true 1.0
    run_one "$seed" "hist_A3" "A3" true true 1.0
    run_one "$seed" "hist_B" "B" true true 1.0
    run_one "$seed" "hist_A3B" "A3B" true true 1.0

    run_one "$seed" "base_A0" "A0" false false 1.0
    run_one "$seed" "base_A1" "A1" false false 1.0
    run_one "$seed" "base_A3" "A3" false false 1.0

    run_one "$seed" "slowdirt_A0" "A0" false false 0.5
    run_one "$seed" "slowdirt_A1" "A1" false false 0.5
    run_one "$seed" "slowdirt_A3" "A3" false false 0.5
done
