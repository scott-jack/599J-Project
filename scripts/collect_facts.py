#!/usr/bin/env python3
"""Collect run metadata and repository facts into results_facts.md.

This script uses only the Python standard library and does not import JAX.
"""

import json
import math
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
UPSTREAM = "67383704d5e54fb4d49a3dbc7f50afa92ccfa6db"
RUN_ROOTS = ("results_local/runs", "results_local/runs_oldcap")
METRICS = (
    "collective_return",
    "cleaning_rate",
    "equality",
    "frac_steps_polluted",
    "pollution_bin_0",
    "pollution_bin_5",
    "pollution_bin_9",
    "apples_bin_0",
    "apples_bin_5",
    "apples_bin_9",
)
HISTORY_METRICS = ("own_recent_unclipped_max", "history_fraction_at_cap")

FILE_FACTS = {
    ".env.example": "Adds blank environment-variable entries for W&B and VLM API settings.",
    ".gitignore": "Adds ignore rules for local virtual environments, run outputs, logs, secrets, and generated artifacts.",
    "algorithms/IPPO/_runner.py": "Adds optional environment-specific evaluation, resolved-config output, and a GIF-skip path.",
    "algorithms/IPPO/config/ippo_cnn_cleanup.yaml": "Sets the Cleanup view size and adds the optional initial-dirt-fraction setting.",
    "algorithms/IPPO/config/ippo_cnn_cleanup_suffix.yaml": "Adds the Cleanup suffix-run configuration and its suffix/environment flags.",
    "algorithms/IPPO/config/ippo_cnn_harvest_open.yaml": "Sets the Harvest-open view size to the project value.",
    "algorithms/IPPO/ippo_cnn_cleanup_suffix.py": "Adds the independent-agent Cleanup IPPO suffix training path, condition transforms, and training metrics.",
    "logistics/HANDOFF.md": "Adds project handoff rules, experiment constraints, and operating notes.",
    "logistics/RUNBOOK.md": "Adds setup and run instructions for local, Colab, and Linux GPU environments.",
    "logistics/RUNPOD.md": "Adds RunPod-specific setup and operation notes.",
    "logistics/plans/2026-12-03_can_A3_learn_to_clean.md": "Adds a dated plan for testing A3 cleaning behavior.",
    "logistics/research_plan.md": "Adds the shared-state research question, experiment outline, and hypotheses.",
    "logistics/results/2026-12-02_pilot/7-agents_A0_seed-0_frames-250.gif": "Adds a 250-frame pilot GIF for the seven-agent A0 run.",
    "logistics/results/2026-12-02_pilot/7-agents_A3_seed-0_frames-250.gif": "Adds a 250-frame pilot GIF for the seven-agent A3 run.",
    "logistics/results/2026-12-02_pilot/README.md": "Adds the A0/A3 pilot setup and reported pilot results.",
    "logistics/results/2026-12-02_pilot/diag_rollout_output.txt": "Adds saved diagnostic-rollout console output for A0 and A3.",
    "logistics/results/2026-12-02_pilot/pilot_A0_vs_A3.png": "Adds a pilot comparison plot for A0 and A3.",
    "notebooks/colab_runner.ipynb": "Adds a Colab notebook for running the project workflow.",
    "rollout.gif": "Adds a generated rollout GIF.",
    "scripts/diag_rollout.py": "Adds a checkpoint diagnostic rollout and suffix-ablation script.",
    "scripts/inspect_policy.py": "Adds a saved-policy inspection script with suffix interventions and per-agent rollout reports.",
    "scripts/launch.py": "Adds a run-directory launcher that records run metadata and captures process logs.",
    "scripts/pilot_A0_A3.sh": "Adds a shell launcher for the A0/A3 pilot runs.",
    "scripts/plot_metrics.py": "Adds plots from one run's training metrics.",
    "scripts/plot_runs.py": "Adds discovery, grouping, and plotting for tagged Cleanup suffix runs.",
    "scripts/render_gif.py": "Adds a command-line wrapper for rendering a saved Cleanup policy as a GIF.",
    "scripts/run_overnight.sh": "Adds ordered overnight-run orchestration, run skipping, stop-file handling, and logging.",
    "scripts/setup_env.sh": "Adds a script to create a pinned Python environment for CPU or CUDA.",
    "scripts/summarize_runs.py": "Adds tabular aggregation of run metrics.",
    "scripts/train_logged.py": "Adds JSONL persistence for W&B scalar logs while dispatching to the stock training entry point.",
    "socialjax/environments/cleanup/clean_up.py": "Adds Cleanup start-pollution, inventory-observation masking, history-state, and dirt-spawn options.",
    "suffix/__init__.py": "Adds the suffix package initializer.",
    "suffix/conditions.py": "Adds suffix condition identifiers, validation, and slot masks.",
    "suffix/global_state.py": "Adds Cleanup global-state suffix construction and history/spawn-rate values.",
    "suffix/network.py": "Adds an actor-critic network that accepts image observations with suffix vectors.",
    "tests/test_suffix.py": "Adds tests for Cleanup suffix values, conditions, and the suffix network.",
}


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=REPO, text=True, encoding="utf-8"
    ).strip()


def md(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


def table(headers, rows):
    result = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        result.append("| " + " | ".join(str(item).replace("|", "\\|") for item in row) + " |")
    return "\n".join(result)


def collect_runs():
    records = []
    for root_name in RUN_ROOTS:
        root = REPO / root_name
        if not root.is_dir():
            continue
        for meta_path in sorted(root.glob("*/run_meta.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            config_path = meta_path.parent / "resolved_config.json"
            metrics_path = meta_path.parent / "metrics.jsonl"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            rows = [
                json.loads(line)
                for line in metrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if not rows:
                raise ValueError(f"No metric rows in {metrics_path}")
            missing = [
                name
                for row_index, row in enumerate(rows)
                for name in METRICS
                if name not in row or not isinstance(row[name], (int, float))
            ]
            if missing:
                raise ValueError(f"Missing/non-numeric metric values in {metrics_path}: {missing[:5]}")
            tail_count = max(1, math.ceil(len(rows) * 0.1))
            tail = rows[-tail_count:]
            tail_means = {
                name: sum(float(row[name]) for row in tail) / tail_count
                for name in METRICS
            }
            history = bool(config.get("suffix_include_history", False))
            history_means = {}
            if history:
                for name in HISTORY_METRICS:
                    if any(name not in row or not isinstance(row[name], (int, float)) for row in rows):
                        raise ValueError(f"Missing/non-numeric {name} in {metrics_path}")
                    history_means[name] = sum(float(row[name]) for row in tail) / tail_count
            env = config.get("ENV_KWARGS", {})
            record = {
                "source": root_name,
                "folder": meta_path.parent.name,
                "tag": meta.get("tag"),
                "condition": meta.get("condition"),
                "seed": meta.get("seed"),
                "meta": meta,
                "config": config,
                "env": env,
                "rows": rows,
                "tail_count": tail_count,
                "tail_means": tail_means,
                "history": history,
                "history_means": history_means,
            }
            records.append(record)
    return records


def make_report():
    records = collect_runs()
    head = git("rev-parse", "HEAD")
    stat = git("diff", UPSTREAM, "--stat")
    names = git("diff", UPSTREAM, "--name-only").splitlines()
    if len(names) != len(FILE_FACTS):
        raise ValueError(
            f"File fact list count {len(FILE_FACTS)} does not match diff file count {len(names)}"
        )
    unknown = [name for name in names if name not in FILE_FACTS]
    if unknown:
        raise ValueError(f"Missing file descriptions: {unknown}")

    lines = [
        "# Results facts",
        "",
        f"- Upstream commit: `{UPSTREAM}`",
        f"- HEAD: `{head}`",
        f"- Run metadata records: {len(records)}",
        "- Numeric summaries below are read from `metrics.jsonl`; no `summarize_runs.py` output is used.",
        "",
        "## Run configurations",
        "",
        table(
            [
                "source",
                "tag",
                "condition",
                "seed",
                "folder",
                "num_agents",
                "initial_dirt_fraction",
                "randomize_start_pollution",
                "start_pollution_max",
                "remove_apple_counter",
                "suffix_include_history",
                "history_cap",
                "dirt_spawn_scale",
                "suffix_dim",
                "TOTAL_TIMESTEPS",
                "NUM_ENVS",
                "run_meta git_commit",
            ],
            [
                [
                    record["source"],
                    md(record["tag"]),
                    md(record["condition"]),
                    md(record["seed"]),
                    record["folder"],
                    md(record["env"].get("num_agents")),
                    md(record["env"].get("initial_dirt_fraction")),
                    md(record["env"].get("randomize_start_pollution")),
                    md(record["env"].get("start_pollution_max")),
                    md(record["env"].get("remove_apple_counter")),
                    md(record["config"].get("suffix_include_history")),
                    md(record["config"].get("history_cap")),
                    md(record["env"].get("dirt_spawn_scale")),
                    md(record["config"].get("suffix_dim")),
                    md(record["config"].get("TOTAL_TIMESTEPS")),
                    md(record["config"].get("NUM_ENVS")),
                    md(record["meta"].get("git_commit")),
                ]
                for record in records
            ],
        ),
        "",
        "## Last 10% of training metrics",
        "",
        "For each run, this is the arithmetic mean of the final `ceil(0.1 × metric-row-count)` rows in its `metrics.jsonl`. The final column groups are separate by `runs` versus `runs_oldcap`, so same-named tags in the two folders are not combined.",
        "",
    ]

    metrics_headers = ["source", "tag", "seed"] + list(METRICS)
    metric_rows = []
    group_map = {}
    for record in records:
        key = (record["source"], record["tag"])
        group_map.setdefault(key, []).append(record)
        metric_rows.append(
            [
                record["source"],
                md(record["tag"]),
                md(record["seed"]),
                *[format(record["tail_means"][name], ".6f") for name in METRICS],
            ]
        )
    for (source, tag), group_records in sorted(group_map.items()):
        means = {
            name: sum(r["tail_means"][name] for r in group_records) / len(group_records)
            for name in METRICS
        }
        metric_rows.append(
            [
                source,
                md(tag),
                f"mean (n={len(group_records)})",
                *[format(means[name], ".6f") for name in METRICS],
            ]
        )
    lines.extend([table(metrics_headers, metric_rows), "", "## History-run metrics", ""])
    history_rows = []
    for record in records:
        if not record["history"]:
            continue
        history_rows.append(
            [
                record["source"],
                md(record["tag"]),
                md(record["seed"]),
                format(record["history_means"]["own_recent_unclipped_max"], ".6f"),
                format(record["history_means"]["history_fraction_at_cap"], ".6f"),
            ]
        )
    for (source, tag), group_records in sorted(group_map.items()):
        history_records = [r for r in group_records if r["history"]]
        if not history_records:
            continue
        history_rows.append(
            [
                source,
                md(tag),
                f"mean (n={len(history_records)})",
                format(
                    sum(r["history_means"]["own_recent_unclipped_max"] for r in history_records)
                    / len(history_records),
                    ".6f",
                ),
                format(
                    sum(r["history_means"]["history_fraction_at_cap"] for r in history_records)
                    / len(history_records),
                    ".6f",
                ),
            ]
        )
    lines.extend(
        [
            "These are per-run means over the same final-10% rows; group means are arithmetic means across available seeds.",
            "",
            table(
                ["source", "tag", "seed", "own_recent_unclipped_max", "history_fraction_at_cap"],
                history_rows,
            ),
            "",
            "## Commands recorded in run_meta.json",
            "",
            table(
                ["source", "tag", "seed", "folder", "command"],
                [
                    [
                        record["source"],
                        md(record["tag"]),
                        md(record["seed"]),
                        record["folder"],
                        f"`{record['meta'].get('command', '')}`",
                    ]
                    for record in records
                ],
            ),
            "",
            "## Metric definitions quoted from `algorithms/IPPO/ippo_cnn_cleanup_suffix.py`",
            "",
            "```python",
            'metric["collective_return"] = returns.sum() / episode_len',
            'metric["clean_actions_per_agent"] = metric["clean_action_info"] * episode_len',
            'metric["cleaning_rate"] = metric["clean_actions_per_agent"] / episode_len',
            "return_scale = jnp.abs(returns).mean() + 1e-8",
            "gini = jnp.abs(returns[:, None] - returns[None, :]).sum() / (",
            "    2 * n_agents * n_agents * return_scale",
            ")",
            'metric["equality"] = 1.0 - gini',
            "```",
            "",
            "## Upstream comparison",
            "",
            f"Command: `git diff {UPSTREAM} --stat`",
            "",
            "```text",
            stat,
            "```",
            "",
            "### One line per changed file",
            "",
        ]
    )
    lines.extend(f"- `{name}` — {FILE_FACTS[name]}" for name in names)
    status = git("status", "--short", "--untracked-files=all")
    lines.extend(
        [
            "",
            "## Uncommitted differences and observed file discrepancies",
            "",
            "At the start of this task, `git status --short` showed `?? requirements-cpu.txt` and no tracked-file changes.",
            "",
            "Working-tree status (`git status --short --untracked-files=all`):",
            "",
            "```text",
            status or "(empty)",
            "```",
            "",
        ]
    )
    if status:
        lines.append("At report generation, status lists `requirements-cpu.txt` plus the two files created for this report; no modified or deleted tracked paths are listed.")
    run_commits = sorted({str(r["meta"].get("git_commit")) for r in records})
    lines.append(f"Distinct `run_meta.json` git_commit values among listed runs: {', '.join(f'`{x}`' for x in run_commits)}.")
    lines.append(f"Current HEAD: `{head}`.")
    budget_pairs = {}
    for record in records:
        final_step = record["rows"][-1].get("env_step")
        key = (
            md(record["config"].get("TOTAL_TIMESTEPS")),
            md(record["config"].get("NUM_ENVS")),
            md(final_step),
        )
        budget_pairs[key] = budget_pairs.get(key, 0) + 1
    lines.append(
        "Resolved budget / environment-count / final-metric-step tuples and run counts: "
        + "; ".join(
            f"TOTAL_TIMESTEPS={budget}, NUM_ENVS={num_envs}, final_env_step={final_step}, runs={count}"
            for (budget, num_envs, final_step), count in sorted(budget_pairs.items())
        )
        + "."
    )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    output = REPO / "results_facts.md"
    output.write_text(make_report(), encoding="utf-8")
    print(f"Wrote {output}")
