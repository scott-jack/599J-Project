#!/usr/bin/env python3
"""Plot the three seed-0 Cleanup suffix pilot runs from their JSONL metrics."""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUN_SPECS = (
    ("A0", "A0"),
    ("A1", "A1"),
    ("A3plus", "A3"),
)
COLORS = {
    "A0": "#1f77b4",
    "A1": "#ff7f0e",
    "A3plus": "#2ca02c",
}
SCALAR_METRICS = ("cleaning_rate", "collective_return", "equality")
BIN_METRICS = {
    "apples": tuple(f"apples_bin_{index}" for index in range(10)),
    "spawn_probability": tuple(
        f"spawn_probability_bin_{index}" for index in range(10)
    ),
}
REQUIRED_FIELDS = (
    "env_step",
    *SCALAR_METRICS,
    *BIN_METRICS["apples"],
    *BIN_METRICS["spawn_probability"],
)
MOVING_AVERAGE_WINDOW = 10


def find_run(runs_dir, tag, condition, seed=0):
    matches = []
    for metadata_path in runs_dir.glob("*/run_meta.json"):
        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if metadata.get("condition") != condition or metadata.get("seed") != seed:
            continue

        folder_name = metadata_path.parent.name
        folder_has_tag = f"_s{seed}_{tag}_" in folder_name
        metadata_has_tag = metadata.get("tag") == tag
        if folder_has_tag or metadata_has_tag:
            matches.append((metadata_path.parent, metadata))

    if len(matches) != 1:
        names = [path.name for path, _ in matches]
        raise ValueError(
            f"expected one {tag} run (condition={condition}, seed={seed}) "
            f"under {runs_dir}; found {names}"
        )

    run_dir, metadata = matches[0]
    if metadata.get("return_code") != 0:
        raise ValueError(f"{tag} run did not finish successfully: {run_dir}")
    return run_dir


def load_rows(metrics_path):
    rows = []
    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line_number, line in enumerate(metrics_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{metrics_path}:{line_number}: invalid JSON: {error}"
                ) from error
            if not isinstance(row, dict):
                raise ValueError(
                    f"{metrics_path}:{line_number}: expected a JSON object"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"no metric rows in {metrics_path}")
    return rows


def validate_fields(runs):
    missing = {}
    invalid = {}
    for tag, rows in runs.items():
        absent = sorted(
            field
            for field in REQUIRED_FIELDS
            if any(field not in row for row in rows)
        )
        nonnumeric = sorted(
            field
            for field in REQUIRED_FIELDS
            if any(
                not isinstance(row.get(field), (int, float))
                or not math.isfinite(row.get(field))
                for row in rows
                if field in row
            )
        )
        if absent:
            missing[tag] = absent
        if nonnumeric:
            invalid[tag] = nonnumeric

    if missing or invalid:
        if missing:
            print(f"missing_fields={missing}")
        if invalid:
            print(f"invalid_or_null_fields={invalid}")
        raise ValueError("required plotting fields are incomplete")
    print("missing_fields=none")


def last_ten_percent(rows):
    count = max(1, math.ceil(len(rows) * 0.1))
    return rows[-count:]


def moving_average(values):
    window = min(MOVING_AVERAGE_WINDOW, len(values))
    kernel = np.ones(window, dtype=float)
    sums = np.convolve(values, kernel, mode="same")
    counts = np.convolve(np.ones(len(values), dtype=float), kernel, mode="same")
    return sums / counts


def plot_time_series(runs, output_dir, metric, ylabel):
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for tag, rows in runs.items():
        x_values = np.asarray([row["env_step"] for row in rows], dtype=float)
        y_values = np.asarray([row[metric] for row in rows], dtype=float)
        axis.plot(
            x_values,
            y_values,
            color=COLORS[tag],
            alpha=0.2,
            linewidth=0.8,
            label=f"{tag} raw",
        )
        axis.plot(
            x_values,
            moving_average(y_values),
            color=COLORS[tag],
            linewidth=2,
            label=f"{tag} (10-update mean)",
        )

    axis.set_title(f"{ylabel} over training (1 seed per condition)")
    axis.set_xlabel("Environment steps")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output_path = output_dir / f"{metric}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_episode_bins(runs, output_dir, bin_group, ylabel, filename, title):
    bin_names = BIN_METRICS[bin_group]
    bin_positions = np.arange(10)
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for tag, rows in runs.items():
        tail = last_ten_percent(rows)
        means = [
            np.mean([row[field] for row in tail])
            for field in bin_names
        ]
        axis.plot(
            bin_positions,
            means,
            color=COLORS[tag],
            marker="o",
            linewidth=2,
            label=tag,
        )

    axis.set_title(f"{title} (last 10% of updates; 1 seed per condition)")
    axis.set_xlabel("Episode progress bin (0 = first tenth, 9 = last tenth)")
    axis.set_ylabel(ylabel)
    axis.set_xticks(bin_positions)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output_path = output_dir / filename
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_summary_bars(runs, output_dir):
    metric_labels = {
        "cleaning_rate": "Cleaning rate",
        "collective_return": "Collective return",
        "equality": "Equality",
    }
    positions = np.arange(len(SCALAR_METRICS))
    width = 0.24
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for run_index, (tag, rows) in enumerate(runs.items()):
        tail = last_ten_percent(rows)
        means = [
            np.mean([row[metric] for row in tail])
            for metric in SCALAR_METRICS
        ]
        offsets = positions + (run_index - 1) * width
        axis.bar(offsets, means, width, color=COLORS[tag], label=tag)

    axis.set_title("Last 10% of training means (1 seed per condition)")
    axis.set_xlabel("Metric")
    axis.set_ylabel("Mean value")
    axis.set_xticks(positions)
    axis.set_xticklabels([metric_labels[name] for name in SCALAR_METRICS])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output_path = output_dir / "last10pct_summary.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = repo_root / "results_local" / "runs"
    output_dir = repo_root / "results_local" / "plots"

    runs = {}
    run_paths = {}
    for tag, condition in RUN_SPECS:
        run_dir = find_run(runs_dir, tag, condition)
        rows = load_rows(run_dir / "metrics.jsonl")
        runs[tag] = rows
        run_paths[tag] = run_dir

    validate_fields(runs)
    first_row = runs["A0"][0]
    print(f"A0_first_row_fields={', '.join(sorted(first_row))}")
    print("x_axis_field=env_step")
    for tag, run_dir in run_paths.items():
        print(f"run[{tag}]={run_dir} updates={len(runs[tag])}")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_time_series(runs, output_dir, "cleaning_rate", "Cleaning rate"),
        plot_time_series(
            runs, output_dir, "collective_return", "Collective return"
        ),
        plot_time_series(runs, output_dir, "equality", "Equality"),
        plot_episode_bins(
            runs,
            output_dir,
            "apples",
            "Mean apples_bin value",
            "apples_by_episode_bin_last10pct.png",
            "Apples by episode progress bin",
        ),
        plot_episode_bins(
            runs,
            output_dir,
            "spawn_probability",
            "Mean spawn probability",
            "spawn_probability_by_episode_bin_last10pct.png",
            "Spawn probability by episode progress bin",
        ),
        plot_summary_bars(runs, output_dir),
    ]
    for output_path in outputs:
        print(f"saved={output_path}")


if __name__ == "__main__":
    main()
