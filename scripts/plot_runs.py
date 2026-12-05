#!/usr/bin/env python3
"""Plot completed Cleanup suffix runs grouped by their full run tag."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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


def run_tag(metadata, run_dir):
    tag = metadata.get("tag")
    if isinstance(tag, str) and tag:
        return tag

    name = run_dir.name
    host = str(metadata.get("host", "")).split(".")[0][:12]
    if host and name.endswith(f"_{host}"):
        name = name[: -(len(host) + 1)]
    seed = metadata.get("seed", "")
    prefix = f"_{metadata.get('env', '')}_{metadata.get('condition', '')}_s{seed}"
    index = name.rfind(prefix)
    return name[index + len(prefix) :].lstrip("_") if index >= 0 else ""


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


def discover_runs(runs_dir, tag_prefix):
    grouped = {}
    seen = set()
    for metadata_path in sorted(runs_dir.glob("*/run_meta.json")):
        with metadata_path.open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if not isinstance(metadata, dict):
            raise ValueError(f"{metadata_path}: expected a JSON object")
        if metadata.get("env") != "cleanup_suffix":
            continue
        if metadata.get("return_code") != 0:
            continue
        tag = run_tag(metadata, metadata_path.parent)
        if not tag or not tag.startswith(tag_prefix):
            continue
        seed = metadata.get("seed")
        if not isinstance(seed, int):
            raise ValueError(f"{metadata_path}: missing integer seed")
        key = (tag, seed)
        if key in seen:
            raise ValueError(f"duplicate completed run for tag={tag!r}, seed={seed}")
        seen.add(key)
        metrics_path = metadata_path.parent / "metrics.jsonl"
        if not metrics_path.is_file():
            raise ValueError(f"missing metrics file: {metrics_path}")
        grouped.setdefault(tag, []).append(
            (seed, metadata_path.parent, load_rows(metrics_path))
        )

    for entries in grouped.values():
        entries.sort(key=lambda entry: entry[0])
    return grouped


def validate_fields(runs):
    missing = {}
    invalid = {}
    for tag, entries in runs.items():
        for seed, run_dir, rows in entries:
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
                missing[f"{tag}/seed-{seed}"] = absent
            if nonnumeric:
                invalid[f"{tag}/seed-{seed}"] = nonnumeric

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


def tag_colors(tags):
    palette = plt.get_cmap("tab10")
    return {tag: palette(index % 10) for index, tag in enumerate(sorted(tags))}


def aligned_means(entries, metric):
    maps = [
        {
            row["env_step"]: row[metric]
            for row in rows
        }
        for _, _, rows in entries
    ]
    steps = sorted(set.intersection(*(set(values) for values in maps)))
    if not steps:
        raise ValueError("runs for a tag have no common env_step values")
    values = np.asarray(
        [[mapping[step] for step in steps] for mapping in maps],
        dtype=float,
    )
    return np.asarray(steps, dtype=float), values


def plot_time_series(runs, output_dir, metric, ylabel, colors):
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for tag, entries in runs.items():
        for seed, _, rows in entries:
            axis.plot(
                [row["env_step"] for row in rows],
                [row[metric] for row in rows],
                color=colors[tag],
                alpha=0.15,
                linewidth=0.8,
            )
        x_values, seed_values = aligned_means(entries, metric)
        mean_values = seed_values.mean(axis=0)
        axis.plot(
            x_values,
            moving_average(mean_values),
            color=colors[tag],
            linewidth=2,
            label=tag,
        )

    axis.set_title(f"{ylabel} over training (mean by tag)")
    axis.set_xlabel("Environment steps")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    output_path = output_dir / f"{metric}.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_episode_bins(runs, output_dir, bin_group, ylabel, filename, title, colors):
    bin_names = BIN_METRICS[bin_group]
    bin_positions = np.arange(10)
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for tag, entries in runs.items():
        seed_means = []
        for _, _, rows in entries:
            tail = last_ten_percent(rows)
            means = np.asarray(
                [np.mean([row[field] for row in tail]) for field in bin_names]
            )
            seed_means.append(means)
            axis.plot(
                bin_positions,
                means,
                color=colors[tag],
                alpha=0.18,
                linewidth=1,
            )
        axis.plot(
            bin_positions,
            np.mean(seed_means, axis=0),
            color=colors[tag],
            marker="o",
            linewidth=2,
            label=tag,
        )

    axis.set_title(f"{title} (last 10% of updates; mean by tag)")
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


def plot_summary_bars(runs, output_dir, colors):
    metric_labels = {
        "cleaning_rate": "Cleaning rate",
        "collective_return": "Collective return",
        "equality": "Equality",
    }
    positions = np.arange(len(SCALAR_METRICS))
    width = 0.8 / max(1, len(runs))
    fig, axis = plt.subplots(figsize=(9, 5.5))
    for tag_index, (tag, entries) in enumerate(runs.items()):
        offsets = positions + (tag_index - (len(runs) - 1) / 2) * width
        per_seed = np.asarray(
            [
                [
                    np.mean([row[metric] for row in last_ten_percent(rows)])
                    for metric in SCALAR_METRICS
                ]
                for _, _, rows in entries
            ],
            dtype=float,
        )
        axis.bar(
            offsets,
            per_seed.mean(axis=0),
            width,
            color=colors[tag],
            label=tag,
        )
        jitter = np.linspace(-width * 0.3, width * 0.3, len(entries))
        for metric_index in range(len(SCALAR_METRICS)):
            axis.scatter(
                np.full(len(entries), offsets[metric_index]) + jitter,
                per_seed[:, metric_index],
                color=colors[tag],
                alpha=0.35,
                s=18,
                zorder=3,
            )

    axis.set_title("Last 10% of training means by tag")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag-prefix", default="", help="only plot tags beginning with this prefix")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    runs_dir = repo_root / "results_local" / "runs"
    output_dir = repo_root / "results_local" / "plots"
    runs = discover_runs(runs_dir, args.tag_prefix)
    if not runs:
        raise SystemExit(
            f"no completed tagged Cleanup suffix runs found under {runs_dir}"
            + (f" for tag prefix {args.tag_prefix!r}" if args.tag_prefix else "")
        )

    validate_fields(runs)
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = tag_colors(runs)
    print(f"x_axis_field=env_step")
    for tag, entries in runs.items():
        print(
            f"run[{tag}] seeds={[seed for seed, _, _ in entries]} "
            f"updates={[len(rows) for _, _, rows in entries]}"
        )

    outputs = [
        plot_time_series(runs, output_dir, "cleaning_rate", "Cleaning rate", colors),
        plot_time_series(runs, output_dir, "collective_return", "Collective return", colors),
        plot_time_series(runs, output_dir, "equality", "Equality", colors),
        plot_episode_bins(
            runs,
            output_dir,
            "apples",
            "Mean apples_bin value",
            "apples_by_episode_bin_last10pct.png",
            "Apples by episode progress bin",
            colors,
        ),
        plot_episode_bins(
            runs,
            output_dir,
            "spawn_probability",
            "Mean spawn probability",
            "spawn_probability_by_episode_bin_last10pct.png",
            "Spawn probability by episode progress bin",
            colors,
        ),
        plot_summary_bars(runs, output_dir, colors),
    ]
    for output_path in outputs:
        print(f"saved={output_path}")


if __name__ == "__main__":
    main()
