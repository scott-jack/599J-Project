#!/usr/bin/env python3
"""Summarize logged cleanup-suffix metrics without modifying run files."""

import argparse
import json
import math
from pathlib import Path


METRICS = ("cleaning_rate", "collective_return", "equality")


def run_tag(metadata, run_dir):
    metadata_tag = metadata.get("tag")
    if isinstance(metadata_tag, str) and metadata_tag:
        return metadata_tag

    name = run_dir.name
    host = str(metadata.get("host", "")).split(".")[0][:12]
    if host and name.endswith(f"_{host}"):
        name = name[: -(len(host) + 1)]

    prefix = f"_{metadata.get('env', '')}_{metadata.get('condition', '')}_s{metadata.get('seed', '')}"
    prefix_index = name.rfind(prefix)
    if prefix_index < 0:
        return "-"
    suffix = name[prefix_index + len(prefix) :].lstrip("_")
    if metadata.get("smoke") and suffix == "smoke":
        return "-"
    if metadata.get("smoke") and suffix.startswith("smoke_"):
        suffix = suffix[len("smoke_") :]
    return suffix or "-"


def load_rows(metrics_path):
    rows = []
    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line_number, line in enumerate(metrics_file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"{metrics_path}:{line_number}: invalid JSON: {error}")
            if not isinstance(row, dict):
                raise SystemExit(f"{metrics_path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_dir", type=Path, help="directory containing run folders")
    parser.add_argument("--tag-prefix", default="", help="only summarize tags beginning with this prefix")
    args = parser.parse_args()
    runs_dir = args.runs_dir
    if not runs_dir.is_dir():
        parser.error(f"not a directory: {runs_dir}")

    run_dirs = sorted(path.parent for path in runs_dir.glob("*/run_meta.json"))
    if args.tag_prefix:
        run_dirs = [
            run_dir
            for run_dir in run_dirs
            if run_tag(
                json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8")),
                run_dir,
            ).startswith(args.tag_prefix)
        ]
    if not run_dirs:
        raise SystemExit(
            f"no matching run_meta.json files found under {runs_dir}"
            + (f" for tag prefix {args.tag_prefix!r}" if args.tag_prefix else "")
        )

    for run_dir in run_dirs:
        with (run_dir / "run_meta.json").open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        if not isinstance(metadata, dict):
            raise SystemExit(f"{run_dir / 'run_meta.json'}: expected a JSON object")

        rows = load_rows(run_dir / "metrics.jsonl") if (run_dir / "metrics.jsonl").exists() else []
        print(f"{run_dir.name}")
        print(
            f"  condition={metadata.get('condition', '-')} "
            f"tag={run_tag(metadata, run_dir)} seed={metadata.get('seed', '-')} "
            f"updates={len(rows)}"
        )
        if not rows:
            print("  no logged updates")
            continue

        window_size = max(1, math.ceil(len(rows) * 0.1))
        window = rows[-window_size:]
        print(f"  last_10_percent_updates={window_size}")
        for metric in METRICS:
            values = [row.get(metric) for row in window]
            if any(
                not isinstance(value, (int, float)) or not math.isfinite(value)
                for value in values
            ):
                raise SystemExit(f"{run_dir / 'metrics.jsonl'}: invalid or missing {metric}")
            final = rows[-1].get(metric)
            if not isinstance(final, (int, float)) or not math.isfinite(final):
                raise SystemExit(f"{run_dir / 'metrics.jsonl'}: invalid or missing final {metric}")
            mean = sum(values) / len(values)
            print(f"  {metric}: mean={mean:.6g} final={final:.6g}")


if __name__ == "__main__":
    main()
