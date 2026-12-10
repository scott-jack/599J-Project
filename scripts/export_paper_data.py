"""Copy the small files the paper's figures and tables are built from into the repo (no checkpoints).

  python scripts/export_paper_data.py [--root results_local/validation_2026-12-07] [--out paper/data]
         [--transfer results_local/transfer/transfer.json] [--dry-run]

Keeps the <root>/lane*/... layout, so afterwards (numpy + matplotlib only, no JAX, no GPU):
  python scripts/paper_figures.py --root paper/data
  python scripts/paper_tables.py  --root paper/data
Copied per run dir (lane*/runs/*): metrics.jsonl, run_meta.json, hydra/.hydra/{config,overrides}.yaml.
Copied per lane (lane*/eval/**): *.json, *.txt, *.npz, frames/*.png. The transfer file, if given, goes to
<out>/lane0/eval/transfer_merged_lane0.json (paper_tables.py reads lane*/eval/transfer*_lane?.json).
"""
import argparse
import glob
import os
import shutil

RUN_FILES = ["metrics.jsonl", "run_meta.json", "hydra/.hydra/config.yaml", "hydra/.hydra/overrides.yaml"]
EVAL_PATTERNS = ["**/*.json", "**/*.txt", "**/*.npz", "frames/*.png"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results_local/validation_2026-12-07")
    ap.add_argument("--out", default="paper/data")
    ap.add_argument("--transfer", default="results_local/transfer/transfer.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pairs = []
    for run in sorted(glob.glob(os.path.join(args.root, "lane*", "runs", "*"))):
        if "smoke" in os.path.basename(run):
            continue
        for f in RUN_FILES:
            src = os.path.join(run, f)
            if os.path.exists(src):
                pairs.append((src, os.path.join(args.out, os.path.relpath(src, args.root))))
    for ev in sorted(glob.glob(os.path.join(args.root, "lane*", "eval"))):
        for pat in EVAL_PATTERNS:
            for src in sorted(glob.glob(os.path.join(ev, pat), recursive=True)):
                pairs.append((src, os.path.join(args.out, os.path.relpath(src, args.root))))
    if args.transfer and os.path.exists(args.transfer):
        pairs.append((args.transfer, os.path.join(args.out, "lane0", "eval", "transfer_merged_lane0.json")))

    pairs = list(dict.fromkeys(pairs))
    total = sum(os.path.getsize(s) for s, _ in pairs)
    print(f"{len(pairs)} files, {total / 1e6:.1f} MB -> {args.out}")
    for src, dst in pairs:
        if args.dry_run:
            print(" ", os.path.relpath(dst, args.out), f"{os.path.getsize(src) / 1e3:.0f} kB")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
