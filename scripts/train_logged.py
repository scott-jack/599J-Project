#!/usr/bin/env python
"""Run the stock `algorithms/train.py`, and also save every `wandb.log` call to disk.

The stock SocialJax code sends its training metrics only to W&B (one `wandb.log`
per PPO update). This wrapper patches `wandb.log` so each call also appends one
JSON line to `metrics.jsonl` in the current working directory (the run dir, when
started by scripts/launch.py). W&B still works as normal if it is enabled.

Only numeric scalars are saved. Non-numeric items (GIFs, images) are skipped.
Nested values (per-agent dicts/lists) are flattened to keys like `loss/0`.

No upstream file is changed. Usage is identical to algorithms/train.py.
"""
import json
import math
import os
import runpy
import sys
import time
from pathlib import Path

import numpy as np
import wandb

METRICS_PATH = Path(os.environ.get("METRICS_PATH", "metrics.jsonl")).resolve()
_T0 = time.time()


def _flatten(prefix, value, out):
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}/{k}" if prefix else str(k), v, out)
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _flatten(f"{prefix}/{i}" if prefix else str(i), v, out)
        return
    try:
        arr = np.asarray(value)
    except Exception:
        return
    if arr.dtype.kind not in "biuf":
        return
    if arr.size == 1:
        x = float(arr.reshape(()))
        out[prefix] = x if math.isfinite(x) else None
    elif arr.ndim == 1 and arr.size <= 64:  # small per-agent vectors
        for i, x in enumerate(arr.tolist()):
            out[f"{prefix}/{i}"] = float(x) if math.isfinite(float(x)) else None


def _wrap(log_fn):
    """Return a wandb.log replacement that writes to disk, then calls log_fn."""
    if getattr(log_fn, "_writes_jsonl", False):
        return log_fn

    def _log(data=None, *args, **kwargs):
        if isinstance(data, dict):
            row = {}
            _flatten("", data, row)
            if row:
                row["wall_time_s"] = round(time.time() - _T0, 3)
                with open(METRICS_PATH, "a") as f:
                    f.write(json.dumps(row) + "\n")
        return log_fn(data, *args, **kwargs)

    _log._writes_jsonl = True
    return _log


# wandb.init() rebinds the module-level wandb.log, so wrap again after every init.
_orig_init = wandb.init


def _init(*args, **kwargs):
    run = _orig_init(*args, **kwargs)
    wandb.log = _wrap(wandb.log)
    return run


wandb.init = _init
wandb.log = _wrap(wandb.log)

if __name__ == "__main__":
    repo = Path(__file__).resolve().parent.parent
    train_py = repo / "algorithms" / "train.py"
    sys.argv = [str(train_py), *sys.argv[1:]]
    runpy.run_path(str(train_py), run_name="__main__")
