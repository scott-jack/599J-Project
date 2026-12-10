#!/usr/bin/env bash
# Create a Python 3.10 virtualenv with the pinned SocialJax dependencies.
#
# Usage:
#   bash scripts/setup_env.sh [VENV_DIR] [cuda|cpu]
#
# Defaults: VENV_DIR=.venv, backend=cuda.
# On Colab:  bash scripts/setup_env.sh /content/venv cuda
# On a Mac:  bash scripts/setup_env.sh .venv cpu
#
# Uses uv (https://docs.astral.sh/uv/). uv downloads Python 3.10 itself, so the
# system Python version (Colab's may be 3.11/3.12) does not matter.
set -euo pipefail

VENV_DIR="${1:-.venv}"
BACKEND="${2:-cuda}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install -q uv
fi

uv venv --python 3.10 "$VENV_DIR"

REQ="$REPO/requirements.txt"
if [ "$BACKEND" = "cpu" ]; then
  # jax[cuda12] has no macOS wheels. Use plain jax for local CPU smoke tests.
  REQ="$(mktemp)"
  sed -e 's/^jax\[cuda12\]==/jax==/' "$REPO/requirements.txt" > "$REQ"
fi

VIRTUAL_ENV="$VENV_DIR" uv pip install --python "$VENV_DIR/bin/python" -r "$REQ"

"$VENV_DIR/bin/python" - <<'EOF'
import jax
print("jax", jax.__version__, "backend:", jax.default_backend(), "devices:", jax.devices())
EOF
