#!/usr/bin/env bash
# Full CI check: lint, types, then every test against a PLCWorld clone pinned at PLCWORLD_COMMIT.
# No API keys, no spending. Network use: uv sync and git clone only.
set -euo pipefail

cd "$(dirname "$0")/.."
PIN="85e3537"
URL="https://github.com/yunji0516/plcworld"

uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pyright

if [ -z "${PLCWORLD_DIR:-}" ]; then
  PLCWORLD_DIR="$PWD/.cache/plcworld"
  if [ ! -d "$PLCWORLD_DIR/.git" ]; then
    mkdir -p "$(dirname "$PLCWORLD_DIR")"
    git clone --quiet "$URL" "$PLCWORLD_DIR"
  fi
  if ! git -C "$PLCWORLD_DIR" rev-parse -q --verify "$PIN^{commit}" >/dev/null; then
    git -C "$PLCWORLD_DIR" fetch --quiet origin
  fi
  git -C "$PLCWORLD_DIR" checkout --quiet --detach "$PIN"
fi

head="$(git -C "$PLCWORLD_DIR" rev-parse HEAD)"
case "$head" in
  "$PIN"*) ;;
  *) echo "ci: PLCWorld at $PLCWORLD_DIR is $head, expected $PIN" >&2; exit 1 ;;
esac
[ -f "$PLCWORLD_DIR/evaluator/evaluate.py" ] || { echo "ci: no evaluator in $PLCWORLD_DIR" >&2; exit 1; }
command -v node >/dev/null || { echo "ci: node is not on PATH" >&2; exit 1; }

export PLCWORLD_DIR PLC_SIM_MODE=native REQUIRE_PLCWORLD=1
uv run pytest -ra --durations=10
