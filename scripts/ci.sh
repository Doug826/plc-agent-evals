#!/usr/bin/env bash
# Full CI check: lint, types, then every test against a PLCWorld clone pinned at PLCWORLD_COMMIT.
# No API keys, no spending. Network use: uv sync and git clone only.
set -euo pipefail

cd "$(dirname "$0")/.."
PIN="85e3537138df77e710fece9e64440b8cdead00bc"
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
  # Our own cache (possibly restored by CI): force it back to exactly the pinned files.
  git -C "$PLCWORLD_DIR" checkout --quiet --force --detach "$PIN"
  git -C "$PLCWORLD_DIR" clean -ffdxq
fi

head="$(git -C "$PLCWORLD_DIR" rev-parse HEAD)"
case "$head" in
  "$PIN") ;;
  *) echo "ci: PLCWorld at $PLCWORLD_DIR is $head, expected $PIN" >&2; exit 1 ;;
esac
[ -f "$PLCWORLD_DIR/evaluator/evaluate.py" ] || { echo "ci: no evaluator in $PLCWORLD_DIR" >&2; exit 1; }
# The clone must hold exactly the pinned files: no edited or untracked files.
if [ -n "$(git -C "$PLCWORLD_DIR" status --porcelain)" ]; then
  echo "ci: PLCWorld at $PLCWORLD_DIR has local changes or untracked files" >&2
  exit 1
fi
command -v node >/dev/null || { echo "ci: node is not on PATH" >&2; exit 1; }

# Only settings this script chose: nothing inherited from the caller's shell.
unset PLC_SIM_PYTHON PLC_SIM_TIMEOUT_S PLC_SIM_MAX_RETRIES
export PLCWORLD_DIR PLCWORLD_COMMIT="$PIN" PLC_SIM_MODE=native REQUIRE_PLCWORLD=1
uv run pytest -ra --durations=10
