.PHONY: install lint format typecheck test check eval pilot pilot-dry

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run pyright

test:
	uv run pytest

check: lint typecheck test

eval:
	@echo "make eval is not implemented yet (it arrives with the wrapper and agent)."

# Cost/quality pilot (agent/pilot.py). Keys come from .env (git-ignored), loaded by uv.
# Extra options: make pilot PILOT_ARGS="--models anthropic:claude-haiku-5-5 --max-usd 5"
PILOT_ARGS ?=

pilot-dry:
	uv run python -m agent.pilot --dry-run $(PILOT_ARGS)

pilot:
	uv run --env-file .env python -m agent.pilot $(PILOT_ARGS)
