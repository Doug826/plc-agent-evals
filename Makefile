.PHONY: install lint format typecheck test check ci eval pilot pilot-dry pilot-hard pilot-hard-dry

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

ci:
	./scripts/ci.sh

eval:
	@echo "make eval is not implemented yet (it arrives with the wrapper and agent)."

# Cost/quality pilot (agent/pilot.py). Keys come from .env (git-ignored), loaded by uv.
# Extra options: make pilot PILOT_ARGS="--models anthropic:claude-haiku-5-5 --max-usd 5"
PILOT_ARGS ?=

pilot-dry:
	uv run python -m agent.pilot --dry-run $(PILOT_ARGS)

pilot:
	uv run --env-file .env python -m agent.pilot $(PILOT_ARGS)

# Hard pilot: 8 dev tasks GPT-5.5 failed, 3 models at medium effort, results/pilot-hard/.
# Its worst case is over the default $8, so a real run needs --max-worst-usd, e.g.
# make pilot-hard PILOT_ARGS="--max-worst-usd 20"; the $8 spend stop still applies.
pilot-hard-dry:
	uv run python -m agent.pilot --preset hard --dry-run $(PILOT_ARGS)

pilot-hard:
	uv run --env-file .env python -m agent.pilot --preset hard $(PILOT_ARGS)
