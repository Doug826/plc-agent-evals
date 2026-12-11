.PHONY: install lint format typecheck test check ci eval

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
