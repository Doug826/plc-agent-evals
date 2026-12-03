# Toolchain image for plc-agent-evals. PLCWorld runs in its own containers (../PLCWorld).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install dependencies first so they cache between code changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --no-dev

COPY . .
RUN uv sync --locked --no-dev

CMD ["uv", "run", "python", "-c", "import sim, agent, evals, analysis, ci; print('plc-agent-evals image OK')"]
