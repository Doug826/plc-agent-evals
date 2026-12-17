# plc-agent-evals

I'm building an evaluation system for a small AI agent that writes PLC code in IEC 61131-3 Structured Text for simulated industrial machines. The evaluation system is the main product. It uses PLCWorld, a public closed-loop benchmark with 100 tasks, 473 test conditions and three difficulty tiers across motion control and material handling. Programs run against a simulated plant, with task success and safety violations scored separately.

Work in progress.

## Status

PLCWorld commit `85e3537` runs locally. Its smoke check, verification script and unit tests pass. Re-scoring the saved GPT-5.5 programs included with PLCWorld matched the published records on all 473 conditions.

This repo currently contains scaffolding: a Python package layout, uv lockfile, ruff, pyright, pytest, pre-commit and GitHub Actions CI. The wrapper, agent and evaluators come next.

## Approach

The planned comparison tests whether simulation feedback improves performance over compiler feedback alone, given the same number of attempts. It will also measure the extra simulation work involved.

| Variant | Setup |
| --- | --- |
| A | One attempt, no tools |
| B | Compiler feedback and repairs |
| C | B plus a simulate tool |
| D | C on a smaller open-weights model |
| E | C with a prompt revised after a failure review |

I'll use my own task-level dev/test split, not an official PLCWorld split, with repeated runs and paired task-clustered statistics. Correctness and safety will use deterministic checks. LLM judges will assess only readability and honesty, after checks against human raters. I'll also measure the CI release gate's false-alarm and detection rates.

## Repo layout

- `sim/`: wrapper around PLCWorld
- `tasks/`: splits and conditions
- `agent/`: agent, tools and prompts
- `evals/`: evaluators and judges
- `analysis/`: statistics
- `ci/`: release gate and PR report
- `results/`: evaluation outputs
- `docs/`: documentation

## Getting started

Clone PLCWorld separately next to this repo at `../PLCWorld` and run it with Docker. In this repo, run:

```sh
uv sync
make check
```

`make check` runs lint, type checks and tests. `make eval` is not implemented yet.

## Running the simulator

`sim.run(task_id, condition, program)` runs one Structured Text program against one PLCWorld condition and returns a grader-side `RunResult`. `condition` is an official condition index or a custom scenario dict in the same shape as the task's official scenarios. Custom scenarios are run by patching PLCWorld in memory in a separate process (`sim/_runner.py`); no PLCWorld files are changed.

Settings come from environment variables:

- `PLCWORLD_DIR`: the PLCWorld clone (default `../PLCWorld`)
- `PLC_SIM_MODE`: `native` (system `python3` and `node`, default) or `docker` (`docker compose run --rm evaluator` from the PLCWorld folder, with this repo's `sim/` mounted read-only)
- `PLC_SIM_TIMEOUT_S` (default 300) and `PLC_SIM_MAX_RETRIES` (default 2, transient infrastructure errors only)

Integration tests run only when `PLCWORLD_DIR` is set:

```sh
PLCWORLD_DIR=../PLCWorld uv run pytest -m integration
```

## Cost/quality pilot

`agent/pilot.py` runs variants A and B on 10 dev tasks with two cheap models at two reasoning efforts (80 runs), grades every program on all official conditions of its task, and writes `results/pilot/summary.md`: tokens, cost per run, time, success and safety per model, effort and variant, plus a projected cost for the full plan. Costs are USD list prices from `agent/config.py`; GBP figures use a fixed, approximate rate. It refuses test and quarantine tasks and stops before starting if the worst-case cost is over `--max-usd` (default 8).

To run it in WSL:

1. Put your keys in `.env` in the repo root (git-ignored; never commit or print it):

   ```sh
   OPENAI_API_KEY=...
   ANTHROPIC_API_KEY=...
   ```

2. Point at the PLCWorld clone and choose how the simulator runs:

   ```sh
   export PLCWORLD_DIR=../PLCWorld
   export PLC_SIM_MODE=native   # default: needs python3 and node on PATH in WSL
   # or: export PLC_SIM_MODE=docker   (runs PLCWorld's evaluator with docker compose; slower)
   ```

3. Install, check the plan and estimate, then run:

   ```sh
   uv sync
   make pilot-dry
   make pilot
   ```

`make pilot` loads `.env` through `uv run --env-file .env`. It is resumable: run it again after an interruption and it skips recorded runs and grades. A model error is retried once, never more. Pass other options with `PILOT_ARGS`, e.g. `make pilot PILOT_ARGS="--efforts low --max-usd 4"`; see `uv run python -m agent.pilot --help`. One run on its own: `uv run --env-file .env python -m agent.run --variant B --task MAT-E10 --model anthropic:claude-haiku-5-5 --effort low --seed 1`.

### Hard pilot

`--preset hard` runs A and B on 8 dev tasks that GPT-5.5 failed in PLCWorld's released records (MAT-H01, MAT-H07, MOT-H04, MOT-H09, MOT-H11, MOT-M04, MOT-M13, MOT-M19) with `anthropic:claude-haiku-5-5`, `openai:gpt-6.1-terra` and `anthropic:claude-sonnet-5-5` at medium effort, seed 1: 48 runs, written to `results/pilot-hard/` (pilot 1 stays in `results/pilot/`). It allows 32768 output tokens per request, 4 requests, 2 repairs and 120,000 tokens per run. In B, every final answer also goes through the check; a failing one is sent back for a repair while the caps allow, and the summary has a final-check table per model.

```sh
make pilot-hard-dry                                   # plan, cost estimate, expected grading time
make pilot-hard PILOT_ARGS="--max-worst-usd 20"       # run, grade, summarise
```

The worst case (every request at the full output cap) is over the default `--max-usd` of 8 USD, so a real run refuses to start unless you accept it with `--max-worst-usd`. Spending still stops once recorded spend reaches `--max-usd`; the dry run prints the most it can then spend (`--max-usd` plus one run). Grading the hard tasks is slow (each Hard condition takes about 1 to 1.5 minutes), so programs are graded two at a time by default (`--grade-jobs`); the dry run prints the expected grading time. Grading is resumable: run the same command again after an interruption.

## Credits

Built on [PLCWorld](https://github.com/yunji0516/PLCWorld), described in the [PLCWorld paper, arXiv:2610.02982](https://arxiv.org/abs/2610.02982). This project uses PLCWorld commit `85e3537` and is not an official PLCWorld project.

## Licence

To be added
