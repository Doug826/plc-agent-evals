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

## Credits

Built on [PLCWorld](https://github.com/yunji0516/PLCWorld), described in the [PLCWorld paper, arXiv:2610.02982](https://arxiv.org/abs/2610.02982). This project uses PLCWorld commit `85e3537` and is not an official PLCWorld project.

## Licence

To be added
