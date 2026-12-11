# CLAUDE.md

Notes for Claude Code in this repo. Keep it short and up to date.

## What this repo is

plc-agent-evals: an evaluation system for a small AI agent that writes IEC 61131-3 Structured Text, scored on the PLCWorld closed-loop benchmark (arXiv 2610.02982). The evaluation system is the product, so keep the agent simple.

At the start of each session, read the two files in notes/ (git-ignored):

- notes/project1-plan.md: the full plan and scope
- notes/PROGRESS.md: status, decisions, measurements and open questions

The decisions dated 25 Nov 2026 and later in notes/PROGRESS.md change the plan. Where they differ from notes/project1-plan.md, the newest decision wins.

## Layout

```text
sim/        wrapper around PLCWorld (or the fallback MATIEC harness)
tasks/      splits, visible/hidden conditions, any added tasks
agent/      the agent, its tools and versioned prompts
evals/      evaluators, judges and datasets
analysis/   bootstrap, power and A/A analysis
ci/         gate script and pull-request report
results/    baselines and run records
docs/       public docs, including the dated analysis plan
notes/      private plan and progress log (git-ignored)
```

PLCWorld is a separate clone next to this repo (../PLCWorld). Call it; don't copy its files in.

## Commands

```bash
uv sync                              # install
uv run pytest                        # tests (PLCWorld tests skip; make ci is the check that counts)
uv run ruff check . && uv run ruff format .
uv run pyright                       # type checks
uv run pre-commit run --all-files
make ci                              # full check: clones PLCWorld at 85e3537, runs every test incl. real scoring; no API keys, no spend
make eval                            # full local eval, once it exists
```

From ../PLCWorld (check its README if these stop working):

```bash
docker compose run --rm evaluator    # smoke check
docker compose run --rm evaluator python3 evaluator/evaluate.py <TASK> <program.st> --output <new-dir> --keep-traces
```

## Reviewing changes

Grade every change against REVIEW.md, after `make ci` passes.

## Conventions

- Python 3.11+, type hints everywhere, pyright clean, formatted with ruff.
- uv with a committed lockfile. Pin the Docker image and the dataset version.
- Every result row records the git commit, dataset version, exact model ID, prompt hash, seed, reasoning effort, variant, task ID, condition ID, cost and duration.
- Cache simulator results by a hash of program, task and condition.
- Small commits. Run the tests, ruff and pyright before committing.

## Rules

1. The agent never sees hidden conditions, expected outcomes or evaluator code. `simulate` rejects any condition that isn't visible. Never add a path that leaks hidden IDs or grader output into the agent's prompts, tools or context.
2. The test split is locked until docs/analysis-plan.md is committed with a date. Don't run anything on test before then. After that, append every test run to TEST_LOG.md: date, commit, variants, runs per task, reason and spend.
3. Don't change the dev/test split, the visible/hidden seed or the smoke set without bumping the dataset version and noting it in notes/PROGRESS.md.
4. No API keys in code, config, logs, traces or commits. Read them from environment variables: a git-ignored .env locally, GitHub secrets in CI.
5. Estimate the cost before any sweep, and ask before anything over £10 in one go. CI smoke runs are capped at £5.
6. Nothing from Doug's employer (client code or project files) or from paid data-annotation work goes into this repo, its dataset or any prompt.
7. Don't commit PLCWorld's task files or publish a fork until it has a licence. Task IDs and our own split files are fine.
8. Generated PLC code is never deployed to real equipment.

## Parts Doug writes himself

Don't write these. Explain, review, point out bugs and suggest tests, but leave the code to Doug unless he asks for a reference version:

- sim/: the result cache and the hidden-condition guard
- analysis/: the paired, task-clustered bootstrap and the power simulation
- ci/: the gate's decision rule and the A/A analysis
- evals/: both judge rubrics and the calibration analysis
- the failure taxonomy

Fine to write: CI workflows, the Dockerfile, the Makefile, report formatting, plots, routine evaluators, test scaffolding and README drafts.

## End of a session

Update notes/PROGRESS.md with what changed, any measurements, decisions (with dates), open questions and the next action.
