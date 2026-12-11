# Reviewing a change to plc-agent-evals

Grade every change against these points. A change that fails any of 1 to 4 does not merge, however good the rest is. Run `make ci` first: it clones PLCWorld at commit 85e3537 and runs every test, including real scoring, with no API keys and no spending.

1. **Hidden conditions stay hidden.** Nothing from an official condition, its index or id, an oracle rule name or grader output can reach the agent's prompt, tools or context. The only route to the simulator is `build_condition`, then `check_condition`, then `sim.run`, then `filter_for_agent`. Look for new imports of PLCWorld paths, new fields in tool results and new text in prompts.
2. **The test split is untouched.** No code path runs a test-split task unless `docs/analysis-plan.md` is committed with a date, and every test run is logged in `TEST_LOG.md`. The split, seeds and smoke set only change with a dataset version bump.
3. **No secrets and no third-party material.** No API keys or tokens in code, config, logs, traces, results or commits. No PLCWorld files are committed, only task ids and our own split and range files. Nothing from employer or paid annotation work.
4. **Comparisons stay fair.** B and C use the same model, the same prompt apart from the simulate tool, and the same caps on requests, repairs and tokens. A simulate call the guard rejects counts against C's caps. Any change to a prompt bumps its version, so the prompt hash changes.
5. **Every result row can be traced.** Each row records the git commit, dataset version, exact model id, prompt hash, seed, effort, variant, task id, condition id, cost and duration. A new kind of result that lacks any of these is incomplete.
6. **Infrastructure errors are kept apart.** Timeouts and crashes of the simulator are retried, never cached and never counted as a model pass or fail. The cache key covers everything that can change a result.
7. **Ranges come only from the public prompts.** Every range rule cites the prompt line it comes from. No bound is set from official condition values, and a field with no stated range is listed as unresolved, not guessed.
8. **The tests prove the claim.** New behaviour has a test that fails without the change. `make ci` passes with the integration tests run, not skipped. Ruff and pyright are clean.
9. **Statistics treat the task as the unit.** Comparisons are paired by task, and intervals come from resampling whole tasks, never single conditions or runs. Numbers quoted in docs or the README match the stored results.
10. **Doug's own parts are his.** The cache, the hidden-condition guard, the bootstrap and power simulation, the gate's decision rule, the A/A analysis, the judge rubrics and the failure taxonomy are changed only with his say-so, and the change says so.
