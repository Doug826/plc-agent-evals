"""Format paired B-vs-C (or any two variants) results from pilot out-dirs as markdown.

    uv run python -m evals.paired_table cvb-20/seed-1 cvb-20/seed-2 cvb-20/seed-3 \
        --a B --b C --out cvb-20/paired.md

Formatting and counting only: no statistics, no intervals, no p-values. Reads
runs.jsonl and grades.jsonl from each out-dir and pairs runs by model, effort,
dataset version, task and seed.

How runs are treated:
- Records are chosen as agent.pilot does: the last record per model, effort, variant, task
  and seed that is not a model_error (else the last). Retries never add to any count.
- A chosen record that is still model_error or check_unavailable is an infrastructure
  failure: listed separately, left out of every score and of its pair.
- A run with no final program fails every condition (shown as "no program").
- A run with a program but no graded conditions is listed as not graded and left out.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from agent.models import GradeRecord, RunRecord
from agent.pilot import read_grades, read_runs, record_key

FOOTER = "Raw counts on dev tasks only; repeats are not independent of task; no interval is given."
INFRA_STATUSES = ("model_error", "check_unavailable")


class MixedRuns(ValueError):
    """The compared runs mix models, efforts or dataset versions."""


@dataclass
class Loaded:
    runs: list[RunRecord] = field(default_factory=list)
    grades: dict[str, GradeRecord] = field(default_factory=dict)  # by run_id


def load(out_dirs: Sequence[Path]) -> Loaded:
    loaded = Loaded()
    for d in out_dirs:
        loaded.runs.extend(read_runs(d / "runs.jsonl"))
        for g in read_grades(d / "grades.jsonl"):
            loaded.grades[g.run_id] = g
    return loaded


def select_records(runs: Sequence[RunRecord]) -> list[RunRecord]:
    """One record per model, effort, variant, task and seed: the last that is not a
    model_error, else the last (agent.pilot.chosen_records also leaves out a run with
    only quota errors; here such a run is a model_error and counted as infrastructure).
    Order follows first appearance."""
    groups: dict[tuple[object, ...], list[RunRecord]] = {}
    for r in runs:
        groups.setdefault((*record_key(r), r.dataset_version), []).append(r)
    out: list[RunRecord] = []
    for mine in groups.values():
        good = [r for r in mine if r.status != "model_error"]
        out.append((good or mine)[-1])
    return out


def is_infra(record: RunRecord) -> bool:
    return record.status in INFRA_STATUSES


def check_not_mixed(runs: Sequence[RunRecord]) -> None:
    for name, values in (
        ("models", {r.model for r in runs}),
        ("efforts", {str(r.effort) for r in runs}),
        ("dataset versions", {r.dataset_version for r in runs}),
    ):
        if len(values) > 1:
            raise MixedRuns(
                f"The compared runs mix {name}: {', '.join(sorted(values))}. "
                "Give separate out-dirs (or --model to pick one model)."
            )


# --- per-run state -----------------------------------------------------------

# kinds: "infra" (excluded), "ungraded" (no grade or no conditions graded, excluded),
# "no_program" (fails every condition), "scored".


@dataclass
class RunView:
    record: RunRecord
    kind: str
    conditions: int | None = None  # no_program: the task's condition count, None if unknown
    passed: int = 0
    scored: int = 0
    total: int = 0
    indices: frozenset[int] = frozenset()  # official indices scored
    safety_violations: int = 0
    safety_scored: int = 0
    infra: int = 0  # conditions with infrastructure errors
    failed_officially: bool = False  # a scored condition with U false or V true


def conditions_per_task(
    runs: Sequence[RunRecord], grades: dict[str, GradeRecord]
) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in runs:
        g = grades.get(r.run_id)
        if g is not None and r.final is not None and g.conditions:
            out[r.task_id] = max(out.get(r.task_id, 0), len(g.conditions))
    return out


def view(record: RunRecord, grades: dict[str, GradeRecord], n_task: dict[str, int]) -> RunView:
    if is_infra(record):
        return RunView(record, "infra")
    grade = grades.get(record.run_id)
    if grade is None:
        return RunView(record, "ungraded")
    if record.final is None:
        return RunView(record, "no_program", conditions=n_task.get(record.task_id))
    if not grade.conditions:
        return RunView(record, "ungraded")
    scored = [c for c in grade.conditions if c.status == "ok" and c.U is not None]
    return RunView(
        record,
        "scored",
        passed=sum(1 for c in scored if c.U),
        scored=len(scored),
        total=len(grade.conditions),
        indices=frozenset(c.official_index for c in scored),
        safety_violations=sum(1 for c in grade.conditions if c.V),
        safety_scored=sum(1 for c in grade.conditions if c.V is not None),
        infra=len(grade.conditions) - len(scored),
        failed_officially=any(c.status == "ok" and (c.U is False or c.V is True) for c in scored),
    )


def all_passed(v: RunView) -> bool:
    return v.kind == "scored" and v.infra == 0 and v.passed == v.total


def cell(v: RunView) -> str:
    if v.kind == "infra":
        return f"infra ({v.record.status})"
    if v.kind == "ungraded":
        return "not graded"
    if v.kind == "no_program":
        return "no program"
    extra = f" (+{v.infra} infra)" if v.infra else ""
    return f"{v.passed}/{v.scored}{extra}"


def _pct(num: int, den: int) -> str:
    return "-" if den == 0 else f"{100 * num / den:.1f}%"


def _mean(values: Sequence[float]) -> str:
    return "-" if not values else f"{sum(values) / len(values):.2f}"


def variant_table(variants: Sequence[str], views: Sequence[RunView]) -> list[str]:
    lines = [
        "| variant | runs counted | conditions passed / scored "
        "| runs passing every condition | safety violation rate | condition infra errors "
        "| cap hits | mean cost USD | mean seconds | no program | not graded "
        "| infra-failed runs (left out) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for var in variants:
        mine = [v for v in views if v.record.variant == var]
        counted = [v for v in mine if v.kind in ("scored", "no_program")]
        scored = [v for v in counted if v.kind == "scored"]
        # Conditions of a no-program run count as scored and failed when the count is known.
        p = sum(v.passed for v in scored)
        s = sum(v.scored for v in scored) + sum(
            v.conditions or 0 for v in counted if v.kind == "no_program"
        )
        sv, ss = sum(v.safety_violations for v in scored), sum(v.safety_scored for v in scored)
        full = [v for v in counted if v.kind == "no_program" or v.infra == 0]
        passing = sum(all_passed(v) for v in full)
        costs = [float(v.record.cost_usd) for v in counted if v.record.cost_usd is not None]
        cost = _mean(costs) if len(costs) == len(counted) else "-"
        lines.append(
            f"| {var} | {len(counted)} | {p}/{s} ({_pct(p, s)}) | {passing}/{len(full)} "
            f"| {sv}/{ss} ({_pct(sv, ss)}) | {sum(v.infra for v in scored)} "
            f"| {sum(v.record.status == 'cap_exceeded' for v in counted)} | {cost} "
            f"| {_mean([v.record.duration_s for v in counted])} "
            f"| {sum(v.kind == 'no_program' for v in mine)} "
            f"| {sum(v.kind == 'ungraded' for v in mine)} "
            f"| {sum(v.kind == 'infra' for v in mine)} |"
        )
    lines += [
        "",
        "Coverage: runs counted = chosen runs that are not infrastructure failures or ungraded "
        "(retries are superseded by the chosen record). Conditions passed / scored: scored "
        "conditions of runs with a program, plus every condition of a no-program run when the "
        "task's condition count is known, as failed. Runs passing every condition: counted runs "
        "without a condition infra error; a no-program run counts as not passing. Safety rate: "
        "conditions with a safety result, runs with a program. Cost and seconds: counted runs.",
    ]
    return lines


Key = tuple[str, str | None, str, str, str]  # model, effort, dataset, task, seed


def pair_key(r: RunRecord) -> Key:
    return (
        r.model,
        r.effort,
        r.dataset_version,
        r.task_id,
        "none" if r.seed is None else str(r.seed),
    )


def paired_section(a: str, b: str, views: Sequence[RunView]) -> list[str]:
    va = {pair_key(v.record): v for v in views if v.record.variant == a}
    vb = {pair_key(v.record): v for v in views if v.record.variant == b}
    both = sorted(set(va) & set(vb), key=lambda k: (k[3], k[4]))
    infra_pairs = [k for k in both if "infra" in (va[k].kind, vb[k].kind)]
    ungraded_pairs = [
        k for k in both if k not in infra_pairs and "ungraded" in (va[k].kind, vb[k].kind)
    ]
    paired = [k for k in both if k not in infra_pairs and k not in ungraded_pairs]
    tasks = sorted({k[3] for k in paired})
    lines = [f"## Per task and seed (conditions passed / scored; {a} vs {b})", ""]
    lines += [f"| task | seed | {a} | {b} | note |", "|---|---|---|---|---|"]
    diff_sets: set[str] = set()
    for k in paired:
        x, y = va[k], vb[k]
        note = ""
        if x.kind == "scored" and y.kind == "scored" and x.indices != y.indices:
            note = "different condition sets"
            diff_sets.add(k[3])
        lines.append(f"| {k[3]} | {k[4]} | {cell(x)} | {cell(y)} | {note} |")
    lines.append("")

    higher = equal = lower = ceiling = 0
    left_out: list[str] = []
    for t in tasks:
        pa = [va[k] for k in paired if k[3] == t]
        pb = [vb[k] for k in paired if k[3] == t]
        unknown = [v for v in pa + pb if v.kind == "no_program" and v.conditions is None]
        sa = sum(v.scored if v.kind == "scored" else (v.conditions or 0) for v in pa)
        sb = sum(v.scored if v.kind == "scored" else (v.conditions or 0) for v in pb)
        if unknown or sa == 0 or sb == 0:
            left_out.append(t)
            continue
        ra, rb = Fraction(sum(v.passed for v in pa), sa), Fraction(sum(v.passed for v in pb), sb)
        higher += rb > ra
        equal += rb == ra
        lower += rb < ra
        ceiling += all(all_passed(v) for v in pa + pb)
    lines += [
        f"## Tasks, {b} against {a} (mean condition success over each task's paired runs)",
        "",
        f"- paired runs: {len(paired)} over {len(tasks)} tasks",
        f"- {b} higher: {higher}; equal: {equal}; lower: {lower}",
        f"- at ceiling (every condition passed in every paired run, both variants): {ceiling}",
    ]
    if left_out:
        lines.append(
            "- left out of those counts (no scored conditions, or a no-program run on a task "
            f"whose condition count is unknown): {', '.join(left_out)}"
        )
    if diff_sets:
        lines.append(
            f"- scored over different condition sets for {a} and {b} in some pair: "
            f"{', '.join(sorted(diff_sets))}"
        )
    lines.append("")

    unpaired = [
        f"{a} only: {k[3]} seed {k[4]}"
        for k in sorted(set(va) - set(vb), key=lambda k: (k[3], k[4]))
    ]
    unpaired += [
        f"{b} only: {k[3]} seed {k[4]}"
        for k in sorted(set(vb) - set(va), key=lambda k: (k[3], k[4]))
    ]
    unpaired += [f"not graded for one or both: {k[3]} seed {k[4]}" for k in ungraded_pairs]
    lines += ["## Unpaired runs (left out of the paired counts)", ""]
    lines += [f"- {u}" for u in unpaired] if unpaired else ["- none"]
    lines.append("")

    infra_runs = [v for v in views if v.kind == "infra" and v.record.variant in (a, b)]
    lines += [f"## Infrastructure failures ({len(infra_runs)} runs, left out of all scores)", ""]
    if infra_runs:
        counts = Counter(v.record.status for v in infra_runs)
        lines.append("- " + ", ".join(f"{s}: {n}" for s, n in sorted(counts.items())))
        lines += [
            f"- {v.record.variant} {v.record.task_id} seed {pair_key(v.record)[4]}: "
            f"{v.record.status}"
            for v in infra_runs
        ]
        if infra_pairs:
            lines.append(f"- pairs left out of the paired counts: {len(infra_pairs)}")
    else:
        lines.append("- none")
    lines.append("")
    return lines


def c_section(views: Sequence[RunView]) -> list[str]:
    cs = [v for v in views if v.record.variant == "C" and v.kind in ("scored", "no_program")]
    if not cs:
        return []
    runs = [v.record for v in cs]
    refuted = 0
    for v in cs:
        ran = [s for s in v.record.simulate_log if s.outcome == "ran"]
        if v.kind == "scored" and ran and v.failed_officially:
            refuted += all(s.agent_outcome == "passed" for s in ran)
    return [
        "## Variant C simulate tool (counted runs)",
        "",
        f"- runs: {len(runs)}",
        f"- mean simulate calls: {_mean([r.simulate_calls for r in runs])}",
        f"- mean rejected: {_mean([r.simulate_rejected for r in runs])}",
        f"- mean simulator infra errors: {_mean([r.simulate_infra_errors for r in runs])}",
        f"- request-cap hits: {sum(r.status == 'cap_exceeded' for r in runs)}",
        "- runs whose own simulate calls all passed (at least one) but that failed an "
        f"official condition (task failed or safety violated): {refuted}",
        "",
    ]


def render(out_dirs: Sequence[Path], a: str, b: str, model: str | None = None) -> str:
    loaded = load(out_dirs)
    chosen = [r for r in select_records(loaded.runs) if r.variant in (a, b)]
    if model is not None:
        chosen = [r for r in chosen if r.model == model]
    check_not_mixed(chosen)
    n_task = conditions_per_task(chosen, loaded.grades)
    views = [view(r, loaded.grades, n_task) for r in chosen]
    lines = [f"# Paired table: {a} vs {b}", ""]
    lines += [f"Out-dirs: {', '.join(str(d) for d in out_dirs)}", ""]
    lines += ["## Per variant", ""]
    lines += variant_table([a, b], views) + [""]
    lines += paired_section(a, b, views)
    lines += c_section(views)
    lines += [FOOTER, ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.paired_table", description=__doc__)
    parser.add_argument("out_dirs", type=Path, nargs="+")
    parser.add_argument("--a", default="B", choices=["A", "B", "C"])
    parser.add_argument("--b", default="C", choices=["A", "B", "C"])
    parser.add_argument("--model", help="use only this model string")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.a == args.b:
        print("--a and --b must differ.", file=sys.stderr)
        return 2
    for d in args.out_dirs:
        if not (d / "runs.jsonl").is_file() or not (d / "grades.jsonl").is_file():
            print(f"{d}: runs.jsonl and grades.jsonl are both needed.", file=sys.stderr)
            return 1
    try:
        text = render(args.out_dirs, args.a, args.b, args.model)
    except MixedRuns as e:
        print(str(e), file=sys.stderr)
        return 2
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
