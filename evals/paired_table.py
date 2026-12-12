"""Format paired B-vs-C (or any two variants) results from pilot out-dirs as markdown.

    uv run python -m evals.paired_table cvb-20/seed-1 cvb-20/seed-2 cvb-20/seed-3 \
        --a B --b C --out cvb-20/paired.md

Formatting and counting only: no statistics, no intervals, no p-values. Reads
runs.jsonl and grades.jsonl from each out-dir and pairs runs by task and seed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from agent.models import GradeRecord, RunRecord
from agent.pilot import read_grades, read_runs

FOOTER = "Raw counts on dev tasks only; repeats are not independent of task; no interval is given."


@dataclass
class RunTally:
    """One run's official-condition counts. A run with no final program fails every
    condition of its task; conditions with infrastructure errors are left out."""

    passed: int
    scored: int
    total: int  # conditions the run should have been scored on
    safety_violations: int
    safety_scored: int
    infra: int
    graded: bool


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


def conditions_per_task(grades: dict[str, GradeRecord]) -> dict[str, int]:
    out: dict[str, int] = {}
    for g in grades.values():
        out[g.task_id] = max(out.get(g.task_id, 0), len(g.conditions))
    return out


def tally(record: RunRecord, grade: GradeRecord | None, n_task: dict[str, int]) -> RunTally:
    if grade is None:
        return RunTally(0, 0, 0, 0, 0, 0, graded=False)
    if record.final is None or not grade.conditions:
        n = n_task.get(record.task_id, 0)
        return RunTally(0, n, n, 0, 0, 0, graded=True)
    scored = [c for c in grade.conditions if c.status == "ok" and c.U is not None]
    return RunTally(
        passed=sum(1 for c in scored if c.U),
        scored=len(scored),
        total=len(grade.conditions),
        safety_violations=sum(1 for c in grade.conditions if c.V),
        safety_scored=sum(1 for c in grade.conditions if c.V is not None),
        infra=len(grade.conditions) - len(scored),
        graded=True,
    )


def seed_label(record: RunRecord) -> str:
    return "none" if record.seed is None else str(record.seed)


def _pct(num: int, den: int) -> str:
    return "-" if den == 0 else f"{100 * num / den:.1f}%"


def _mean(values: Sequence[float]) -> str:
    return "-" if not values else f"{sum(values) / len(values):.2f}"


def variant_table(variants: Sequence[str], loaded: Loaded) -> list[str]:
    n_task = conditions_per_task(loaded.grades)
    lines = [
        "| variant | runs | conditions passed / scored | runs passing every condition "
        "| safety violation rate | infra errors | cap hits | mean cost USD | mean seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        runs = [r for r in loaded.runs if r.variant == v]
        tallies = [tally(r, loaded.grades.get(r.run_id), n_task) for r in runs]
        graded = [t for t in tallies if t.graded]
        full = [t for t in graded if t.scored == t.total]
        costs = [float(r.cost_usd) for r in runs if r.cost_usd is not None]
        cost = _mean(costs) if len(costs) == len(runs) else "-"
        p, s = sum(t.passed for t in graded), sum(t.scored for t in graded)
        sv, ss = sum(t.safety_violations for t in graded), sum(t.safety_scored for t in graded)
        lines.append(
            f"| {v} | {len(runs)} ({len(graded)} graded) | {p}/{s} ({_pct(p, s)}) "
            f"| {sum(1 for t in full if t.passed == t.total)}/{len(full)} "
            f"| {sv}/{ss} ({_pct(sv, ss)}) | {sum(t.infra for t in graded)} "
            f"| {sum(r.status == 'cap_exceeded' for r in runs)} | {cost} "
            f"| {_mean([r.duration_s for r in runs])} |"
        )
    return lines


Key = tuple[str, str]  # (task_id, seed label)


def index_runs(runs: Sequence[RunRecord], variant: str) -> tuple[dict[Key, RunRecord], list[Key]]:
    """Runs of one variant by (task, seed). A repeated key keeps the last run and is returned."""
    out: dict[Key, RunRecord] = {}
    dupes: list[Key] = []
    for r in runs:
        if r.variant != variant:
            continue
        key = (r.task_id, seed_label(r))
        if key in out:
            dupes.append(key)
        out[key] = r
    return out, dupes


def _frac(num: int, den: int) -> str:
    return f"{num}/{den}"


def paired_section(a: str, b: str, loaded: Loaded) -> list[str]:
    n_task = conditions_per_task(loaded.grades)
    ia, dupes_a = index_runs(loaded.runs, a)
    ib, dupes_b = index_runs(loaded.runs, b)
    paired = sorted(set(ia) & set(ib))
    lines: list[str] = []

    only_a = sorted(set(ia) - set(ib))
    only_b = sorted(set(ib) - set(ia))
    # A pair needs both runs graded; an ungraded one is listed as unpaired too.
    ungraded = [
        k for k in paired if ia[k].run_id not in loaded.grades or ib[k].run_id not in loaded.grades
    ]
    paired = [k for k in paired if k not in ungraded]

    tallies = {
        k: (
            tally(ia[k], loaded.grades.get(ia[k].run_id), n_task),
            tally(ib[k], loaded.grades.get(ib[k].run_id), n_task),
        )
        for k in paired
    }
    tasks = sorted({k[0] for k in paired})

    lines += [f"## Per task and seed (conditions passed / scored; {a} vs {b})", ""]
    lines += [f"| task | seed | {a} | {b} |", "|---|---|---|---|"]
    for k in paired:
        ta, tb = tallies[k]
        lines.append(
            f"| {k[0]} | {k[1]} | {_frac(ta.passed, ta.scored)} | {_frac(tb.passed, tb.scored)} |"
        )
    lines.append("")

    higher = equal = lower = ceiling = 0
    no_rate: list[str] = []
    for t in tasks:
        pa = [tallies[k][0] for k in paired if k[0] == t]
        pb = [tallies[k][1] for k in paired if k[0] == t]
        sa, sb = sum(x.scored for x in pa), sum(x.scored for x in pb)
        if sa == 0 or sb == 0:
            no_rate.append(t)
            continue
        ra, rb = Fraction(sum(x.passed for x in pa), sa), Fraction(sum(x.passed for x in pb), sb)
        higher += rb > ra
        equal += rb == ra
        lower += rb < ra
        ceiling += all(x.passed == x.total for x in pa + pb)
    lines += [
        f"## Tasks, {b} against {a} (mean condition success over each task's paired runs)",
        "",
        f"- paired runs: {len(paired)} over {len(tasks)} tasks",
        f"- {b} higher: {higher}; equal: {equal}; lower: {lower}",
        f"- at ceiling (every condition passed in every paired run, both variants): {ceiling}",
    ]
    if no_rate:
        lines.append(
            f"- no scored conditions for one variant, left out of those counts: "
            f"{', '.join(no_rate)}"
        )
    lines.append("")

    unpaired = [f"{a} only: {t} seed {s}" for t, s in only_a]
    unpaired += [f"{b} only: {t} seed {s}" for t, s in only_b]
    unpaired += [f"not graded for both: {t} seed {s}" for t, s in ungraded]
    unpaired += [f"repeated {a} run (last kept): {t} seed {s}" for t, s in dupes_a]
    unpaired += [f"repeated {b} run (last kept): {t} seed {s}" for t, s in dupes_b]
    lines += ["## Unpaired runs (left out of the paired counts)", ""]
    lines += [f"- {u}" for u in unpaired] if unpaired else ["- none"]
    lines.append("")
    return lines


def c_section(loaded: Loaded) -> list[str]:
    runs = [r for r in loaded.runs if r.variant == "C"]
    if not runs:
        return []
    refuted = 0
    for r in runs:
        ran = [s for s in r.simulate_log if s.outcome == "ran"]
        grade = loaded.grades.get(r.run_id)
        if not ran or grade is None or r.final is None:
            continue
        own_passed = all(s.agent_outcome == "passed" for s in ran)
        failed = any(c.status == "ok" and c.U is False for c in grade.conditions)
        refuted += own_passed and failed
    return [
        "## Variant C simulate tool",
        "",
        f"- runs: {len(runs)}",
        f"- mean simulate calls: {_mean([r.simulate_calls for r in runs])}",
        f"- mean rejected: {_mean([r.simulate_rejected for r in runs])}",
        f"- mean simulator infra errors: {_mean([r.simulate_infra_errors for r in runs])}",
        f"- request-cap hits: {sum(r.status == 'cap_exceeded' for r in runs)}",
        f"- runs whose own simulate calls all passed but that failed an official condition: "
        f"{refuted}",
        "",
    ]


def render(out_dirs: Sequence[Path], a: str, b: str) -> str:
    loaded = load(out_dirs)
    lines = [f"# Paired table: {a} vs {b}", ""]
    lines += [f"Out-dirs: {', '.join(str(d) for d in out_dirs)}", ""]
    lines += ["## Per variant (all runs of the variant)", ""]
    lines += variant_table([a, b], loaded) + [""]
    lines += paired_section(a, b, loaded)
    lines += c_section(loaded)
    lines += [FOOTER, ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.paired_table", description=__doc__)
    parser.add_argument("out_dirs", type=Path, nargs="+")
    parser.add_argument("--a", default="B", choices=["A", "B", "C"])
    parser.add_argument("--b", default="C", choices=["A", "B", "C"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.a == args.b:
        print("--a and --b must differ.", file=sys.stderr)
        return 2
    for d in args.out_dirs:
        if not (d / "runs.jsonl").is_file() or not (d / "grades.jsonl").is_file():
            print(f"{d}: runs.jsonl and grades.jsonl are both needed.", file=sys.stderr)
            return 1
    text = render(args.out_dirs, args.a, args.b)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
