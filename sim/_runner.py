"""Run one PLCWorld condition in this process and print the result as JSON.

This script runs under PLCWorld's own Python (system python3 natively, or the
python3 inside PLCWorld's evaluator image), so it uses the standard library only
and imports nothing from this repo.

It reads one JSON request on stdin:

    {
      "plcworld_dir": "/path/to/PLCWorld",
      "task_id": "MAT-E01",
      "official_index": 0,          # or null when "scenario" is given
      "scenario": null,             # or a dict shaped like the task's official scenarios
      "program": "PROGRAM ... END_PROGRAM",
      "watch": ["X10", "Y2", ...]   # optional: public I/O addresses to summarise
    }

and prints one JSON line on stdout: {"result": {...}} with the evaluator's
result dict (stamped like evaluate.py does, plus trace_sha256), or
{"runner_error": {...}} if the runner itself failed before a result existed.
Anything the evaluator prints goes to stderr so stdout stays parseable.

With "watch" (sent for custom conditions only), the result also gets "io_summary":
for each watched address, the first scan it was on, the first scan it went back to
zero, how many scans changed it, the last scan that changed it and its final value,
plus the watched addresses the run never recorded (see _io_summary). The values are
read from the PLC memory after each scan (_record_scans): the frames hold only the
addresses PLCWorld observes, which on some tasks is a few of the public ones. Common
backend only; other backends get no summary. Nothing else is returned.

PLCWorld files are never modified. A custom scenario is run by patching the
evaluator in memory, one index past the task's registered conditions:

- common backend: the task's condition count is raised by one and
  PlantPackage.load appends the custom scenario (written to a temp file) to the
  task's scenario list;
- priority backend: engine.evaluate.load returns the custom scenario at the new index;
- motion backend: the implementation's load() returns the custom scenario at the
  new index, and the wrapper's manifest re-check sees the raised count.

One backend per process (PLCWorld's own rule), so each run gets a fresh process.

A request with "op": "check" (no official_index or scenario) runs only PLCWorld's
submission-profile gate for the task: the same Node script and contract file the
task's backend runs in its "submission_profile" phase. It parses the ST (with the
strict type profile) and applies the execution contract (one PROGRAM Main, the
listed I/O with exact types, read-only inputs, supported FBs and functions). No
plant is built and no condition is read. It prints {"result": {"ok": ..., "errors": [...]}}.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


def _load_evaluate(evaluator_dir: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "plcworld_evaluate", evaluator_dir / "evaluate.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load PLCWorld evaluator/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # defines functions only; main() is guarded
    return module


def _copy(scenario: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(scenario))


def _patch_common(backend: Any, task_id: str, scenario_file: Path) -> int:
    task = backend.TASKS[task_id]
    official = int(task["conditions"])
    task["conditions"] = official + 1  # in memory only
    backend.initialize(task["group"])  # puts the group's runtime on sys.path
    plant_spec: Any = importlib.import_module("plant_spec")  # the group's own module
    original_load = plant_spec.PlantPackage.load.__func__
    path = str(scenario_file)

    def patched_load(cls: Any, task_dir: Any) -> Any:
        package = original_load(cls, task_dir)
        scenarios = package.task.get("scenarios")
        if scenarios is not None and len(scenarios) == official:
            package.task["scenarios"] = [*scenarios, path]
        return package

    plant_spec.PlantPackage.load = classmethod(patched_load)
    return official


def _patch_priority(task_id: str, scenario: dict[str, Any]) -> int:
    engine: Any = sys.modules["engine.evaluate"]
    original = engine.load
    official = len(json.loads((engine.HERE / "tasks" / task_id / "scenarios.json").read_text()))

    def load(tid: str, index: int) -> Any:
        if tid == task_id and index == official:
            d, p, _ = original(tid, 0)
            return d, p, _copy(scenario)
        return original(tid, index)

    engine.load = load
    return official


def _patch_motion(backend: Any, evaluator_dir: Path, task_id: str, scenario: dict[str, Any]) -> int:
    manifest = json.loads((evaluator_dir / "motion" / "manifest.json").read_text())
    row = {r["id"]: r for r in manifest["tasks"]}[task_id]
    official = int(row["conditions"])
    real_json = backend.json

    # The motion wrapper re-reads its manifest on every call and range-checks the
    # index; raise this task's count in the parsed copy only.
    def loads(text: Any, *args: Any, **kwargs: Any) -> Any:
        data = real_json.loads(text, *args, **kwargs)
        if isinstance(data, dict) and str(data.get("version", "")).startswith("plcworld-motion/"):
            for r in data.get("tasks", []):
                if r.get("id") == task_id and r.get("conditions") == official:
                    r["conditions"] = official + 1
        return data

    backend.json = SimpleNamespace(loads=loads, dumps=real_json.dumps, dump=real_json.dump)

    impl: Any = importlib.import_module("dependencies." + row["implementation"] + ".evaluate")
    original = impl.load

    def load(directory: Any, index: int = 0) -> Any:
        if Path(directory).name == task_id and index == official:
            package, _ = original(directory, 0)
            return package, _copy(scenario)
        return original(directory, index)

    impl.load = load
    return official


def run(request: dict[str, Any]) -> dict[str, Any]:
    plcworld = Path(request["plcworld_dir"]).resolve()
    evaluator_dir = plcworld / "evaluator"
    task_id = str(request["task_id"])
    official_index = request.get("official_index")
    scenario: dict[str, Any] = request.get("scenario") or {}
    if (official_index is None) == (request.get("scenario") is None):
        raise ValueError("Give exactly one of official_index and scenario")

    ev = _load_evaluate(evaluator_dir)
    manifest = ev.read(evaluator_dir / "manifest.json")
    rows = {r["id"]: r for r in manifest["tasks"]}
    if task_id not in rows:
        raise ValueError("Unknown task: " + task_id)
    row = rows[task_id]
    backend_name = row["backend"]
    if official_index is not None and not 0 <= int(official_index) < int(row["conditions"]):
        raise ValueError("Official index outside the task's registered range")

    ev.verify()  # release seal: we change no files
    with tempfile.TemporaryDirectory(prefix="plc-sim-") as tmp:
        tmp_dir = Path(tmp)
        program = (tmp_dir / "submission.st").resolve()
        program.write_text(str(request["program"]), encoding="utf-8")

        backend = ev.load_backend(backend_name)
        if official_index is not None:
            index = int(official_index)
        elif backend_name == "common":
            scenario_file = (tmp_dir / "custom-scenario.json").resolve()
            scenario_file.write_text(json.dumps(scenario), encoding="utf-8")
            index = _patch_common(backend, task_id, scenario_file)
        elif backend_name == "priority":
            index = _patch_priority(task_id, scenario)
        elif backend_name == "motion":
            index = _patch_motion(backend, evaluator_dir, task_id, scenario)
        else:
            raise ValueError("Unsupported backend: " + str(backend_name))

        watch = [str(a) for a in request.get("watch") or []]
        scans = _record_scans(backend, watch) if watch and backend_name == "common" else None
        if backend_name == "common":
            result, frames = backend.run_case(task_id, program, index)
        else:
            result = backend.evaluate(task_id, program, index, True)
            frames = result.pop("frames", [])
        ev.stamp(result, row)
        if scans is not None:
            # One recorded scan per frame; a scan that raised has no frame.
            result["io_summary"] = _io_summary(scans[: len(frames)], watch)
        raw = json.dumps(frames, ensure_ascii=False, separators=(",", ":")).encode()
        result["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    ev.verify()
    return result


def _record_scans(backend: Any, watch: list[str]) -> list[dict[str, Any]]:
    """Record the watched addresses' values after every program scan; return the list.

    Wraps the common backend's Runtime.run_scan, which stores the bridge's values for
    every address in the task's binding in runtime.memory.values (uppercase address ->
    int, for BOOL, INT and DINT alike). It only reads them: the run, the frames and the
    verdict are unchanged. One process per run, so the patch never outlives it.
    """
    scans: list[dict[str, Any]] = []
    original = backend.Runtime.run_scan

    def run_scan(self: Any, inputs: Any) -> None:
        original(self, inputs)
        values = self.memory.values
        scans.append({a: values[a.upper()] for a in watch if a.upper() in values})

    backend.Runtime.run_scan = run_scan
    return scans


def _io_summary(scans: list[dict[str, Any]], watch: list[str]) -> dict[str, Any]:
    """Summarise the watched addresses over the run, one values dict per scan.

    "On" means non-zero, and the value before the first scan counts as 0. Scans count
    from 0. Addresses no scan recorded are listed in "unobserved", in watch order.
    """
    previous: dict[str, Any] = {a: 0 for a in watch}
    summary: dict[str, dict[str, Any]] = {}
    for scan, values in enumerate(scans):
        for address in watch:
            if address not in values:
                continue
            value = values[address]
            s = summary.setdefault(
                address,
                {
                    "first_on": None,
                    "first_off": None,
                    "changes": 0,
                    "last_change": None,
                    "final": None,
                },
            )
            if value != previous[address]:
                s["changes"] += 1
                s["last_change"] = scan
            if value and s["first_on"] is None:
                s["first_on"] = scan
            elif not value and s["first_on"] is not None and s["first_off"] is None:
                s["first_off"] = scan
            s["final"] = value
            previous[address] = value
    return {
        "scans": len(scans),
        "signals": {a: summary[a] for a in watch if a in summary},
        "unobserved": [a for a in watch if a not in summary],
    }


GATE_TIMEOUT_S = 15  # what PLCWorld's evaluators allow the gate


def _gate_command(evaluator_dir: Path, task_id: str, row: dict[str, Any]) -> tuple[list[str], Path]:
    """The gate command and contract file the task's own backend uses (see the module doc)."""
    backend = row["backend"]
    if backend == "common":
        common = json.loads((evaluator_dir / "common" / "manifest.json").read_text())
        task = {t["id"]: t for t in common["tasks"]}[task_id]
        gate = evaluator_dir / "common" / "groups" / task["group"] / "runtime"
        contract = evaluator_dir / "tasks" / task["suite"] / task["difficulty"] / task_id
        return ["node", str(gate / "candidate_submission_gate.cjs")], contract / "contract.json"
    if backend == "priority":
        engine = evaluator_dir / "priority" / "runtime" / "engine"
        contract = engine / "tasks" / task_id / "submission-contract.json"
        return ["node", str(engine / "submission_gate.cjs")], contract
    if backend == "motion":
        motion = json.loads((evaluator_dir / "motion" / "manifest.json").read_text())
        task = {t["id"]: t for t in motion["tasks"]}[task_id]
        runtime = evaluator_dir / "motion" / "runtime"
        gate = runtime / "dependencies" / task["implementation"] / "submission_gate.cjs"
        contract = evaluator_dir / "motion" / task["package"] / "submission-contract.json"
        return ["node", str(gate), str(runtime / "st_runtime" / "plc")], contract
    raise ValueError("Unsupported backend: " + str(backend))


def check(request: dict[str, Any]) -> dict[str, Any]:
    """Run only the task's submission-profile gate on the program (no plant, no condition)."""
    plcworld = Path(request["plcworld_dir"]).resolve()
    evaluator_dir = plcworld / "evaluator"
    task_id = str(request["task_id"])
    ev = _load_evaluate(evaluator_dir)
    rows = {r["id"]: r for r in ev.read(evaluator_dir / "manifest.json")["tasks"]}
    if task_id not in rows:
        raise ValueError("Unknown task: " + task_id)
    ev.verify()
    command, contract_file = _gate_command(evaluator_dir, task_id, rows[task_id])
    contract = json.loads(contract_file.read_text(encoding="utf-8"))
    proc = subprocess.run(
        command,
        input=json.dumps({"source": str(request["program"]), "contract": contract}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=GATE_TIMEOUT_S,
    )
    profile = json.loads(proc.stdout)
    ev.verify()
    return profile


def main() -> None:
    out = sys.stdout
    try:
        request = json.loads(sys.stdin.read())
        with contextlib.redirect_stdout(sys.stderr):
            result = check(request) if request.get("op") == "check" else run(request)
        payload: dict[str, Any] = {"result": result}
    except Exception as exc:  # report, never hide
        payload = {
            "runner_error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
        }
    out.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
