"""Unit tests for the runner's I/O summary (sim/_runner.py, standard library only)."""

from __future__ import annotations

from typing import Any

from sim._runner import _io_summary, _record_scans


def _scans(values: dict[str, list[int]]) -> list[dict[str, Any]]:
    n = len(next(iter(values.values())))
    return [{a: v[scan] for a, v in values.items()} for scan in range(n)]


def test_first_on_first_off_changes_last_change_and_final() -> None:
    scans = _scans({"X10": [0, 0, 1, 1, 0, 1], "Y2": [0, 0, 0, 0, 1, 1], "D20": [0, 5, 7, 0, 3, 3]})
    out = _io_summary(scans, ["X10", "Y2", "D20"])
    assert out["scans"] == 6 and out["unobserved"] == []
    assert out["signals"]["X10"] == {
        "first_on": 2,
        "first_off": 4,
        "changes": 3,
        "last_change": 5,
        "final": 1,
    }
    assert out["signals"]["Y2"] == {
        "first_on": 4,
        "first_off": None,
        "changes": 1,
        "last_change": 4,
        "final": 1,
    }
    # Numeric: "on" is non-zero; the return to zero after first_off is only a change.
    assert out["signals"]["D20"] == {
        "first_on": 1,
        "first_off": 3,
        "changes": 4,
        "last_change": 4,
        "final": 3,
    }


def test_on_from_the_first_scan_counts_from_zero() -> None:
    out = _io_summary(_scans({"X10": [1, 1], "Y2": [0, 0]}), ["X10", "Y2"])
    assert out["signals"]["X10"]["first_on"] == 0 and out["signals"]["X10"]["changes"] == 1
    assert out["signals"]["Y2"] == {
        "first_on": None,
        "first_off": None,
        "changes": 0,
        "last_change": None,
        "final": 0,
    }


def test_only_watched_addresses_in_watch_order_and_unobserved_listed() -> None:
    scans = _scans({"X10": [0, 1], "Y2": [0, 1], "D99": [4, 4]})
    out = _io_summary(scans, ["Y2", "X10", "NOT_RECORDED"])
    assert list(out["signals"]) == ["Y2", "X10"]  # D99 not watched
    assert out["unobserved"] == ["NOT_RECORDED"]


def test_empty_run() -> None:
    assert _io_summary([], ["Y2"]) == {"scans": 0, "signals": {}, "unobserved": ["Y2"]}


class _Memory:
    def __init__(self) -> None:
        self.values: dict[str, int] = {}


class _Runtime:
    """Shaped like the common backend's Runtime: run_scan fills memory.values."""

    def __init__(self, script: list[dict[str, int]]) -> None:
        self.memory = _Memory()
        self.script = list(script)

    def run_scan(self, inputs: Any) -> None:
        self.memory.values = self.script.pop(0)


class _Backend:
    Runtime = _Runtime


def test_record_scans_reads_memory_after_each_scan_and_changes_nothing() -> None:
    scans = _record_scans(_Backend, ["X1F", "D100", "Y14"])
    runtime = _Runtime([{"X1F": 1, "D100": -70000, "M5": 9}, {"X1F": 0, "D100": 3, "Y14": 1}])
    runtime.run_scan({})
    assert runtime.memory.values == {"X1F": 1, "D100": -70000, "M5": 9}  # untouched
    runtime.run_scan({})
    # DINT values pass through; unwatched (M5) and absent (Y14 in scan 0) are left out.
    assert scans == [{"X1F": 1, "D100": -70000}, {"X1F": 0, "D100": 3, "Y14": 1}]
