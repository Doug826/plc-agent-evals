"""Unit tests for the runner's I/O summary (sim/_runner.py, standard library only)."""

from __future__ import annotations

from typing import Any

from sim._runner import _io_summary


def _frames(values: dict[str, list[int]], bits: tuple[str, ...] = ("X10", "Y2")) -> list[Any]:
    n = len(next(iter(values.values())))
    frames: list[Any] = []
    for scan in range(n):
        plc = {
            "bits": {a: v[scan] for a, v in values.items() if a in bits},
            "words": {a: v[scan] for a, v in values.items() if a not in bits},
        }
        # Plant state and internal command names sit beside "plc"; never summarised.
        frames.append(
            {"scan": scan, "plc": plc, "plant": {"secret": 1}, "command_image": {"grip": 1}}
        )
    return frames


def test_first_on_first_off_changes_and_final() -> None:
    frames = _frames(
        {"X10": [0, 0, 1, 1, 0, 1], "Y2": [0, 0, 0, 0, 1, 1], "D20": [0, 5, 7, 0, 3, 3]}
    )
    out = _io_summary(frames, ["X10", "Y2", "D20"])
    assert out["scans"] == 6
    assert out["signals"]["X10"] == {"first_on": 2, "first_off": 4, "changes": 3, "final": 1}
    assert out["signals"]["Y2"] == {"first_on": 4, "first_off": None, "changes": 1, "final": 1}
    # Numeric: "on" is non-zero; a later return to zero after first_off is only a change.
    assert out["signals"]["D20"] == {"first_on": 1, "first_off": 3, "changes": 4, "final": 3}


def test_on_from_the_first_scan_counts_from_zero() -> None:
    out = _io_summary(_frames({"X10": [1, 1], "Y2": [0, 0]}), ["X10", "Y2"])
    assert out["signals"]["X10"]["first_on"] == 0 and out["signals"]["X10"]["changes"] == 1
    assert out["signals"]["Y2"] == {"first_on": None, "first_off": None, "changes": 0, "final": 0}


def test_only_watched_addresses_in_watch_order() -> None:
    frames = _frames({"X10": [0, 1], "Y2": [0, 1], "D99": [4, 4]})
    out = _io_summary(frames, ["Y2", "X10", "NOT_IN_FRAMES"])
    assert list(out["signals"]) == ["Y2", "X10"]  # D99 not watched; NOT_IN_FRAMES absent


def test_empty_frames() -> None:
    assert _io_summary([], ["Y2"]) == {"scans": 0, "signals": {}}
