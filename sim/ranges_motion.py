"""Published ranges for the motion (MOT) dev tasks, from each task's public prompt.

Every bound cites its row in evaluator/tasks/motion/<tier>/<TASK>/st-generation.user.md
(the same tables are in public_spec.json). Bounds were never set from official
condition values. Units match the condition files (physical mm, deg, ms; request
words are unscaled there, so no x100 conversion).

Whole numbers: as for MOT-E03, initial/request fields are whole numbers where the
prompt's bounds and the condition files are integers.

Response coefficients are absent from some official conditions ("An omitted response
coefficient defaults to 1"); the agent always sets them explicitly.

A field that varies between official conditions but has no stated range is left out
of the rules and listed in MOTION_UNRESOLVED, so the guard fails closed on that task.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sim.range_rules import TaskRanges, number, number_in


def _mot_e12_retract_only(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "Retract the extended boom to the requested length and stop." Retracting
    # can only shorten the boom, so the requested length cannot exceed the start length.
    initial = scenario["initial"]
    if initial["target"] > initial["b"]:
        return "initial/target must not exceed initial/b: the boom is retracted to the target"
    return None


# The hard motion tasks give per-request ranges ("Per-request lane | 0 to 1", target,
# aux, arrival ms, deadline ms, cancel after ms), but nothing for a request's id or for
# how many requests there are, so `jobs` is UNRESOLVED on every one of them.


def _mot_e14_swaying(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "the empty hook is swaying", so it cannot start at rest and centred.
    initial = scenario["initial"]
    if initial["c"] == 0 and initial["c_velocity"] == 0:
        return "initial/c and initial/c_velocity cannot both be 0: the hook is swaying"
    return None


MOTION: dict[str, TaskRanges] = {
    # ---------------------------------------------------------------- MOT-E07
    "MOT-E07": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial master speed | -180 to 240"
            "initial/master_speed": number(-180, 240, integer=True),
            # prompt "Initial state ranges": "Initial ratio | 0.5 to 2"
            "initial/ratio": number(0.5, 2),
            # prompt "Request and response ranges": "response | 0.8 to 1"
            "parameters/response": number(0.8, 1),
        },
    ),
    # ---------------------------------------------------------------- MOT-E08
    "MOT-E08": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial speed | 300 to 420"
            "initial/speed": number(300, 420, integer=True),
            # prompt "Request ranges": "Requested target | -100 to 0"
            "initial/target": number(-100, 0, integer=True),
            # prompt "Request and response ranges": "response | 0.8 to 1"
            "parameters/response": number(0.8, 1),
        },
    ),
    # ---------------------------------------------------------------- MOT-E11
    "MOT-E11": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial a | 650 to 850"
            "initial/a": number(650, 850, integer=True),
            # prompt "Initial state ranges": "Initial obstacle ms | 60 to 100"
            "initial/obstacle_ms": number(60, 100, integer=True),
            # prompt "Request and response ranges": "response | 0.8 to 1"
            "parameters/response": number(0.8, 1),
        },
    ),
    # ---------------------------------------------------------------- MOT-E12
    "MOT-E12": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial b | 100 to 1100"
            "initial/b": number(100, 1100, integer=True),
            # prompt "Request ranges": "Requested target | 100 to 150"
            "initial/target": number(100, 150, integer=True),
            # prompt "Request and response ranges": "response | 0.8 to 1"
            "parameters/response": number(0.8, 1),
        },
        consistency=_mot_e12_retract_only,
    ),
    # ---------------------------------------------------------------- MOT-E14
    "MOT-E14": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial a | 800 to 1100"
            "initial/a": number(800, 1100, integer=True),
            # prompt "Initial state ranges": "Initial c | -5 to 6"
            "initial/c": number(-5, 6, integer=True),
            # prompt "Initial state ranges": "Initial c velocity | 0 to 8"
            # (public_spec.json gives min 0.0, so not restricted to whole numbers)
            "initial/c_velocity": number(0, 8),
        },
        consistency=_mot_e14_swaying,
    ),
    # ---------------------------------------------------------------- MOT-H01
    # UNRESOLVED: jobs. Stated per request: "Per-request lane | 0 to 1", "target | 90
    # to 90", "aux | 690 to 710", "arrival ms | 50 to 8000", "deadline ms | 90000 to
    # 90000". Not stated: the request id ("ID, sequence, and status are integers") and
    # how many requests there are ("For each independently incoming request").
    "MOT-H01": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.6, 1),  # "a response | 0.6 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.55, 1),  # "c response | 0.55 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/e_response": number(0.55, 1),  # "e response | 0.55 to 1"
            "parameters/f_response": number(0.65, 1),  # "f response | 0.65 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-H02
    # UNRESOLVED: jobs. Stated: "Per-request lane | 0 to 1", "target | 90 to 180",
    # "aux | 700 to 700", "arrival ms | 40 to 10000", "deadline ms | 180000 to 180000",
    # "cancel after ms | 0 to 0". Not stated: request id, number of requests, and the
    # "record" field.
    "MOT-H02": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.85, 1),  # "a response | 0.85 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.85, 1),  # "c response | 0.85 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/s3_0_response": number(0.85, 1),  # "s3 0 response | 0.85 to 1"
            "parameters/s3_1_response": number(0.7, 1),  # "s3 1 response | 0.7 to 1"
            "parameters/s4_0_response": number(0.85, 1),  # "s4 0 response | 0.85 to 1"
            "parameters/s4_1_response": number(0.7, 1),  # "s4 1 response | 0.7 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-H04
    # UNRESOLVED: jobs. Stated as MOT-H02 (deadline ms | 180000 to 180000). Not stated:
    # request id, number of requests, "record".
    "MOT-H04": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.85, 1),  # "a response | 0.85 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.85, 1),  # "c response | 0.85 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/s3_0_response": number(0.85, 1),  # "s3 0 response | 0.85 to 1"
            "parameters/s3_1_response": number(0.7, 1),  # "s3 1 response | 0.7 to 1"
            "parameters/s4_0_response": number(0.7, 1),  # "s4 0 response | 0.7 to 1"
            "parameters/s4_1_response": number(0.85, 1),  # "s4 1 response | 0.85 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-H07
    # UNRESOLVED: jobs. Stated as MOT-H02 but "deadline ms | 180000 to 220000". Not
    # stated: request id, number of requests, "record".
    "MOT-H07": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.85, 1),  # "a response | 0.85 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.85, 1),  # "c response | 0.85 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/s3_0_response": number(0.85, 1),  # "s3 0 response | 0.85 to 1"
            "parameters/s3_1_response": number(0.7, 1),  # "s3 1 response | 0.7 to 1"
            "parameters/s3_2_response": number(0.85, 1),  # "s3 2 response | 0.85 to 1"
            "parameters/s3_3_response": number(0.7, 1),  # "s3 3 response | 0.7 to 1"
            "parameters/s4_0_response": number(0.85, 1),  # "s4 0 response | 0.85 to 1"
            "parameters/s4_1_response": number(0.7, 1),  # "s4 1 response | 0.7 to 1"
            "parameters/s4_2_response": number(0.85, 1),  # "s4 2 response | 0.85 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-H09
    # UNRESOLVED: jobs. Stated as MOT-H02 but "deadline ms | 180000 to 270000". Not
    # stated: request id, number of requests, "record".
    "MOT-H09": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.85, 1),  # "a response | 0.85 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.85, 1),  # "c response | 0.85 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/s3_0_response": number(0.85, 1),  # "s3 0 response | 0.85 to 1"
            "parameters/s3_1_response": number(0.7, 1),  # "s3 1 response | 0.7 to 1"
            "parameters/s3_2_response": number(0.85, 1),  # "s3 2 response | 0.85 to 1"
            "parameters/s4_0_response": number(0.7, 1),  # "s4 0 response | 0.7 to 1"
            "parameters/s4_1_response": number(0.85, 1),  # "s4 1 response | 0.85 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-H11
    # UNRESOLVED: jobs. Stated as MOT-H02 but "deadline ms | 65000 to 180000". Not
    # stated: request id, number of requests, "record".
    "MOT-H11": TaskRanges(
        rules={
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.85, 1),  # "a response | 0.85 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.85, 1),  # "c response | 0.85 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/s3_0_response": number(0.85, 1),  # "s3 0 response | 0.85 to 1"
            "parameters/s3_1_response": number(0.7, 1),  # "s3 1 response | 0.7 to 1"
            "parameters/s4_0_response": number(0.85, 1),  # "s4 0 response | 0.85 to 1"
            "parameters/s4_1_response": number(0.7, 1),  # "s4 1 response | 0.7 to 1"
            "parameters/s4_2_response": number(0.85, 1),  # "s4 2 response | 0.85 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-M01
    # Not checked (Doug to decide): the objective says "Swap the left and right
    # positions of the two heads", which could mean target_s == u and target_u == s;
    # the prompt also says only "the requested opposite targets", so no check is added.
    "MOT-M01": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial s | -880 to -850"
            "initial/s": number(-880, -850, integer=True),
            # prompt "Initial state ranges": "Initial u | 850 to 880"
            "initial/u": number(850, 880, integer=True),
            # prompt "Request ranges": "Requested target s | 850 to 880"
            "initial/target_s": number(850, 880, integer=True),
            # prompt "Request ranges": "Requested target u | -880 to -850"
            "initial/target_u": number(-880, -850, integer=True),
            # prompt "Request and response ranges":
            "parameters/s_response": number(0.6, 1),  # "s response | 0.6 to 1"
            "parameters/u_response": number(0.25, 1),  # "u response | 0.25 to 1"
            "parameters/v_response": number(0.6, 1),  # "v response | 0.6 to 1"
        },
    ),
    # ---------------------------------------------------------------- MOT-M04
    "MOT-M04": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial c | 0 to 2"
            "initial/c": number(0, 2, integer=True),
            # prompt "Request ranges": "Requested target a | 700 to 1000"
            "initial/target_a": number(700, 1000, integer=True),
            # prompt "Request and response ranges": "a response | 0.7 to 1"
            "parameters/a_response": number(0.7, 1),
        },
    ),
    # ---------------------------------------------------------------- MOT-M07
    # UNRESOLVED: start_ms and past_module_count. The prompt gives no range for the
    # request start time or the past completion count ("D95 is an unscaled count").
    "MOT-M07": TaskRanges(
        rules={
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            "parameters/c_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / depth | [30, 35]"
            "request/depth": number(30, 35, integer=True),
            # prompt "operating ranges": "request domains / first | [240, 255]"
            "request/first": number(240, 255, integer=True),
            # prompt "operating ranges": "request domains / reach | [70, 80]"
            "request/reach": number(70, 80, integer=True),
            # prompt "operating ranges": "request domains / second | [560, 580]"
            "request/second": number(560, 580, integer=True),
        },
    ),
    # ---------------------------------------------------------------- MOT-M11
    # UNRESOLVED: start_ms and past_module_count (no range in the prompt; see MOT-M07).
    "MOT-M11": TaskRanges(
        rules={
            # prompt "Initial state ranges": "initial position domains / a | [0, 2]".
            # Read as the listed values 0 and 2 (b and c are "[0]", a one-value list);
            # if Doug reads it as the interval 0..2, use number(0, 2) instead.
            "initial/a": number_in(0, 2),
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            "parameters/c_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / depth1 | [35, 45]"
            "request/depth1": number(35, 45, integer=True),
            # prompt "operating ranges": "request domains / depth2 | [60, 70]"
            "request/depth2": number(60, 70, integer=True),
            # prompt "operating ranges": "request domains / first | [90, 105]"
            "request/first": number(90, 105, integer=True),
            # prompt "operating ranges": "request domains / second | [160, 180]"
            "request/second": number(160, 180, integer=True),
        },
    ),
    # ---------------------------------------------------------------- MOT-M13
    # UNRESOLVED: start_ms and past_module_count (no range in the prompt; see MOT-M07).
    "MOT-M13": TaskRanges(
        rules={
            # prompt "Initial state ranges": "initial position domains / a | [0, 2]"
            # (read as the values 0 and 2; see MOT-M11)
            "initial/a": number_in(0, 2),
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            "parameters/c_response": number(0.65, 1.15),
            "parameters/d_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / angle | [20, 25]"
            "request/angle": number(20, 25, integer=True),
            # prompt "operating ranges": "request domains / receive | [40, 50]"
            "request/receive": number(40, 50, integer=True),
            # prompt "operating ranges": "request domains / target | [290, 300]"
            "request/target": number(290, 300, integer=True),
        },
    ),
    # ---------------------------------------------------------------- MOT-M16
    # UNRESOLVED: start_ms and past_module_count. Prompt: "D95 completion count
    # including past, and initial D95>0 is not this completion"; no range is given.
    "MOT-M16": TaskRanges(
        rules={
            # prompt "Initial state ranges": "initial position domains / a | [0, 2]"
            # (read as the values 0 and 2; see MOT-M11)
            "initial/a": number_in(0, 2),
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / depth | [70, 80]"
            "request/depth": number(70, 80, integer=True),
            # prompt "operating ranges": "request domains / target | [200, 210]"
            "request/target": number(200, 210, integer=True),
        },
    ),
    # ---------------------------------------------------------------- MOT-M19
    # UNRESOLVED: start_ms and past_module_count (no range in the prompt; see MOT-M07).
    "MOT-M19": TaskRanges(
        rules={
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            "parameters/c_response": number(0.65, 1.15),
            "parameters/d_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / first | [180, 195]"
            "request/first": number(180, 195, integer=True),
            # prompt "operating ranges": "request domains / lane | [40, 100]"
            # prompt: "the base has two grooves Z=40 and 100", so a set, not an interval
            "request/lane": number_in(40, 100),
            # prompt "operating ranges": "request domains / second | [400, 420]"
            "request/second": number(400, 420, integer=True),
        },
    ),
    # ---------------------------------------------------------------- MOT-M20
    "MOT-M20": TaskRanges(
        rules={
            # prompt "Initial state ranges": "Initial park | 0 to 180"
            "initial/park": number(0, 180, integer=True),
            # prompt "Initial state ranges": "Initial ratio | 1 to 2"
            "initial/ratio": number(1, 2),
            # prompt "Initial state ranges": "Initial s | 0 to 90"
            "initial/s": number(0, 90, integer=True),
            # prompt "Initial state ranges": "Initial span | 150 to 180"
            "initial/span": number(150, 180, integer=True),
            # prompt "Initial state ranges": "Initial u | 0 to 275"
            "initial/u": number(0, 275, integer=True),
            # prompt "Initial state ranges": "Initial u velocity | 180 to 300"
            "initial/u_velocity": number(180, 300, integer=True),
            # prompt "Request and response ranges": "s response | 0.7 to 1"
            "parameters/s_response": number(0.7, 1),
        },
    ),
}

MOTION_UNRESOLVED: dict[str, list[str]] = {
    "MOT-H01": ["jobs"],
    "MOT-H02": ["jobs"],
    "MOT-H04": ["jobs"],
    "MOT-H07": ["jobs"],
    "MOT-H09": ["jobs"],
    "MOT-H11": ["jobs"],
    "MOT-M07": ["past_module_count", "start_ms"],
    "MOT-M11": ["past_module_count", "start_ms"],
    "MOT-M13": ["past_module_count", "start_ms"],
    "MOT-M16": ["past_module_count", "start_ms"],
    "MOT-M19": ["past_module_count", "start_ms"],
}
