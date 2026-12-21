"""Published ranges for the motion (MOT) dev tasks, from each task's public prompt.

Every bound cites its row in evaluator/tasks/motion/<tier>/<TASK>/st-generation.user.md
(the same tables are in public_spec.json). Bounds were never set from official
condition values. Units match the condition files (physical mm, deg, ms; request
words are unscaled there, so no x100 conversion).

Whole numbers: as for MOT-E03, initial/request fields are whole numbers where the
prompt's bounds and the condition files are integers.

Response coefficients are absent from some official conditions ("An omitted response
coefficient defaults to 1"); the agent always sets them explicitly.

A field that varies between official conditions but has no stated range is kept
fixed where it can be (the request ids and "record" of jobs; see below), otherwise left
out of the rules and listed in MOTION_UNRESOLVED, so the guard fails closed on that task.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sim.range_rules import (
    Derive,
    Rule,
    TaskRanges,
    checked_by_consistency,
    kept_at,
    number,
    number_in,
    number_requests,
    request_list,
)


def _mot_e12_retract_only(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "Retract the extended boom to the requested length and stop." Retracting
    # can only shorten the boom, so the requested length cannot exceed the start length.
    initial = scenario["initial"]
    if initial["target"] > initial["b"]:
        return "initial/target must not exceed initial/b: the boom is retracted to the target"
    return None


# start_ms and past_module_count for MOT-M07, M11, M13, M16 and M19: STUDY
# CONVENTION (not in the public spec, which gives no range for either; both vary
# between official conditions, and these tasks' planar and spatial plants read both
# with no default, so a value must be chosen).
# - past_module_count is fixed at 1, as the PLCWorld authors suggested (email of
#   21 Dec 2026; their reference passed with initial counts 0, 1, 3 and 6, and in
#   MOT-M16 a positive count also separates past completions from this one).
# - start_ms is fixed at 30 ms. The authors have not commented on it yet (to ask).
#   30 ms is the value most official conditions use (four of five per task; the
#   fifth uses 100) and the shared motion plant's default when start_ms is absent
#   (motion/runtime/dependencies/plant.py, not these tasks' own plants). It is never
#   settable or shown to the agent, so it gives C nothing about the hidden conditions.
_M_KEPT, _M_KEPT_DERIVE = kept_at(start_ms=30, past_module_count=1)
_M_KEPT_RULES = {"past_module_count": checked_by_consistency, "start_ms": checked_by_consistency}


# ---------- requests ("jobs") of the hard motion tasks ----------
#
# Each prompt's "Request and response ranges" table gives per-request ranges ("Per-
# request lane | 0 to 1", target, aux, arrival ms, deadline ms and, except MOT-H01,
# cancel after ms); the PLCWorld authors' ranges file (15 Dec) maps them to jobs[]
# (public key requests[]). Not stated: a request's id, its "record" field and how
# many requests there are. id and record are kept fixed (decision of 10 Dec, which the
# authors also advise): derive numbers the requests 1, 2, ... and sets record to null.
#
# Number of requests: STUDY CONVENTION (not in the public spec, which states no
# maximum; the prompts say only "For each independently incoming request" and "All
# including future requests"). The PLCWorld authors (email of 21 Dec 2026) suggested
# one to four requests per condition for the main experiment, and that a condition
# with more than one request includes both lanes. In their reference checks 15 of 21
# four-request conditions passed and none of 53 eight-request ones did; larger
# workloads are left for a separate stress test.

_MIN_JOBS = 1
_MAX_JOBS = 4


def _jobs(
    *,
    target: tuple[int, int],
    aux: tuple[int, int],
    arrival: tuple[int, int],
    deadline: tuple[int, int],
    cancel: bool = True,
) -> tuple[Rule, Derive]:
    fields: dict[str, Rule] = {
        "lane": number(0, 1, integer=True),
        "target": number(*target, integer=True),
        "aux": number(*aux, integer=True),
        "arrival_ms": number(*arrival, integer=True),
        "deadline_ms": number(*deadline, integer=True),
    }
    fixed: dict[str, None] = {}
    if cancel:
        fields["cancel_after_ms"] = number(0, 0, integer=True)
        fixed["record"] = None
    return (
        request_list(
            fields, min_requests=_MIN_JOBS, max_requests=_MAX_JOBS, fixed=fixed, both_lanes=True
        ),
        number_requests("jobs", fixed),
    )


# MOT-H01 (MOT-H01-045-7): "Per-request lane | 0 to 1", "target | 90 to 90", "aux | 690
# to 710", "arrival ms | 50 to 8000", "deadline ms | 90000 to 90000"; no cancel field.
_H01_JOBS, _H01_NUMBER = _jobs(
    target=(90, 90), aux=(690, 710), arrival=(50, 8000), deadline=(90000, 90000), cancel=False
)
# MOT-H02 (MOT-H02-042-8) and MOT-H04 (MOT-H04-046-8): "Per-request lane | 0 to 1",
# "target | 90 to 180", "aux | 700 to 700", "arrival ms | 40 to 10000", "deadline ms |
# 180000 to 180000", "cancel after ms | 0 to 0".
_H02_JOBS, _H02_NUMBER = _jobs(
    target=(90, 180), aux=(700, 700), arrival=(40, 10000), deadline=(180000, 180000)
)
# MOT-H07 (MOT-H07-038-8): as MOT-H02 but "deadline ms | 180000 to 220000".
_H07_JOBS, _H07_NUMBER = _jobs(
    target=(90, 180), aux=(700, 700), arrival=(40, 10000), deadline=(180000, 220000)
)
# MOT-H09 (MOT-H09-038-8): as MOT-H02 but "deadline ms | 180000 to 270000".
_H09_JOBS, _H09_NUMBER = _jobs(
    target=(90, 180), aux=(700, 700), arrival=(40, 10000), deadline=(180000, 270000)
)
# MOT-H11 (MOT-H11-035-8): as MOT-H02 but "deadline ms | 65000 to 180000".
_H11_JOBS, _H11_NUMBER = _jobs(
    target=(90, 180), aux=(700, 700), arrival=(40, 10000), deadline=(65000, 180000)
)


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
    # jobs: see the request rules above (MOT-H01).
    "MOT-H01": TaskRanges(
        rules={
            "jobs": _H01_JOBS,
            # prompt "Request and response ranges":
            "parameters/a_response": number(0.6, 1),  # "a response | 0.6 to 1"
            "parameters/b_response": number(0.7, 1),  # "b response | 0.7 to 1"
            "parameters/c_response": number(0.55, 1),  # "c response | 0.55 to 1"
            "parameters/d_response": number(0.7, 1),  # "d response | 0.7 to 1"
            "parameters/e_response": number(0.55, 1),  # "e response | 0.55 to 1"
            "parameters/f_response": number(0.65, 1),  # "f response | 0.65 to 1"
        },
        derive=_H01_NUMBER,
    ),
    # ---------------------------------------------------------------- MOT-H02
    # jobs: see the request rules above (MOT-H02).
    "MOT-H02": TaskRanges(
        rules={
            "jobs": _H02_JOBS,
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
        derive=_H02_NUMBER,
    ),
    # ---------------------------------------------------------------- MOT-H04
    # jobs: see the request rules above (MOT-H04).
    "MOT-H04": TaskRanges(
        rules={
            "jobs": _H02_JOBS,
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
        derive=_H02_NUMBER,
    ),
    # ---------------------------------------------------------------- MOT-H07
    # jobs: see the request rules above (MOT-H07).
    "MOT-H07": TaskRanges(
        rules={
            "jobs": _H07_JOBS,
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
        derive=_H07_NUMBER,
    ),
    # ---------------------------------------------------------------- MOT-H09
    # jobs: see the request rules above (MOT-H09).
    "MOT-H09": TaskRanges(
        rules={
            "jobs": _H09_JOBS,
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
        derive=_H09_NUMBER,
    ),
    # ---------------------------------------------------------------- MOT-H11
    # jobs: see the request rules above (MOT-H11).
    "MOT-H11": TaskRanges(
        rules={
            "jobs": _H11_JOBS,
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
        derive=_H11_NUMBER,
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
    # start_ms and past_module_count: kept fixed (study convention, see _M_KEPT above).
    # Request domains ("request domains / first | [240, 255]") are the listed values,
    # not intervals: the authors' file keeps the motion backend's listed initial and
    # request domains as discrete choices (source ids on each line; same for MOT-M11,
    # M13, M16, M19, as initial/a and MOT-M19 request/lane already were).
    "MOT-M07": TaskRanges(
        rules={
            **_M_KEPT_RULES,
            # prompt "operating ranges": "sensor mark range | [60, 90]"
            "mark": number(60, 90, integer=True),
            # prompt "operating ranges": "module duration range ms | [200, 500]"
            "module_duration_ms": number(200, 500, integer=True),
            # prompt "operating ranges": "response factor range | [0.65, 1.15]"
            "parameters/a_response": number(0.65, 1.15),
            "parameters/b_response": number(0.65, 1.15),
            "parameters/c_response": number(0.65, 1.15),
            # prompt "operating ranges": "request domains / depth | [30, 35]"
            "request/depth": number_in(30, 35),  # discrete (MOT-M07-022-2)
            # prompt "operating ranges": "request domains / first | [240, 255]"
            "request/first": number_in(240, 255),  # discrete (MOT-M07-022-2)
            # prompt "operating ranges": "request domains / reach | [70, 80]"
            "request/reach": number_in(70, 80),  # discrete (MOT-M07-022-2)
            # prompt "operating ranges": "request domains / second | [560, 580]"
            "request/second": number_in(560, 580),  # discrete (MOT-M07-022-2)
        },
        consistency=_M_KEPT,
        derive=_M_KEPT_DERIVE,
    ),
    # ---------------------------------------------------------------- MOT-M11
    # start_ms and past_module_count: kept fixed (study convention, see _M_KEPT above).
    "MOT-M11": TaskRanges(
        rules={
            **_M_KEPT_RULES,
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
            "request/depth1": number_in(35, 45),  # discrete (MOT-M11-022-2)
            # prompt "operating ranges": "request domains / depth2 | [60, 70]"
            "request/depth2": number_in(60, 70),  # discrete (MOT-M11-022-2)
            # prompt "operating ranges": "request domains / first | [90, 105]"
            "request/first": number_in(90, 105),  # discrete (MOT-M11-022-2)
            # prompt "operating ranges": "request domains / second | [160, 180]"
            "request/second": number_in(160, 180),  # discrete (MOT-M11-022-2)
        },
        consistency=_M_KEPT,
        derive=_M_KEPT_DERIVE,
    ),
    # ---------------------------------------------------------------- MOT-M13
    # start_ms and past_module_count: kept fixed (study convention, see _M_KEPT above).
    "MOT-M13": TaskRanges(
        rules={
            **_M_KEPT_RULES,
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
            "request/angle": number_in(20, 25),  # discrete (MOT-M13-024-2)
            # prompt "operating ranges": "request domains / receive | [40, 50]"
            "request/receive": number_in(40, 50),  # discrete (MOT-M13-024-2)
            # prompt "operating ranges": "request domains / target | [290, 300]"
            "request/target": number_in(290, 300),  # discrete (MOT-M13-024-2)
        },
        consistency=_M_KEPT,
        derive=_M_KEPT_DERIVE,
    ),
    # ---------------------------------------------------------------- MOT-M16
    # start_ms and past_module_count: kept fixed (study convention, see _M_KEPT above).
    # Prompt: "D95 completion count including past, and initial D95>0 is not this
    # completion"; no range is given.
    "MOT-M16": TaskRanges(
        rules={
            **_M_KEPT_RULES,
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
            "request/depth": number_in(70, 80),  # discrete (MOT-M16-022-2)
            # prompt "operating ranges": "request domains / target | [200, 210]"
            "request/target": number_in(200, 210),  # discrete (MOT-M16-022-2)
        },
        consistency=_M_KEPT,
        derive=_M_KEPT_DERIVE,
    ),
    # ---------------------------------------------------------------- MOT-M19
    # start_ms and past_module_count: kept fixed (study convention, see _M_KEPT above).
    "MOT-M19": TaskRanges(
        rules={
            **_M_KEPT_RULES,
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
            "request/first": number_in(180, 195),  # discrete (MOT-M19-025-2)
            # prompt "operating ranges": "request domains / lane | [40, 100]"
            # prompt: "the base has two grooves Z=40 and 100", so a set, not an interval
            "request/lane": number_in(40, 100),
            # prompt "operating ranges": "request domains / second | [400, 420]"
            "request/second": number_in(400, 420),  # discrete (MOT-M19-025-2)
        },
        consistency=_M_KEPT,
        derive=_M_KEPT_DERIVE,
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

MOTION_UNRESOLVED: dict[str, list[str]] = {}
