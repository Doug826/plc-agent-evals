"""Published ranges for the material (MAT) dev tasks, from each task's public prompt.

Every bound cites its line in evaluator/tasks/material/<tier>/<TASK>/st-generation.user.md
(public_spec.json says the same). Bounds were never set from official condition values.
Units are converted to the condition file's units where they differ (noted inline).

A field that varies between official conditions but has no stated range is kept
fixed (decision of 10 Dec; the PLCWorld authors' ranges file of 15 Dec lists these as
"review" fields, keep fixed): at the task's own default, as a FixedAtDefault rule or a
derive hook. Where the task has no default for it, the field is left out of the rules
and listed in MATERIAL_UNRESOLVED (and the "UNRESOLVED" comment of its entry), so the
guard fails closed on that task until Doug decides.

Many fields are absent from some official conditions (the task's default applies).
The agent always sets them explicitly; the range is the prompt's either way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sim.range_rules import (
    FixedAtDefault,
    TaskRanges,
    add_start_pulse,
    checked_by_consistency,
    each,
    number,
    number_in,
    numbers_reordered,
    one_of,
    permutation_of,
    request_stimulus,
    start_scan_kept_at,
    words,
)

BOOL = one_of(True, False)

# MAT-H01's default cut depth table (its calibration.json), in m per token and hole.
_MAT_H01_CUT_DEPTHS = {
    "1": [0.006, 0.006],
    "2": [0.0055, 0.006],
    "3": [0.006, 0.0065],
    "4": [0.006, 0.006],
}

# ---------- consistency checks ----------

# MAT-E02 / MAT-E08: "D10 | One product; D10=1", so the whole stimulus is fixed: the
# Start pulse and parameters/start_scan (metadata only) are kept at the task's own
# default Start scan, 3 (as MAT-E01). MAT-E03 sets its request word, same Start.
_one_product_start, _one_product_stimulus = start_scan_kept_at(3, request={"D10": 1})
_e03_start, _e03_stimulus = start_scan_kept_at(3)


def _mat_h02_first_before_second(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "First/second arrival is within the public execution condition range 0-35 s."
    # The first arrival of an order cannot come after its second.
    for name in ("orders_a", "orders_b"):
        orders = scenario["parameters"].get(name)  # optional in official conditions
        if orders is None:
            continue
        first, second = orders
        if first > second:
            return f"parameters/{name}: the first arrival must not be after the second"
    return None


def _mat_m05_two_of_each(request: Any) -> str | None:
    # prompt: "D10=4; D11-D14 are requested layer kinds, 0=A and 1=B, with two of each."
    layers = [request[k] for k in ("D11", "D12", "D13", "D14")]
    if sorted(layers) != [0, 0, 1, 1] or any(isinstance(v, bool) for v in layers):
        return "D11-D14 must be layer kinds 0=A and 1=B, with two of each"
    return None


_MAT_M05_WORDS = words(
    D10=one_of(4),  # prompt: "D10=4"
    D11=one_of(0, 1),
    D12=one_of(0, 1),
    D13=one_of(0, 1),
    D14=one_of(0, 1),
)


def _mat_m05_request(value: Any) -> str | None:
    return _MAT_M05_WORDS(value) or _mat_m05_two_of_each(value)


setattr(_mat_m05_request, "registers", getattr(_MAT_M05_WORDS, "registers"))  # noqa: B009, B010


def _mat_m15_one_disturbance(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "The environment may return the first fully passed product or retreat a
    # partial entry; this external motion continues with feed OFF and occurs at most once."
    parameters = scenario["parameters"]
    if parameters.get("return_one") is True and parameters.get("partial_entry") is True:
        return (
            "return_one and partial_entry cannot both be true: the disturbance occurs at most once"
        )
    return None


def _mat_h09_stock(scenario: Mapping[str, Any]) -> str | None:
    # prompt: "Initial liquid stock is 540 mL", so all six goals together must fit.
    goals = scenario["parameters"].get("goals")  # optional in official conditions
    if goals is not None and sum(goals) > 540:
        return "parameters/goals must add up to at most the 540 mL initial stock"
    return None


MATERIAL: dict[str, TaskRanges] = {
    # ---------------------------------------------------------------- MAT-E02
    # Start time: the prompt gives none (only "The evaluation window lasts 1600 scans"
    # and "Complete by scan 1550"); authors' review field, kept fixed (see MAT-E01).
    "MAT-E02": TaskRanges(
        rules={
            # prompt: "The opening/release response is 0.10-0.20 s."
            "parameters/grip_seconds": number(0.10, 0.20),
            "parameters/start_scan": checked_by_consistency,  # metadata, kept fixed
            # prompt: "D10 | One product; D10=1." (io.D10) Fixed, with the Start pulse.
            "stimulus": checked_by_consistency,
        },
        consistency=_one_product_start,
        derive=_one_product_stimulus,
    ),
    # ---------------------------------------------------------------- MAT-E03
    # Start time kept fixed as MAT-E02 (no start time in the prompt).
    "MAT-E03": TaskRanges(
        rules={
            # prompt: "The three release responses are 0.08-0.22 s."
            "parameters/parent_parameters/grip_seconds": number(0.08, 0.22),
            "parameters/start_scan": checked_by_consistency,  # metadata, kept fixed
            # prompt: "D10 | Selection bit mask, bits 0-2; nonempty subset of P1/P2/P3."
            # Bits 0-2, nonempty: 1 to 7 (MAT-E03-004-1). Agent sets
            # [{"scan": 0, "set": {"D10": n}}]; derive adds the fixed Start pulse.
            "stimulus": request_stimulus(words(D10=number(1, 7, integer=True)), start=3),
        },
        consistency=_e03_start,
        derive=_e03_stimulus,
    ),
    # ---------------------------------------------------------------- MAT-E04
    "MAT-E04": TaskRanges(
        rules={
            # prompt: "With rearming, Ready and Offer true, the receiver registers this
            # transaction and raises Ack after 0.25-0.60 s."
            "parameters/parent_parameters/accept_seconds": number(0.25, 0.60),
            # prompt: "Ready becomes true no later than 2.0 s after Start." Only the
            # maximum is stated (the authors' file, MAT-E04-005-1, gives no minimum);
            # 0 is the earliest "after Start" can be, not a stated bound.
            "parameters/parent_parameters/ready_seconds": number(0, 2.0),
            # prompt: "Offer OFF continuously for 0.12-1.5 s lowers Ack and rearms the
            # current transaction."
            "parameters/parent_parameters/reset_seconds": number(0.12, 1.5),
            # prompt: "Ack may initially be high from a previous transaction."
            "parameters/parent_parameters/stale_ack": BOOL,
        },
    ),
    # ---------------------------------------------------------------- MAT-E08
    # Kept fixed (no stated range):
    # - Start time: as MAT-E02.
    # - parameters/parent_parameters/partial_entry and return_one: not in the prompt's
    #   ranges (unlisted in the authors' file, so kept fixed); the prompt says "There is
    #   no extra supply, return motion or separate receiving conveyor." Both stay at
    #   the task's default, off; an explicit false is the same condition.
    "MAT-E08": TaskRanges(
        rules={
            # prompt: "feed ON moves forward at 300-500 mm/s"; condition file uses m/s.
            "parameters/parent_parameters/belt_speed": number(0.3, 0.5),
            "parameters/parent_parameters/partial_entry": FixedAtDefault(False),
            "parameters/parent_parameters/return_one": FixedAtDefault(False),
            "parameters/start_scan": checked_by_consistency,  # metadata, kept fixed
            # prompt: "D10 | One product; D10=1; no quantity selection." Fixed.
            "stimulus": checked_by_consistency,
        },
        consistency=_one_product_start,
        derive=_one_product_stimulus,
    ),
    # ---------------------------------------------------------------- MAT-E10
    "MAT-E10": TaskRanges(
        rules={
            # prompt: "From Start, an external take-off consumes 40-70 mm/s for 4.0 s."
            "parameters/draw_mm_s": number(40, 70),
            # prompt: "Initial inventory is 250, 310 or 620 mm."
            "parameters/initial_buffer": number_in(250, 310, 620),
            # prompt: "unwind ON supplies 80-220 mm/s; OFF stops."
            "parameters/unwind_mm_s": number(80, 220),
        },
    ),
    # ---------------------------------------------------------------- MAT-H01
    # STUDY CONVENTION (not in the public spec): the prompt states no ranges for this
    # task. The PLCWorld authors (email of 21 Dec 2026) suggested the discrete values
    # below for a_release_s and exit_ready_s (all 30 combinations passed their
    # reference program with everything else at its default) and asked that
    # probe_speed and cut_depths stay fixed. The feed speeds stay fixed too ("the
    # other parameters held at their defaults"). Everything else runs at the task's
    # default; an official condition that writes a kept field out at its default
    # (calibration.json: feed speeds 0.16 and 0.2 m/s, probe 0.18 m/s, the cut depth
    # table below) is still accepted.
    "MAT-H01": TaskRanges(
        rules={
            "parameters/a_feed_speed": FixedAtDefault(0.16),
            "parameters/a_release_s": number_in(0, 1, 2, 3, 4, 5),
            "parameters/b_feed_speed": FixedAtDefault(0.2),
            "parameters/cut_depths/1": FixedAtDefault(_MAT_H01_CUT_DEPTHS["1"]),
            "parameters/cut_depths/2": FixedAtDefault(_MAT_H01_CUT_DEPTHS["2"]),
            "parameters/cut_depths/3": FixedAtDefault(_MAT_H01_CUT_DEPTHS["3"]),
            "parameters/cut_depths/4": FixedAtDefault(_MAT_H01_CUT_DEPTHS["4"]),
            "parameters/exit_ready_s": number_in(0, 10, 30, 60, 85),
            "parameters/probe_speed": FixedAtDefault(0.18),
        },
    ),
    # ---------------------------------------------------------------- MAT-H02
    # Kept fixed at the task's default: parameters/box_arrivals. Prompt: "box_feed level
    # supplies the next arriving box to the workstation at X=2.25"; no arrival times
    # are given (authors' review field).
    # Note: exit_a/exit_b are read as the kit exits ("After an external acquisition
    # delay of 1-9 s, received turns on") and box_exit_delay as "Exit delay 1-18 s".
    "MAT-H02": TaskRanges(
        rules={
            # prompt: "Supply FIFO arrival interval 0.7-2 s."
            "parameters/arrival_pitch": number(0.7, 2),
            "parameters/box_arrivals": FixedAtDefault(),
            # prompt: "Exit delay 1-18 s." (box exit; see note above)
            "parameters/box_exit_delay": number(1, 18),
            # prompt: "Dock rising edge+target for position selection, speed 0.30-0.55 m/s."
            "parameters/cart_speed": number(0.30, 0.55),
            # prompt: "close_a/b rising edge requests local coupling work ... (1.2-5 s)."
            "parameters/close_a": number(1.2, 5),
            "parameters/close_b": number(1.2, 5),
            # prompt: "After an external acquisition delay of 1-9 s, received turns on"
            "parameters/exit_a": number(1, 9),
            "parameters/exit_b": number(1, 9),
            # prompt: "First/second arrival is within the public execution condition
            # range 0-35 s." [first, second] in s.
            "parameters/orders_a": each(number(0, 35), length=2),
            "parameters/orders_b": each(number(0, 35), length=2),
            # prompt: "The shared head axis speed is 0.35-0.7 m/s." (packing head)
            "parameters/packing_speed": number(0.35, 0.7),
            # prompt: "Transfer speed is 0.30-0.55 m/s"
            "parameters/transfer_speed": number(0.30, 0.55),
        },
        consistency=_mat_h02_first_before_second,
    ),
    # ---------------------------------------------------------------- MAT-H05
    # Kept fixed at the task's default: parameters/insert_arrivals. Prompt says only
    # "Main body/insert supply is at different individual slots·arrival times."; no
    # times given (authors' review field).
    "MAT-H05": TaskRanges(
        rules={
            # prompt: "External .5-5 s·ack_exit."
            "parameters/exit_delay": number(0.5, 5),
            # prompt: "turn rising edge performs 90° shared rotation (.5-1 rad/s)."
            "parameters/index_speed": number(0.5, 1),
            # prompt: "The provided axis response is 0.25-0.55 m/s." (insert head and
            # repair heads are both provided axes)
            "parameters/insert_speed": number(0.25, 0.55),
            "parameters/rework_speed": number(0.25, 0.55),
            # prompt: "requests a local inspection 1.5-5 s"
            "parameters/inspect_s": number(1.5, 5),
            "parameters/insert_arrivals": FixedAtDefault(),
            # prompt: "The initial insertion of main body 2/5 (public permutation 1/4)";
            # the authors' file allows exactly [2, 5] or [1, 4] (MAT-H05-029-1).
            "parameters/rejects": number_in([2, 5], [1, 4]),
            # prompt: "leaving a seating gap of 8 or 12 mm"; condition file uses m.
            "parameters/seat_gap": number_in(0.008, 0.012),
        },
    ),
    # ---------------------------------------------------------------- MAT-H06
    # Kept fixed at the task's default: parameters/splice_axis_speed. The prompt gives
    # no speed for the spare carriage / splice axes ("spare_advance level moves the
    # spare carriage to Z=-1.35->0 m"); authors' review field.
    "MAT-H06": TaskRanges(
        rules={
            # prompt: "A total of 5 supply batches ... arrive at 0/3/6/9/12 or
            # 0/35/65/95/130 s."
            "parameters/batch_arrivals": number_in([0, 3, 6, 9, 12], [0, 35, 65, 95, 130]),
            # prompt: "Receive one position/0.5-4 s delay"
            "parameters/exit_delay": number(0.5, 4),
            # prompt: "supply at feed level of 80-120 mm/s"; condition file uses m/s.
            "parameters/feed_speed": number(0.08, 0.12),
            # prompt: "A=[600,1000,800] mm, B=[900,700,1100] mm orders ... The length
            # permutation execution condition is also public."
            "parameters/orders/a": permutation_of([600, 1000, 800]),
            "parameters/orders/b": permutation_of([900, 700, 1100]),
            # prompt: "Pull 100-160 mm/s"; condition file uses m/s.
            "parameters/pull_speed": number(0.10, 0.16),
            # prompt: "spare_available is the arrival of the spare reel (0-45 s)."
            "parameters/spare_arrival": number(0, 45),
            "parameters/splice_axis_speed": FixedAtDefault(),
        },
    ),
    # ---------------------------------------------------------------- MAT-H07
    # Kept fixed at the task's default: parameters/core_arrivals. Prompt says "All three
    # cores are physically present at their supply positions from the start" and "The
    # cores start at Z=1.0/1.18/1.36 m"; no arrival times are given (authors' review
    # field).
    "MAT-H07": TaskRanges(
        rules={
            # prompt: "Each leading-end request t=0/1.5 s (delay 5 s)". Read as B at
            # 1.5 s, or 5 s when delayed (Doug to check this reading).
            "parameters/b_arrival": number_in(1.5, 5),
            # prompt: "core_feed speed is 120..300 mm/s"; condition file uses m/s.
            "parameters/core_arrivals": FixedAtDefault(),
            "parameters/core_speed": number(0.12, 0.3),
            # prompt: "External acceptance preparation is 0.5/5/38 seconds"
            "parameters/exit_delay": number_in(0.5, 5, 38),
            # prompt: "The three roll targets are 800/1000/700 mm, with the published
            # permutations."; condition file uses m. The prompt lists no permutations;
            # the PLCWorld authors confirmed (21 Dec 2026) that any order of 0.7, 0.8
            # and 1.0 m is allowed, each length exactly once (all six passed their
            # reference program).
            "parameters/lengths": numbers_reordered([0.8, 1.0, 0.7]),
            # prompt: "origin_b=200 (or 150) mm"; condition file uses m.
            "parameters/origin_b": number_in(0.2, 0.15),
            # prompt: "tape head movement is 200..500 mm/s"; condition file uses m/s.
            "parameters/tape_speed": number(0.2, 0.5),
            # prompt: "after hold_a/b release wind level 70-100 mm/s"; m/s in the file.
            "parameters/wind_speed": number(0.07, 0.10),
        },
    ),
    # ---------------------------------------------------------------- MAT-H09
    "MAT-H09": TaskRanges(
        rules={
            # prompt: "Each line's 3 containers descend to the queue in front of the
            # stopper at the published arrival time (0-20 s)"
            "parameters/arrivals/a": each(number(0, 20), length=3),
            "parameters/arrivals/b": each(number(0, 20), length=3),
            # prompt: "Head movement1.0 m/s, capping1.6-3.5 s."
            "parameters/cap_s": number(1.6, 3.5),
            # prompt: "The external party takes one at a time after the exit arrival 2-14 s."
            "parameters/exit_cycle": number(2, 14),
            # prompt: "Each of the left and right independent pumps 10-16 mL/s"
            "parameters/flow": number(10, 16),
            # prompt: "Each container goal 60-95 mL"; 6 containers (3 per line).
            "parameters/goals": each(number(60, 95), length=6),
            # prompt: "Supply hose transfer delay1-1.8 s"
            "parameters/hose_seconds": number(1, 1.8),
        },
        consistency=_mat_h09_stock,
    ),
    # ---------------------------------------------------------------- MAT-M01
    "MAT-M01": TaskRanges(
        rules={
            # prompt: "Grip response is 0.12-0.25 s; receiver response is 0.18-0.32 s."
            "parameters/grip_seconds": number(0.12, 0.25),
            "parameters/receiver_seconds": number(0.18, 0.32),
            # prompt: "Initial buffer 100-850 mm."
            "parameters/initial_buffer_mm": number(100, 850),
            # prompt: "Unwind speed is 80-220 mm/s."
            "parameters/unwind_mm_s": number(80, 220),
            # prompt: "D10 is 200-400 mm." (D10 is INT). Agent sets the request words;
            # derive adds the Start pulse at scan 3. The prompt does not state that
            # scan: it is the fixed value every official condition shares (like any
            # fixed field), not a range, and the messages never name it.
            "stimulus": request_stimulus(words(D10=number(200, 400, integer=True)), start=3),
        },
        derive=add_start_pulse(3),
    ),
    # ---------------------------------------------------------------- MAT-M04
    "MAT-M04": TaskRanges(
        rules={
            # prompt: "D20 is the class ...: 0 accept, 1 reject." and "Either class
            # combination is allowed." Two items ("D10=2").
            "parameters/classes": each(one_of(0, 1), length=2),
            # prompt: "Automatic source and receiver belts move 0.12-0.18 m/s."
            "parameters/external_belt_m_s": number(0.12, 0.18),
            # prompt: "Grip closure 0.12-0.24 s, opening 0.10-0.18 s."
            "parameters/grip_seconds": number(0.12, 0.24),
            "parameters/release_seconds": number(0.10, 0.18),
        },
    ),
    # ---------------------------------------------------------------- MAT-M05
    "MAT-M05": TaskRanges(
        rules={
            # prompt: "Grip ON holds and OFF releases, response 0.12-0.24/0.10-0.18 s."
            "parameters/grip_seconds": number(0.12, 0.24),
            "parameters/release_seconds": number(0.10, 0.18),
            # prompt: "deck speed 15-25 mm/s"; condition file uses m/s.
            "parameters/table_m_s": number(0.015, 0.025),
            # prompt: "D10=4; D11-D14 are requested layer kinds, 0=A and 1=B, with two
            # of each." Agent sets the request words; derive adds the Start pulse
            # (scan 3, shared by every official condition; see MAT-M01).
            "stimulus": request_stimulus(_mat_m05_request, start=3),
        },
        derive=add_start_pulse(3),
    ),
    # ---------------------------------------------------------------- MAT-M06
    "MAT-M06": TaskRanges(
        rules={
            # prompt: "Flow 20-45 mL/s."
            "parameters/flow_ml_s": number(20, 45),
            # prompt: "Vessel empty, source tank 1000 mL, initial line filling 0-20 mL."
            "parameters/initial_line_ml": number(0, 20),
            # prompt: "Nozzle stroke 400 mm, speed 0.25-0.4 m/s."
            "parameters/lift_m_s": number(0.25, 0.4),
            # prompt: "Valve ON opens/OFF closes in 0.12-0.22 s"
            "parameters/valve_seconds": number(0.12, 0.22),
            # prompt: "D10=80-140 mL" (D10 is INT). Derive adds the Start pulse
            # (scan 3, shared by every official condition; see MAT-M01).
            "stimulus": request_stimulus(words(D10=number(80, 140, integer=True)), start=3),
        },
        derive=add_start_pulse(3),
    ),
    # ---------------------------------------------------------------- MAT-M12
    "MAT-M12": TaskRanges(
        rules={
            # prompt: "Product vacuum and scrap vacuum acquire ... after 0.10-0.20 s and
            # 0.10-0.30 s respectively."
            "parameters/grip_seconds": number(0.10, 0.20),
            "parameters/scrap_grip_seconds": number(0.10, 0.30),
            # prompt: "Product axis speed 0.35-0.5 m/s, scrap axis speed 0.30-0.4 m/s."
            "parameters/travel_speed": number(0.35, 0.5),
            "parameters/scrap_speed": number(0.30, 0.4),
        },
    ),
    # ---------------------------------------------------------------- MAT-M15
    # STUDY CONVENTION (not in the public spec): the Start pulse scan varies between
    # official conditions and the prompt gives no start time (only "The evaluation
    # window lasts 7000 scans"). The PLCWorld authors (email of 21 Dec 2026)
    # suggested X10 high at scan 5 and low at scan 6 (their reference passed all
    # eight runs over four Start timings and both batch sizes), so Start is fixed at
    # scan 5. The request word D10 is stated: "Requested count is 2 or 3".
    "MAT-M15": TaskRanges(
        rules={
            "stimulus": request_stimulus(words(D10=one_of(2, 3)), start=5),
            # prompt: "feed ON admits and advances one product at a time at 300-500
            # mm/s"; condition file uses m/s.
            "parameters/belt_speed": number(0.3, 0.5),
            # prompt: "dispatch ON translates the tray ... at 200-300 mm/s"; m/s in file.
            "parameters/dispatch_speed": number(0.2, 0.3),
            # prompt: "The environment may return the first fully passed product or
            # retreat a partial entry; ... occurs at most once."
            "parameters/partial_entry": BOOL,
            "parameters/return_one": BOOL,
        },
        consistency=_mat_m15_one_disturbance,
        derive=add_start_pulse(5),
    ),
    # ---------------------------------------------------------------- MAT-M17
    "MAT-M17": TaskRanges(
        rules={
            # prompt: "line may contain 0-20 mL of previous material ID1"
            "parameters/initial_old": number(0, 20),
            # prompt: "Branch ON routes target, OFF routes waste; response 0.15-0.25 s."
            "parameters/valve_seconds": number(0.15, 0.25),
        },
    ),
    # ---------------------------------------------------------------- MAT-M18
    "MAT-M18": TaskRanges(
        rules={
            # prompt: "With blade_down ON/OFF, the blade descends/ascends, full stroke
            # 0.30-0.65 s."
            "parameters/blade_s": number(0.30, 0.65),
            # prompt: "feed_grip/stock_clamp ON means closed ... full response is 0.20-0.35 s."
            "parameters/clamp_s": number(0.20, 0.35),
            # prompt: "the feed carriage moves to the target D200 (100-460 mm) at
            # 120-240 mm/s"
            "parameters/feed_mm_s": number(120, 240),
            # prompt: "pad_down ON moves to contact surface ... at 0.20-0.30 m/s."
            "parameters/lift_m_s": number(0.20, 0.30),
            # prompt: "transfer one tape segment of length D0 (300-440 mm)" and "Length
            # units are rounded integer mm."
            "parameters/requested_mm": number(300, 440, integer=True),
            # prompt: "the leading edge retracts at 40-60 mm/s"
            "parameters/rollback_mm_s": number(40, 60),
            # prompt: "pad_out ON moves to receive x=920 mm ... at 0.35-0.65 m/s."
            "parameters/travel_m_s": number(0.35, 0.65),
            # prompt: "vacuum ON forms actual retention after 0.25-0.50 s"
            "parameters/vacuum_s": number(0.25, 0.50),
        },
    ),
}

MATERIAL_UNRESOLVED: dict[str, list[str]] = {}
