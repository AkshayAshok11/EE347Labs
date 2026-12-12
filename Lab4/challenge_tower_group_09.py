"""EE 347 Lab 4, Challenge 2 (Group 9): Coordinated Tower Manipulation with the mechArm 270.

Task (lab document, Challenge 2)
--------------------------------
* Deconstruct a 5-block tower, alternating robot and team member ("second robot"), robot first.
  The robot removes 3 blocks, the team member 2. Done when no block remains at the original spot.
* Rebuild the 5-block tower at a DIFFERENT location, block edges aligned, alternating the same way:
  the robot places 3 blocks, the team member 2.
* Inverse kinematics only (no drag-taught poses are used). The robot moves on its own: the team
  member's turns are timed waits with the arm parked at the neutral pose. Returns home at the end.

Sequence (levels counted from the table: L1 = bottom ... L5 = top)
------------------------------------------------------------------
  Deconstruction at tower A          Reconstruction at tower B (same block order as the original)
    1. ROBOT  takes L5 -> slot S1      6. ROBOT  places L1 (from S3)
    2. HUMAN  takes L4                 7. HUMAN  places L2 (the block they took second)
    3. ROBOT  takes L3 -> slot S2      8. ROBOT  places L3 (from S2)
    4. HUMAN  takes L2                 9. HUMAN  places L4 (the block they took first)
    5. ROBOT  takes L1 -> slot S3     10. ROBOT  places L5 (from S1)

Layout (top view, robot base at the bottom; mm from the point under J1, +x forward, +y left)
------------------------------------------------------------------------------------------
    tower B (rebuild)   r=225 at +20 deg          tower A (original)  r=225 at -20 deg
                                                         staging slots S1 S2 S3 at r=215,
                                 [robot]                 -55 / -75 / -95 deg (robot's right)
  The team member works from the far side (beyond the towers).
  Set tower A up square to the line from the base centre (faces radial / tangential), on its tape.

Grip: from the SIDE
-------------------
The fingers close on the two side faces that face along the tower's tangential direction (the
top and bottom faces touch other blocks, so they cannot be gripped). Levels 2-5 are gripped with
the gripper horizontal, pointing straight out from the base: a vertical gripper cannot reach the
upper levels (tower is 190.5 mm tall). At table height (L1, the staging slots) a horizontal gripper
would hit the table / cannot be reached, so the same side grip is used tilted LOW_TILT_DEG down.
Every grip / release point is approached in a straight line along the gripper axis from
APPROACH_MM back, after a feedback check at that point (the jaws clear the cube by ~1 mm).

Motion (learned in Challenge 1, see Lab4/HANDOFF.md)
------------------------------------------------
* Moves near blocks are streamed as small IK-solved Cartesian steps (straight lines, and an arc
  around the base for carrying); one long send_angles makes a curved path.
* Feedback uses the jaw position from the measured joint angles (FK matches the robot to ~0.1 mm),
  keeps the best nudge and stops if a nudge makes it worse (servo play overshoots). Checked at
  each approach point and ABOVE_MM over each release point (capped nudges).
* Grip check: if the arm stops short of / beside the grip point with the fingers still open, a
  finger hit the cube; it backs out without gripping and retries the step once, else stops.
* The correction fades out on moves that end at a planned point at the edge of reach.

Usage (needs mecharm_INVK_advanced_group_09.py in the same folder)
-----
    python3 challenge_tower_group_09.py --dry-run          # plan + every path checked, no robot
    python3 challenge_tower_group_09.py --auto             # demo: no input, timed human turns
    python3 challenge_tower_group_09.py --step             # practice: Enter after each human turn
    python3 challenge_tower_group_09.py --auto --human-delay 10 --start 6   # resume at step 6
Run it detached over SSH so a dropped connection cannot kill it:
    (echo | setsid nohup python3 -u challenge_tower_group_09.py --auto > tower_run.log 2>&1 &)
"""

import argparse
import csv
import math
import time

import numpy as np

import mecharm_INVK_advanced_group_09 as lab3
from mecharm_INVK_advanced_group_09 import forward_kinematics, residuals, solve_waypoint, transf_to_pose, wrap_angles

# ============================================================================
# LAYOUT  (mm, base frame: origin on the table under J1, +x away from the robot, z up)
# ============================================================================
BLOCK = 38.1                    # block edge (1.5 in)
LEVELS = 5
TOWER_A = (225.0, -20.0)        # original tower: (radius mm, azimuth deg)
TOWER_B = (225.0, 20.0)         # rebuilt tower
STAGING = [(215.0, -55.0), (215.0, -75.0), (215.0, -95.0)]   # S1, S2, S3: robot's removed blocks

# ============================================================================
# GRIP / APPROACH
# ============================================================================
TCP_OFFSET_MM = 60.0            # flange -> jaw centre (Challenge 1 value)
JAW_AXIS = "x"                  # tool axis the jaws open along (verified in Challenge 1)
SIDE_MIN_Z = 50.0               # jaw heights from here up are gripped horizontally
LOW_TILT_DEG = 50.0             # below SIDE_MIN_Z: side grip tilted this far from vertical (90 = horizontal)
LOW_GRIP_RAISE_MM = 5.0         # tilted low grips hold the cube this much above its centre (table clearance)
APPROACH_MM = 45.0              # straight approach / retreat along the gripper axis
LIFT_MM = 15.0                  # lift a removed block this much before backing out
ABOVE_MM = 12.0                 # placing: come in this much above the release point, then lower
PLACE_CLEARANCE_MM = 5.0        # release with the block's bottom this far above its support
ABOVE_MAX_NUDGE_MM = 4.0        # the check above the release point may move at most this much
GRIP_CHECK_MM = 4.0             # jaws this far short of / beside the grip point: a finger hit the cube
CARRY_LIFT_MM = 20.0            # extra height in the middle of a carry arc

# ============================================================================
# ROBOT / MOTION  (Challenge 1 values)
# ============================================================================
KNOWN_GRIPPER = (0, 1)          # (open_flag, close_flag)
SPEED_PCT = 35
STREAM_SPEED_PCT = 50
STEP_MM = 8.0
STEP_DEG = 5.0
LINEAR_SPEED_MM_S = 50.0
SMOOTH_STREAMING = True
MAX_STEP_JOINT_DEG = 15.0
MOVE_TIME_S = 2.5
GRIPPER_WAIT_S = 1.0
ADJUST_TOL_MM = 1.0
ADJUST_ITERS = 3
ADJUST_GAIN = 0.7
MAX_CORRECTION_MM = 12.0
HUMAN_TURN_S = 8.0              # default time the team member gets for each turn (--human-delay)
LOG_FILE = "tower_log.csv"
HOME_Q = np.zeros(6)

LOG_HEADER = (["step", "target_jaw_x", "target_jaw_y", "target_jaw_z", "yaw_deg", "tilt_deg",
               "corr_x", "corr_y", "corr_z"] + [f"cmd_j{i}" for i in range(1, 7)]
              + [f"meas_j{i}" for i in range(1, 7)] + ["meas_jaw_x", "meas_jaw_y", "meas_jaw_z", "jaw_err_mm"])

# (actor, action, level, slot index) in order; slot = staging slot used by the robot
SEQUENCE = [
    ("robot", "take", 5, 0), ("human", "take", 4, None), ("robot", "take", 3, 1),
    ("human", "take", 2, None), ("robot", "take", 1, 2),
    ("robot", "place", 1, 2), ("human", "place", 2, None), ("robot", "place", 3, 1),
    ("human", "place", 4, None), ("robot", "place", 5, 0),
]


# ============================================================================
# GEOMETRY AND POSES
# ============================================================================
def polar_xy(r, az_deg):
    a = np.deg2rad(az_deg)
    return np.array([r * np.cos(a), r * np.sin(a)])


def level_z(level):
    """Height of a block's centre at this tower level (L1 sits on the table)."""
    return (level - 0.5) * BLOCK


def grip_tilt(jaw_z):
    return 90.0 if jaw_z >= SIDE_MIN_Z else LOW_TILT_DEG


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def tool_rotation(psi, tilt_deg, azimuth):
    """Gripper pointing down with yaw psi, tipped OUTWARD by tilt_deg (90 = horizontal, pointing away)."""
    R = _rz(psi) @ _rz(np.pi) @ np.diag([1.0, -1.0, -1.0])
    if tilt_deg:
        k = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        a = np.deg2rad(tilt_deg)
        R = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ R
    return R


def flange_pose(jaw_xyz, psi, tilt_deg):
    jaw_xyz = np.asarray(jaw_xyz, dtype=float)
    R = tool_rotation(psi, tilt_deg, np.arctan2(jaw_xyz[1], jaw_xyz[0]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = jaw_xyz - TCP_OFFSET_MM * R[:, 2]
    return transf_to_pose(T)


def tool_axis(key):
    """Unit vector from the flange toward the jaws for a key pose."""
    return tool_rotation(key["psi"], key["tilt"], np.arctan2(key["jaw"][1], key["jaw"][0]))[:, 2]


def jaw_point(q_rad):
    T = forward_kinematics(q_rad)
    return T[:3, 3] + TCP_OFFSET_MM * T[:3, 2]


def choose_psi(azimuth, ref_psi=None):
    """Yaw that opens the jaws TANGENTIALLY (across the radius), i.e. onto the cube's side faces.
    Of the two equivalent yaws, prefer the one closest to ref_psi (least wrist turn)."""
    base = azimuth + np.pi / 2 - (0.0 if JAW_AXIS == "x" else np.pi / 2)

    def cost(p):
        primary = abs(float(wrap_angles(p - ref_psi))) if ref_psi is not None else 0.0
        return round(primary, 3), abs(float(wrap_angles(p - azimuth)))

    return float(wrap_angles(min((base, base + np.pi), key=cost)))


def make_key(name, jaw, psi, tilt):
    return dict(name=name, step=name.split("_")[-1], jaw=np.asarray(jaw, dtype=float), psi=psi, tilt=tilt)


def shifted(key, name, offset):
    return make_key(name, key["jaw"] + offset, key["psi"], key["tilt"])


def take_keys(tag, xy, level, ref_psi=None):
    """Key poses to remove the top block at xy / level: pre (approach start), grip, lift, back."""
    z = level_z(level)
    tilt = grip_tilt(z)
    z += LOW_GRIP_RAISE_MM if tilt < 90 else 0.0
    psi = choose_psi(np.arctan2(xy[1], xy[0]), ref_psi)
    grip = make_key(f"{tag}_grip", (*xy, z), psi, tilt)
    axis = tool_axis(grip)
    lift = shifted(grip, f"{tag}_lift", np.array([0, 0, LIFT_MM]))
    return dict(pre=shifted(grip, f"{tag}_pre", -APPROACH_MM * axis), grip=grip, lift=lift,
                back=shifted(lift, f"{tag}_back", -APPROACH_MM * axis))


def place_keys(tag, xy, level, ref_psi=None):
    """Key poses to put a block on level `level` at xy: pre, above, release, back."""
    z = level_z(level) + PLACE_CLEARANCE_MM
    tilt = grip_tilt(z)
    z += LOW_GRIP_RAISE_MM if tilt < 90 else 0.0
    psi = choose_psi(np.arctan2(xy[1], xy[0]), ref_psi)
    release = make_key(f"{tag}_release", (*xy, z), psi, tilt)
    axis = tool_axis(release)
    above = shifted(release, f"{tag}_above", np.array([0, 0, ABOVE_MM]))
    return dict(pre=shifted(above, f"{tag}_pre", -APPROACH_MM * axis), above=above, release=release,
                back=shifted(release, f"{tag}_back", -APPROACH_MM * axis))


def robot_moves():
    """Plan every robot action: list of (step number, label, take keys, place keys)."""
    a_xy, b_xy = polar_xy(*TOWER_A), polar_xy(*TOWER_B)
    slots = [polar_xy(*s) for s in STAGING]
    moves = []
    for n, (actor, action, level, slot) in enumerate(SEQUENCE, start=1):
        if actor != "robot":
            continue
        if action == "take":         # tower A level -> staging slot (on the table)
            label = f"take L{level} from tower A -> slot S{slot + 1}"
            t = take_keys(f"s{n}_A{level}", a_xy, level)
            p = place_keys(f"s{n}_S{slot + 1}", slots[slot], 1, t["grip"]["psi"])
        else:                        # staging slot -> tower B level
            label = f"place L{level} on tower B (from slot S{slot + 1})"
            t = take_keys(f"s{n}_S{slot + 1}", slots[slot], 1)
            p = place_keys(f"s{n}_B{level}", b_xy, level, t["grip"]["psi"])
        moves.append((n, label, t, p))
    return moves


def check_layout():
    """Footprints must not overlap, and the human side must stay clear of the robot's slots."""
    spots = {"A": polar_xy(*TOWER_A), "B": polar_xy(*TOWER_B)}
    spots.update({f"S{i + 1}": polar_xy(*s) for i, s in enumerate(STAGING)})
    names = list(spots)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = float(np.linalg.norm(spots[a] - spots[b]))
            if d < BLOCK + 20.0:              # room for the open fingers between blocks
                raise ValueError(f"{a} and {b} are only {d:.0f} mm apart (centres)")
    if np.linalg.norm(spots["A"] - spots["B"]) < 2 * BLOCK:
        raise ValueError("tower B must be at a different location from tower A")
    return spots


# ============================================================================
# PATHS
# ============================================================================
def line_path(a, b):
    dist = float(np.linalg.norm(b["jaw"] - a["jaw"]))
    dpsi = float(wrap_angles(b["psi"] - a["psi"]))
    n = max(1, math.ceil(dist / STEP_MM), math.ceil(abs(np.degrees(dpsi)) / STEP_DEG),
            math.ceil(abs(b["tilt"] - a["tilt"]) / STEP_DEG))
    return [(a["jaw"] + s * (b["jaw"] - a["jaw"]), a["psi"] + s * dpsi, a["tilt"] + s * (b["tilt"] - a["tilt"]))
            for s in np.linspace(0, 1, n + 1)[1:]]


def carry_path(a, b):
    """Arc around J1: radius, azimuth, height, yaw and tilt change evenly, with a lift in the middle."""
    r0, r1 = np.hypot(*a["jaw"][:2]), np.hypot(*b["jaw"][:2])
    t0 = np.arctan2(a["jaw"][1], a["jaw"][0])
    dt = float(wrap_angles(np.arctan2(b["jaw"][1], b["jaw"][0]) - t0))
    z0, z1 = a["jaw"][2], b["jaw"][2]
    dpsi = float(wrap_angles(b["psi"] - a["psi"]))
    length = abs(r1 - r0) + 0.5 * (r0 + r1) * abs(dt) + abs(z1 - z0) + 2 * CARRY_LIFT_MM
    n = max(1, math.ceil(length / STEP_MM), math.ceil(abs(np.degrees(dpsi)) / STEP_DEG),
            math.ceil(abs(b["tilt"] - a["tilt"]) / STEP_DEG))
    pts = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        r, t = r0 + s * (r1 - r0), t0 + s * dt
        z = z0 + s * (z1 - z0) + CARRY_LIFT_MM * np.sin(np.pi * s)
        pts.append((np.array([r * np.cos(t), r * np.sin(t), z]), a["psi"] + s * dpsi,
                    a["tilt"] + s * (b["tilt"] - a["tilt"])))
    return pts


def solve_path(points, q_seed, corr_start, corr_end=None):
    corr_end = corr_start if corr_end is None else corr_end
    q, qs, n = np.asarray(q_seed, dtype=float), [], len(points)
    for i, (jaw, psi, tilt) in enumerate(points, start=1):
        corr = corr_start + (i / n) * (corr_end - corr_start)
        result = solve_waypoint(flange_pose(jaw + corr, psi, tilt), q)
        step = float(np.degrees(np.max(np.abs(result.x - q))))
        if step > MAX_STEP_JOINT_DEG:
            raise RuntimeError(f"joint jump of {step:.0f} deg at jaw {np.round(jaw, 1)}")
        q = result.x
        qs.append(q)
    return qs


def solve_key(key, q_seed, corr=np.zeros(3)):
    result = solve_waypoint(flange_pose(key["jaw"] + corr, key["psi"], key["tilt"]), q_seed)
    return result.x, residuals(result)


def plan_move(take, place, full=True):
    """Solve every key pose (and, if full, every streamed point) of one robot action, from neutral."""
    q, warn, pts = HOME_Q, [], 0
    order = [take["pre"], take["grip"], take["lift"], take["back"], place["pre"], place["above"],
             place["release"], place["back"]]
    for key in order:
        try:
            key["q"], _ = solve_key(key, q)
        except RuntimeError as exc:
            raise RuntimeError(f"{key['name']}: {exc}") from None
        q = key["q"]
    if full:
        segs = [(take["pre"], take["grip"], line_path), (take["grip"], take["lift"], line_path),
                (take["lift"], take["back"], line_path), (take["back"], place["pre"], carry_path),
                (place["pre"], place["above"], line_path), (place["above"], place["release"], line_path),
                (place["release"], place["back"], line_path)]
        for a, b, fn in segs:
            try:
                pts += len(solve_path(fn(a, b), a["q"], np.zeros(3)))
            except RuntimeError as exc:
                warn.append(f"{a['step']}->{b['step']}: {exc}")
    return pts, warn


# ============================================================================
# ROBOT EXECUTION
# ============================================================================
def measured_jaw(mc):
    angles, _ = lab3.read_state(mc)
    if angles is None:
        return None, None
    return jaw_point(np.radians(angles)), angles


def log_row(writer, mc, key, corr, q_cmd):
    jaw_meas, angles = measured_jaw(mc)
    if jaw_meas is None:
        jaw_meas, angles, err = np.full(3, np.nan), np.full(6, np.nan), float("nan")
    else:
        err = float(np.linalg.norm(jaw_meas - key["jaw"]))
    writer.writerow([key["name"], *np.round(key["jaw"], 2), round(float(np.degrees(key["psi"])), 1),
                     key["tilt"], *np.round(corr, 2), *np.round(np.degrees(q_cmd), 2), *np.round(angles, 2),
                     *np.round(jaw_meas, 2), round(err, 2)])
    print(f"   {key['step']}: jaws {np.round(jaw_meas, 1)} (target {np.round(key['jaw'], 1)}, off {err:.1f} mm)")


def single_move(mc, q, speed=None, min_wait=None):
    mc.send_angles(np.degrees(q).tolist(), speed or lab3.SPEED)
    lab3.wait_for_motion(mc, min_wait)


def stream(mc, qs):
    dt = STEP_MM / LINEAR_SPEED_MM_S
    if lab3.BLIND_MODE or not SMOOTH_STREAMING:
        for q in qs:
            single_move(mc, q, STREAM_SPEED_PCT, 0.2 if not lab3.BLIND_MODE else max(dt, 0.4))
        return
    for q in qs[:-1]:
        mc.send_angles(np.degrees(q).tolist(), STREAM_SPEED_PCT)
        time.sleep(dt)
    single_move(mc, qs[-1], STREAM_SPEED_PCT, dt + 0.2)


def move_path(mc, pts, q_from, corr_start, corr_end=None, target=None):
    """Stream a path with the correction; without it if unsolvable; else one move to the planned pose."""
    try:
        qs = solve_path(pts, q_from, corr_start, corr_end)
    except RuntimeError as exc:
        print(f"   WARNING: {exc}; using the planned path without correction")
        try:
            qs = solve_path(pts, q_from, np.zeros(3))
        except RuntimeError:
            print("   WARNING: planned path not solvable from here; one move to the planned pose")
            qs = [target["q"]]
    stream(mc, qs)
    return qs[-1]


def adjust_at(mc, key, q_cmd, corr0=np.zeros(3), max_nudge=None):
    """Nudge until the measured jaw centre is on target; keep the best; stop if a nudge makes it worse."""
    corr = np.asarray(corr0, dtype=float).copy()
    best = None
    for attempt in range(ADJUST_ITERS + 1):
        jaw_meas, _ = measured_jaw(mc)
        if jaw_meas is None:
            print("   no feedback: not adjusting")
            return corr, q_cmd
        err = key["jaw"] - jaw_meas
        size = float(np.linalg.norm(err))
        print(f"   {key['step']}: jaws off by {size:.1f} mm {np.round(-err, 1)}")
        if best is not None and size >= best[0]:
            print(f"   worse than {best[0]:.1f} mm: going back to the best position")
            single_move(mc, best[2], min_wait=0.5)
            return best[1], best[2]
        best = (size, corr.copy(), q_cmd)
        if size <= ADJUST_TOL_MM or attempt == ADJUST_ITERS or size > MAX_CORRECTION_MM:
            break
        new_corr = corr + ADJUST_GAIN * err
        if max_nudge is not None and np.linalg.norm(new_corr - corr0) > max_nudge:
            d = new_corr - corr0
            new_corr = corr0 + d * (max_nudge / np.linalg.norm(d))
        try:
            q_new, _ = solve_key(key, q_cmd, new_corr)
        except RuntimeError:
            break
        corr, q_cmd = new_corr, q_new
        single_move(mc, q_cmd, min_wait=0.5)
    return best[1], best[2]


def gripper(mc, flag):
    mc.set_gripper_state(flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)


class GripFailed(Exception):
    pass


def grip_ok(mc, key):
    """After the approach (fingers open around the cube): did the arm get there unobstructed?"""
    jaw_meas, _ = measured_jaw(mc)
    if jaw_meas is None:
        return True
    d = jaw_meas - key["jaw"]
    axis = tool_axis(key)
    along = float(d @ axis)                                  # negative = stopped short
    across = float(np.linalg.norm(d - along * axis))
    if along < -GRIP_CHECK_MM or across > GRIP_CHECK_MM:
        print(f"   GRIP CHECK FAILED: {-along:.1f} mm short, {across:.1f} mm to the side (a finger hit the cube?)")
        return False
    return True


def robot_action(mc, take, place, writer, open_flag, close_flag):
    """Neutral -> side approach -> grip -> lift -> back out -> carry -> side approach -> lower ->
    release -> back out -> neutral. Feedback check at both approach points."""
    q = take["pre"]["q"]
    single_move(mc, q)                                         # from neutral: nothing nearby
    c, q = adjust_at(mc, take["pre"], q)
    log_row(writer, mc, take["pre"], c, q)
    q = move_path(mc, line_path(take["pre"], take["grip"]), q, c, target=take["grip"])
    log_row(writer, mc, take["grip"], c, q)
    if not grip_ok(mc, take["grip"]):                         # back out without gripping
        move_path(mc, line_path(take["grip"], take["pre"]), q, c, np.zeros(3), target=take["pre"])
        lab3.go_home(mc, True)
        raise GripFailed(take["grip"]["name"])
    gripper(mc, close_flag)
    q = move_path(mc, line_path(take["grip"], take["lift"]), q, c, target=take["lift"])
    q = move_path(mc, line_path(take["lift"], take["back"]), q, c, np.zeros(3), target=take["back"])
    q = move_path(mc, carry_path(take["back"], place["pre"]), q, np.zeros(3), target=place["pre"])
    c, q = adjust_at(mc, place["pre"], q)
    log_row(writer, mc, place["pre"], c, q)
    q = move_path(mc, line_path(place["pre"], place["above"]), q, c, target=place["above"])
    c, q = adjust_at(mc, place["above"], q, c, ABOVE_MAX_NUDGE_MM)   # nothing beside the block yet
    q = move_path(mc, line_path(place["above"], place["release"]), q, c, target=place["release"])
    log_row(writer, mc, place["release"], c, q)
    gripper(mc, open_flag)
    move_path(mc, line_path(place["release"], place["back"]), q, c, np.zeros(3), target=place["back"])
    if not lab3.go_home(mc, True):
        print("   WARNING: neutral pose not confirmed")


def human_turn(n, action, level, args):
    if action == "take":
        what = f"REMOVE the top block (L{level}) from tower A and keep it on your side"
    else:
        what = f"PLACE your L{level} block on tower B, edges aligned with the block below"
    print(f"\n=== Step {n}: TEAM MEMBER's turn: {what} ===")
    if args.step:
        input("    Press Enter when done (practice mode). ")
    else:
        for left in range(int(round(args.human_delay)), 0, -1):
            print(f"    {left} s", flush=True)
            time.sleep(1)


def run_on_robot(args, moves):
    from pymycobot import MechArm270, PI_PORT, PI_BAUD

    mc = MechArm270(PI_PORT, PI_BAUD)
    time.sleep(1)
    mc.power_on()
    time.sleep(2)
    try:
        lab3.read_state(mc, tries=8)
    except RuntimeError as exc:
        raise SystemExit(f"Cannot read the robot: {exc}")
    lab3.go_home(mc, True)
    open_flag, close_flag = KNOWN_GRIPPER
    gripper(mc, open_flag)
    by_step = {n: (label, t, p) for n, label, t, p in moves}
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADER)
        try:
            for n, (actor, action, level, _) in enumerate(SEQUENCE, start=1):
                if n < args.start:
                    continue
                if n > args.stop:
                    break
                if actor == "human":
                    human_turn(n, action, level, args)
                    continue
                label, t, p = by_step[n]
                print(f"\n=== Step {n}: ROBOT: {label} ===")
                try:
                    robot_action(mc, t, p, writer, open_flag, close_flag)
                except GripFailed:
                    print("   Retrying this step once (square the block up if it was pushed).")
                    time.sleep(max(args.human_delay, 3.0))
                    try:
                        robot_action(mc, t, p, writer, open_flag, close_flag)
                    except GripFailed:
                        raise SystemExit(f"Step {n}: grip failed twice. Fix the block, then resume with "
                                         f"--start {n}.")
                f.flush()
        finally:
            print("\nReturning to the neutral pose...")
            lab3.go_home(mc, True)
    print(f"Done. Log saved to {LOG_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="plan and check every path; do not connect")
    parser.add_argument("--auto", action="store_true", help="no input at all (demo); human turns are timed")
    parser.add_argument("--step", action="store_true", help="practice: press Enter after each human turn")
    parser.add_argument("--human-delay", type=float, default=HUMAN_TURN_S, help="seconds per team-member turn")
    parser.add_argument("--start", type=int, default=1, help="start at this step (1-10)")
    parser.add_argument("--stop", type=int, default=10, help="stop after this step")
    args = parser.parse_args()

    lab3.SPEED, lab3.MOVE_TIME, lab3.GRIPPER_WAIT = SPEED_PCT, MOVE_TIME_S, GRIPPER_WAIT_S
    lab3.TCP_OFFSET_MM = TCP_OFFSET_MM
    spots = check_layout()
    print("Layout (x, y mm): " + ", ".join(f"{k} {np.round(v, 1)}" for k, v in spots.items()))
    moves = robot_moves()
    print(f"\n{'step':>4}  {'robot action':<44}{'grip tilt':>10}{'release tilt':>14}{'pts':>6}  notes")
    for n, label, t, p in moves:
        pts, warn = plan_move(t, p, full=args.dry_run)
        print(f"{n:>4}  {label:<44}{t['grip']['tilt']:>9.0f}d{p['release']['tilt']:>13.0f}d{pts:>6}  "
              f"{'; '.join(warn) or 'ok'}")
    print("\nSequence: " + " | ".join(f"{n}:{a[0].upper()} {b} L{lv}" for n, (a, b, lv, _) in enumerate(SEQUENCE, 1)))
    if args.dry_run:
        return
    if not args.auto and not args.step:
        input("\nCheck the plan. Press Enter to start the robot... ")
    run_on_robot(args, moves)


if __name__ == "__main__":
    main()
