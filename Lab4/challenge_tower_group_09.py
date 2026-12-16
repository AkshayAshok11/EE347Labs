"""EE 347 Lab 4, Challenge 2 (Group 9): Coordinated Tower Manipulation with the mechArm 270.

Task (lab document, Challenge 2)
--------------------------------
* Deconstruct a 5-block tower, alternating robot and team member ("second robot"), robot first.
  The robot removes 3 blocks, the team member 2. Done when no block remains at the original spot.
* Rebuild the 5-block tower at a DIFFERENT location, block edges aligned, alternating the same way:
  the robot places 3 blocks, the team member 2.
* Inverse kinematics only; no drag-taught poses are used. The robot moves on its own: each team
  member turn is a timed wait with the arm parked at the neutral pose. Returns home at the end.

Sequence (levels from the table: L1 = bottom ... L5 = top)
----------------------------------------------------------
  Deconstruction at tower A          Reconstruction at tower B (original block order)
    1. ROBOT  takes L5 -> slot S1      6. ROBOT  places L1 (from S3)
    2. HUMAN  takes L4                 7. HUMAN  places L2 (the block they took second)
    3. ROBOT  takes L3 -> slot S2      8. ROBOT  places L3 (from S2)
    4. HUMAN  takes L2                 9. HUMAN  places L4 (the block they took first)
    5. ROBOT  takes L1 -> slot S3     10. ROBOT  places L5 (from S1)

Layout: inside the Challenge 1 workspace (where placements were accurate)
-------------------------------------------------------------------------
    (mm from the point under J1, +x forward, +y left; see TOWER_A / TOWER_B / STAGING)
        tower B  (85, +140)              S3  S2  S1  slots r=175 at +24 / 0 / -24 deg
                                                             tower A  (85, -140)
                                [robot]
  Build tower A square to the line from the base centre, on its tape. The team member keeps the
  two blocks they remove off the table until they place them on tower B.

Grip
----
* From above with the gripper straight down at levels 1-3 and at the slots (as in Challenge 1).
* Level 5 (top block, centre 171 mm up) is out of reach for a vertical gripper anywhere, so it is
  gripped tilted outward by the smallest angle that reaches (computed per pose). At the towers the
  jaws close ACROSS the radius: tilting then turns the fingers within their own plane, so the
  1.95 mm clearance per side (42 mm opening, 38.1 mm cube) is kept, and the tilt may change during
  the straight vertical approach (more tilt high up, less at the grip). A block released tipped
  rocks flat outward by settle_mm(); the target is moved inward by that much (as in Challenge 1).
* The slots have neighbours across the radius, so there the jaws close along the radius.

Collisions
----------
`--dry-run` checks every streamed point of every robot action (and the moves to / from neutral)
against the table, the robot base, tower A / tower B at their height at that moment and the
blocks in the slots: arm links (22 mm radius capsules), gripper body and fingers (myCobot adaptive
gripper, 110 x 90 x 60 mm, modelled as 90 x 90 across; fingers 23 x 21 mm) and the carried block.

Motion and feedback (from Challenge 1, see Lab4/HANDOFF.md)
-----------------------------------------------------------
Small IK-solved Cartesian steps streamed to the arm (vertical lines at grips / releases, an arc
around the base for carrying). Jaw position from the measured joints, checked at every approach
point and 12 mm above every release, keeping the best nudge. Grip check: arm short of / beside the
grip point with the fingers open -> back out and retry once with the measured miss added to the
final descent (the arm's own drift there is repeatable), else stop.

Usage (needs mecharm_INVK_advanced_group_09.py in the same folder)
-----
    python3 challenge_tower_group_09.py --dry-run          # plan + collision check, no robot
    python3 challenge_tower_group_09.py --auto             # demo: no input, timed human turns
    python3 challenge_tower_group_09.py --step             # practice: Enter after each human turn
    python3 challenge_tower_group_09.py --auto --start 6   # resume at step 6
Run detached over SSH so a dropped connection cannot kill it:
    (echo | setsid nohup python3 -u challenge_tower_group_09.py --auto > tower_run.log 2>&1 &)
"""

import argparse
import csv
import math
import time

import numpy as np
from sympy import eye, lambdify

import mecharm_INVK_advanced_group_09 as lab3
from mecharm_INVK_advanced_group_09 import forward_kinematics, residuals, solve_waypoint, transf_to_pose, wrap_angles

# ============================================================================
# LAYOUT  (mm, base frame: origin on the table under J1, +x away from the robot, z up)
# ============================================================================
BLOCK = 38.1
H = BLOCK / 2.0
LEVELS = 5
TOWER_A_XY = (85.0, -140.0)     # original tower centre (x, y mm); robot's right, 164 mm out
TOWER_B_XY = (85.0, 140.0)      # rebuilt tower centre; robot's left. At 141 mm the arm sagged / was blocked
                                # near the base; this spot also keeps 102 mm from S1 / S3 (gripper body room)
STAGING = [(175.0, -24.0), (175.0, 0.0), (175.0, 24.0)]   # S1, S2, S3 (73 mm apart: gripper body room)

# ============================================================================
# GRIP / APPROACH
# ============================================================================
TCP_OFFSET_MM = 60.0            # flange -> jaw centre (Challenge 1)
JAW_AXIS = "x"                  # tool axis the jaws open along (verified in Challenge 1)
GRIP_DEPTH_MM = 4.0             # jaw point this far past the cube centre (along the gripper): the pads sit
                                # higher than the TCP model, so a centre grip pinched only the top of the cube
                                # (run of 2026-12-16); runs where sag put the jaws 2-4 mm low gripped well
APPROACH_MM = 40.0              # vertical approach / lift height above grip and release points
MIN_APPROACH_MM = H + 8.0       # shortest allowed (fingertips ~5 mm above the cube top) where 40 is out of reach
ABOVE_MM = 12.0                 # extra check this far above a release point
PLACE_CLEARANCE_MM = 4.0        # flat block released this far above its support
TILT_CORNER_CLEARANCE_MM = 1.0  # tipped block: lowest edge this far above its support
TILT_EXTRA_INWARD_MM = 4.0      # tipped release aimed this much further in than settle_mm() (L5 landed
                                # hanging off the far side in the run of 2026-12-16)
TILT_REACH_MARGIN_MM = 6.0      # chosen tilt must also reach this much farther out (room for nudges)
MAX_TILT_DEG = 30.0
CARRY_LIFT_MM = 15.0            # extra height in the middle of a carry arc
STACK_CLEAR_MM = 15.0           # a carried block passes at least this far above any stack or slot block

# Gripper geometry (tool frame: z from the flange toward the jaws, x = jaw opening axis)
GRIP_GAP_MM = 42.0              # open pad-to-pad gap (measured)
FINGER_LEN_MM = 23.0            # measured
FINGER_WIDTH_MM = 21.0          # measured
FINGER_THICK_MM = 6.0           # assumed
BODY_HALF_X, BODY_HALF_Y = 45.0, 45.0     # 90 x 90 (listing: 110 x 90 x 60; conservative)
LINK_RADIUS_MM = 22.0           # arm links modelled as capsules
BASE_RADIUS_MM, BASE_HEIGHT_MM = 55.0, 120.0   # robot base housing
COLLISION_MARGIN_MM = 2.0       # gripper / links vs blocks
HELD_MARGIN_MM = 0.5            # carried block vs blocks (releases are only 1-4 mm above the support)

# ============================================================================
# ROBOT / MOTION  (Challenge 1 values)
# ============================================================================
KNOWN_GRIPPER = (0, 1)
SPEED_PCT = 35
STREAM_SPEED_PCT = 50
STEP_MM = 8.0
STEP_DEG = 5.0
LINEAR_SPEED_MM_S = 50.0
SMOOTH_STREAMING = True
MAX_STEP_JOINT_DEG = 20.0      # larger jumps mean an IK branch flip
MOVE_TIME_S = 2.5
GRIPPER_WAIT_S = 1.0
ADJUST_TOL_MM = 1.0
ADJUST_ITERS = 3
ADJUST_GAIN = 0.7
MAX_CORRECTION_MM = 12.0
ABOVE_MAX_NUDGE_MM = 4.0
HEIGHT_TOL_MM = 1.5             # grip / release height must be this close before the gripper closes / opens
HEIGHT_ITERS = 2                # at most this many vertical-only nudges
HEIGHT_MAX_NUDGE_MM = 8.0       # never move more than this vertically at the grip / release point
BLOCKED_LAG_MM = 3.5            # grip check: arm stopped this far SHORT of its command along the approach = blocked
                                # (normal servo sag is the other way: 2-7 mm past / below the command)
PLAN_FILE = "tower_plan.json"   # paths planned on a computer (--dry-run --save-plan); the Pi loads them
HUMAN_TURN_S = 8.0
LOG_FILE = "tower_log.csv"
HOME_Q = np.zeros(6)

LOG_HEADER = (["step", "target_jaw_x", "target_jaw_y", "target_jaw_z", "yaw_deg", "tilt_deg",
               "corr_x", "corr_y", "corr_z"] + [f"cmd_j{i}" for i in range(1, 7)]
              + [f"meas_j{i}" for i in range(1, 7)] + ["meas_jaw_x", "meas_jaw_y", "meas_jaw_z", "jaw_err_mm"])

SEQUENCE = [   # (actor, action, level, slot)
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
    return (level - 0.5) * BLOCK


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def tool_rotation(psi, tilt_deg, azimuth):
    """Gripper pointing down with yaw psi, tipped OUTWARD by tilt_deg about the horizontal axis across the radius."""
    R = _rz(psi) @ _rz(np.pi) @ np.diag([1.0, -1.0, -1.0])
    if tilt_deg:
        k = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        a = np.deg2rad(tilt_deg)
        R = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ R
    return R


def key_rotation(key):
    return tool_rotation(key["psi"], key["tilt"], np.arctan2(key["jaw"][1], key["jaw"][0]))


def flange_pose(jaw_xyz, psi, tilt_deg):
    jaw_xyz = np.asarray(jaw_xyz, dtype=float)
    R = tool_rotation(psi, tilt_deg, np.arctan2(jaw_xyz[1], jaw_xyz[0]))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = jaw_xyz - TCP_OFFSET_MM * R[:, 2]
    return transf_to_pose(T)


def jaw_point(q_rad):
    T = forward_kinematics(q_rad)
    return T[:3, 3] + TCP_OFFSET_MM * T[:3, 2]


def choose_psi(open_dir, ref_psi=None, azimuth=0.0):
    """Yaw that opens the jaws along world direction open_dir (rad); of the two, the one closest to
    ref_psi (least wrist turn), else nearest the arm's azimuth."""
    base = open_dir - (0.0 if JAW_AXIS == "x" else np.pi / 2)

    def cost(p):
        primary = abs(float(wrap_angles(p - ref_psi))) if ref_psi is not None else 0.0
        return round(primary, 3), abs(float(wrap_angles(p - azimuth)))

    return float(wrap_angles(min((base, base + np.pi), key=cost)))


def reachable(jaw, psi, tilt):
    try:
        solve_waypoint(flange_pose(jaw, psi, tilt), HOME_Q, n_random=4)
        return True
    except RuntimeError:
        return False


def min_tilt(jaw, psi):
    """Smallest outward tilt (0, 2, 4 ... deg) that reaches jaw, also TILT_REACH_MARGIN_MM farther out."""
    jaw = np.asarray(jaw, dtype=float)
    r = np.hypot(*jaw[:2])
    far = jaw.copy()
    far[:2] *= (r + TILT_REACH_MARGIN_MM) / r
    for t in np.arange(0.0, MAX_TILT_DEG + 0.1, 2.0):
        if reachable(jaw, psi, t) and reachable(far, psi, t):
            return float(t)
    raise RuntimeError(f"jaw {np.round(jaw, 1)} not reachable up to {MAX_TILT_DEG} deg tilt")


def settle_mm(tilt_deg):
    t = np.deg2rad(abs(tilt_deg))
    return H * (1.0 - np.cos(t) + np.sin(t))


def approach_key(name, below, psi, min_t):
    """Key straight above `below` (jaw xyz): APPROACH_MM up if reachable, else as high as reachable down to
    MIN_APPROACH_MM. Tilt = the larger of min_t and what that height needs."""
    for up in np.arange(APPROACH_MM, MIN_APPROACH_MM - 0.1, -4.0):
        jaw = np.asarray(below, dtype=float) + np.array([0, 0, up])
        try:
            return make_key(name, jaw, psi, max(min_t, min_tilt(jaw, psi)))
        except RuntimeError:
            continue
    raise RuntimeError(f"{name}: no reachable approach above {np.round(below, 1)}")


def make_key(name, jaw, psi, tilt):
    return dict(name=name, step=name.split("_")[-1], jaw=np.asarray(jaw, dtype=float), psi=psi, tilt=tilt)


def spot_open_dir(spot, xy):
    """Jaws close across the radius at the towers (tilt-safe), along the radius at the slots."""
    az = np.arctan2(xy[1], xy[0])
    return az + np.pi / 2 if spot in ("A", "B") else az


def take_keys(tag, spot, xy, level, ref_psi=None):
    """Remove the top block at xy / level: pre (above), grip, back (= pre, lifted out)."""
    az = np.arctan2(xy[1], xy[0])
    psi = choose_psi(spot_open_dir(spot, xy), ref_psi, az)
    gz = level_z(level)
    grip = make_key(f"{tag}_grip", (*xy, gz), psi, 0.0)
    grip["tilt"] = min_tilt(grip["jaw"], psi)
    grip["jaw"] = grip["jaw"] + GRIP_DEPTH_MM * key_rotation(grip)[:, 2]      # hold the cube by its middle
    grip["tilt"] = max(grip["tilt"], min_tilt(grip["jaw"], psi))
    pre = approach_key(f"{tag}_pre", grip["jaw"], psi, grip["tilt"])
    back = make_key(f"{tag}_back", pre["jaw"], psi, pre["tilt"])
    return dict(pre=pre, grip=grip, back=back, level=level, spot=spot, xy=np.asarray(xy))


def place_keys(tag, spot, xy, level, ref_psi=None):
    """Put a block on level `level` at xy: pre (above), above (12 mm over release), release, back."""
    az = np.arctan2(xy[1], xy[0])
    psi = choose_psi(spot_open_dir(spot, xy), ref_psi, az)
    support = (level - 1) * BLOCK
    release = make_key(f"{tag}_release", (*xy, support + H + PLACE_CLEARANCE_MM), psi, 0.0)
    tilt = min_tilt(release["jaw"], psi)
    if tilt:                                      # tipped: aim inward, lowest edge just clear
        t = np.deg2rad(tilt)
        rxy = np.asarray(xy) * (1.0 - (settle_mm(tilt) + TILT_EXTRA_INWARD_MM) / np.hypot(*xy))
        rz = support + H * (np.cos(t) + np.sin(t)) + TILT_CORNER_CLEARANCE_MM
        release = make_key(f"{tag}_release", (*rxy, rz), psi, tilt)
    release["jaw"] = release["jaw"] + GRIP_DEPTH_MM * key_rotation(release)[:, 2]   # block centre stays put
    above_jaw = release["jaw"] + np.array([0, 0, ABOVE_MM])
    above = make_key(f"{tag}_above", above_jaw, psi, max(release["tilt"], min_tilt(above_jaw, psi)))
    pre = approach_key(f"{tag}_pre", release["jaw"], psi, above["tilt"])
    if pre["jaw"][2] < above["jaw"][2]:
        pre = make_key(f"{tag}_pre", above["jaw"], psi, above["tilt"])
    back = make_key(f"{tag}_back", pre["jaw"], psi, pre["tilt"])
    return dict(pre=pre, above=above, release=release, back=back, level=level, spot=spot, xy=np.asarray(xy))


def spot_xy(spot):
    if spot == "A":
        return np.array(TOWER_A_XY)
    if spot == "B":
        return np.array(TOWER_B_XY)
    return polar_xy(*STAGING[int(spot[1]) - 1])


def robot_moves():
    """Plan every robot action: list of (step number, label, take keys, place keys)."""
    moves = []
    for n, (actor, action, level, slot) in enumerate(SEQUENCE, start=1):
        if actor != "robot":
            continue
        s = f"S{slot + 1}"
        if action == "take":
            label = f"take L{level} from tower A -> slot {s}"
            t = take_keys(f"s{n}_A{level}", "A", spot_xy("A"), level)
            p = place_keys(f"s{n}_{s}", s, spot_xy(s), 1, t["grip"]["psi"])
        else:
            label = f"place L{level} on tower B (from slot {s})"
            t = take_keys(f"s{n}_{s}", s, spot_xy(s), 1)
            p = place_keys(f"s{n}_B{level}", "B", spot_xy("B"), level, t["grip"]["psi"])
        moves.append((n, label, t, p))
    return moves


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


def carry_path(a, b, stacks=()):
    """Arc around J1 from a to b. With stacks [(xy, top z), ...] the carried block stays
    STACK_CLEAR_MM above every stack it passes near, and the gripper tilts where it must to reach."""
    pts = _carry_arc(a, b)
    if not stacks:
        return pts
    zs = np.array([p[0][2] for p in pts])
    reach_r = np.hypot(BODY_HALF_X, BODY_HALF_Y) + H * np.sqrt(2) + 5.0   # body corner + block corner
    for xy, top in stacks:
        d = np.array([np.hypot(*(p[0][:2] - xy)) for p in pts])
        low = H * (np.cos(np.deg2rad(MAX_TILT_DEG)) + np.sin(np.deg2rad(MAX_TILT_DEG)))   # tipped block's low corner
        zs = np.where(d < reach_r, np.maximum(zs, top + low + STACK_CLEAR_MM), zs)
    zs[-1] = b["jaw"][2]
    for i in range(len(zs) - 2, -1, -1):               # rise ahead of a stack, at most 45 deg
        zs[i] = max(zs[i], zs[i + 1] - STEP_MM)
    raw, prev = [], (a["jaw"], a["psi"], a["tilt"])
    for (jaw, psi, tilt), z in zip(pts, zs):           # subdivide steep drops after a stack
        cur = (np.array([jaw[0], jaw[1], z]), psi, tilt)
        n = max(1, math.ceil(abs(cur[0][2] - prev[0][2]) / STEP_MM))
        for f in np.linspace(0, 1, n + 1)[1:]:
            raw.append((prev[0] + f * (cur[0] - prev[0]), prev[1] + f * (cur[1] - prev[1]),
                        prev[2] + f * (cur[2] - prev[2])))
        prev = cur
    need = []
    for jaw, psi, tilt in raw:                          # tilt actually needed to reach each point
        need.append(tilt if reachable(jaw, psi, tilt) else max(tilt, min_tilt(jaw, psi)))
    need[-1] = b["tilt"]
    for i in range(1, len(need)):                       # tilt changes at most STEP_DEG per point
        need[i] = max(need[i], need[i - 1] - STEP_DEG)
    for i in range(len(need) - 2, -1, -1):
        need[i] = max(need[i], need[i + 1] - STEP_DEG)
    out = [(jaw, psi, t) for (jaw, psi, _), t in zip(raw, need)]
    out[-1] = (b["jaw"].copy(), b["psi"], b["tilt"])
    return out


def _carry_arc(a, b, lift=None):
    lift = CARRY_LIFT_MM if lift is None else lift
    r0, r1 = np.hypot(*a["jaw"][:2]), np.hypot(*b["jaw"][:2])
    t0 = np.arctan2(a["jaw"][1], a["jaw"][0])
    dt = float(wrap_angles(np.arctan2(b["jaw"][1], b["jaw"][0]) - t0))
    z0, z1 = a["jaw"][2], b["jaw"][2]
    dpsi = float(wrap_angles(b["psi"] - a["psi"]))
    length = abs(r1 - r0) + 0.5 * (r0 + r1) * abs(dt) + abs(z1 - z0) + 2 * lift
    n = max(1, math.ceil(length / STEP_MM), math.ceil(abs(np.degrees(dpsi)) / STEP_DEG),
            math.ceil(abs(b["tilt"] - a["tilt"]) / STEP_DEG))
    pts = []
    for s in np.linspace(0, 1, n + 1)[1:]:
        r, t = r0 + s * (r1 - r0), t0 + s * dt
        z = z0 + s * (z1 - z0) + lift * np.sin(np.pi * s)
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


# ============================================================================
# COLLISION MODEL
# ============================================================================
_cum, _T = [], eye(4)
for _row in lab3.DH_PARAMETERS:
    _T = _T * lab3.get_transformation_matrix(*_row)
    _cum.append(_T)
_frames_func = lambdify(lab3.JOINT_SYMBOLS, _cum, modules="numpy", cse=True)


def _box_points(x0, x1, y0, y1, z0, z1, step=6.0):
    """Points on the surface of an axis-aligned box (tool frame)."""
    xs = np.linspace(x0, x1, max(2, int((x1 - x0) / step) + 1))
    ys = np.linspace(y0, y1, max(2, int((y1 - y0) / step) + 1))
    zs = np.linspace(z0, z1, max(2, int((z1 - z0) / step) + 1))
    g = np.array(np.meshgrid(xs, ys, zs, indexing="ij")).reshape(3, -1).T
    on = (np.isclose(g[:, 0], x0) | np.isclose(g[:, 0], x1) | np.isclose(g[:, 1], y0) | np.isclose(g[:, 1], y1)
          | np.isclose(g[:, 2], z0) | np.isclose(g[:, 2], z1))
    return g[on]


_FZ0 = TCP_OFFSET_MM - GRIP_DEPTH_MM - H - 1.0   # finger root: the body sits just above the gripped cube
_G = GRIP_GAP_MM / 2.0
BODY_PTS = _box_points(-BODY_HALF_X, BODY_HALF_X, -BODY_HALF_Y, BODY_HALF_Y, 0.0, _FZ0)
FINGER_PTS = np.vstack([
    _box_points(_G, _G + FINGER_THICK_MM, -FINGER_WIDTH_MM / 2, FINGER_WIDTH_MM / 2, _FZ0, _FZ0 + FINGER_LEN_MM),
    _box_points(-_G - FINGER_THICK_MM, -_G, -FINGER_WIDTH_MM / 2, FINGER_WIDTH_MM / 2, _FZ0, _FZ0 + FINGER_LEN_MM)])
HELD_PTS = _box_points(-H, H, -H, H, TCP_OFFSET_MM - GRIP_DEPTH_MM - H, TCP_OFFSET_MM - GRIP_DEPTH_MM + H, step=5.0)


def arm_points(q_rad):
    """World points: link capsule centres, gripper body, fingers, carried block."""
    Ts = _frames_func(*q_rad)
    o = [np.zeros(3)] + [np.array(T, dtype=float)[:3, 3] for T in Ts]
    link = []
    for a, b in ((1, 2), (2, 3), (3, 4), (4, 6)):          # upper arm, elbow offset, forearm, wrist
        n = max(2, int(np.linalg.norm(o[b] - o[a]) / 8.0) + 1)
        link += [o[a] + s * (o[b] - o[a]) for s in np.linspace(0, 1, n)]
    T = forward_kinematics(q_rad)
    R, p = T[:3, :3], T[:3, 3]
    with np.errstate(all="ignore"):                     # spurious matmul warnings on macOS numpy
        return np.array(link), BODY_PTS @ R.T + p, FINGER_PTS @ R.T + p, HELD_PTS @ R.T + p


def block_box(xy, level):
    """Obstacle block: (centre xyz, yaw); blocks sit square to the line from the base."""
    return np.array([xy[0], xy[1], level_z(level)]), float(np.arctan2(xy[1], xy[0]))


def inside_block(pts, box, pad):
    c, yaw = box
    d = pts - c
    cs, sn = np.cos(yaw), np.sin(yaw)
    u, v = d[:, 0] * cs + d[:, 1] * sn, -d[:, 0] * sn + d[:, 1] * cs
    return (np.abs(u) < H + pad) & (np.abs(v) < H + pad) & (np.abs(d[:, 2]) < H + pad)


def collisions(q_rad, obstacles, held, finger_ignore=()):
    """Names of everything the arm / gripper / carried block intersects at this configuration."""
    link, body, fingers, blk = arm_points(q_rad)
    hits = set()
    tool = [body, fingers] + ([blk] if held else [])
    allp = np.vstack(tool)
    if np.any(allp[:, 2] < -COLLISION_MARGIN_MM):
        hits.add("table")
    if np.any((np.hypot(allp[:, 0], allp[:, 1]) < BASE_RADIUS_MM) & (allp[:, 2] < BASE_HEIGHT_MM)):
        hits.add("robot base")
    for name, box in obstacles:
        if (np.any(inside_block(body, box, COLLISION_MARGIN_MM)) or np.any(inside_block(link, box, LINK_RADIUS_MM))
                or (name not in finger_ignore and np.any(inside_block(fingers, box, COLLISION_MARGIN_MM)))
                or (held and np.any(inside_block(blk, box, HELD_MARGIN_MM)))):
            hits.add(name)
    return hits


def world_before(step):
    """Blocks on the table just before robot step `step`: list of (name, box)."""
    tower_a = set(range(1, LEVELS + 1))
    tower_b, slots = set(), {}
    for n, (actor, action, level, slot) in enumerate(SEQUENCE, start=1):
        if n >= step:
            break
        if action == "take":
            tower_a.discard(level)
            if actor == "robot":
                slots[slot] = level
        else:
            tower_b.add(level)
            if actor == "robot":
                slots.pop(slot, None)
    obs = [(f"tower A L{lv}", block_box(spot_xy("A"), lv)) for lv in sorted(tower_a)]
    obs += [(f"tower B L{lv}", block_box(spot_xy("B"), lv)) for lv in sorted(tower_b)]
    obs += [(f"slot S{s + 1}", block_box(spot_xy(f"S{s + 1}"), 1)) for s in sorted(slots)]
    return obs


def stacks_for(world, target):
    """(xy, top z) of each tower currently standing and of each slot block, the target not counted."""
    tops = {}
    for name, (c, _) in world:
        if name == target:
            continue
        key = name.split(" L")[0]
        tops[key] = (c[:2], max(tops.get(key, (None, 0.0))[1], c[2] + H))
    return list(tops.values())


# Detours for the moves between neutral and a key next to a tall stack:
# (mm toward the base, mm up, deg around the base toward the middle of the workspace)
DETOURS = [(0.0, 0.0, 25.0), (0.0, 0.0, 35.0), (0.0, 0.0, 45.0), (40.0, 0.0, 0.0), (60.0, 0.0, 0.0),
           (30.0, 0.0, 35.0), (40.0, 25.0, 0.0), (80.0, 0.0, 0.0)]


def free_move_clear(q_a, q_b, obstacles):
    return not any(collisions(q_a + s * (q_b - q_a), obstacles, False) for s in np.linspace(0, 1, 20))


def detour_path(a, b):
    """Straight line if only the radius / height change, else an arc around the base (same height)."""
    if abs(float(wrap_angles(np.arctan2(a["jaw"][1], a["jaw"][0]) - np.arctan2(b["jaw"][1], b["jaw"][0])))) < 1e-6:
        return line_path(a, b)
    return _carry_arc(a, b, lift=0.0)


def detour(key, obstacles, to_neutral):
    """A point pulled in toward the base (and up) from key, such that the single joint move between
    it and neutral and the straight line between it and key are clear. Returns the detour key or None
    when the direct move is already clear."""
    if free_move_clear(HOME_Q, key["q"], obstacles):
        return None
    az = np.arctan2(key["jaw"][1], key["jaw"][0])
    for din, dup, daz in DETOURS:
        a2 = az - np.sign(az) * np.deg2rad(daz)
        r = np.hypot(*key["jaw"][:2]) - din
        jaw = np.array([r * np.cos(a2), r * np.sin(a2), key["jaw"][2] + dup])
        try:
            d = make_key(key["name"].rsplit("_", 1)[0] + ("_exit" if to_neutral else "_entry"), jaw,
                         key["psi"] + (a2 - az), 0.0)
            d["tilt"] = max(key["tilt"], min_tilt(jaw, d["psi"]))
            d["q"], _ = solve_key(d, key["q"])
            path = detour_path(key, d) if to_neutral else detour_path(d, key)
            line = solve_path(path, key["q"] if to_neutral else d["q"], np.zeros(3))
        except RuntimeError:
            continue
        if free_move_clear(HOME_Q, d["q"], obstacles) and not any(collisions(q, obstacles, False) for q in line):
            d["path_from_key"] = to_neutral
            return d
    raise RuntimeError(f"{key['name']}: no clear way to / from the neutral pose")


def plan_move(step, take, place, full=True):
    """Solve every key pose; if full, also every streamed point and the collision check."""
    q = HOME_Q
    for key in (take["pre"], take["grip"], take["back"], place["pre"], place["above"], place["release"], place["back"]):
        try:
            key["q"], _ = solve_key(key, q)
        except RuntimeError as exc:
            raise RuntimeError(f"{key['name']}: {exc}") from None
        q = key["q"]
    if not full:
        world = world_before(step)
        target = f"tower A L{take['level']}" if take["spot"] == "A" else f"slot {take['spot']}"
        take["carry"] = carry_path(take["back"], place["pre"], stacks_for(world, target))
        take["entry"] = detour(take["pre"], world, False)
        after = [o for o in world if o[0] != target] + [("placed block", block_box(place["xy"], place["level"]))]
        place["exit"] = detour(place["back"], after, True)
        return 0, []
    world = world_before(step)
    target = f"tower A L{take['level']}" if take["spot"] == "A" else f"slot {take['spot']}"
    take["carry"] = carry_path(take["back"], place["pre"], stacks_for(world, target))
    take["entry"] = detour(take["pre"], world, False)
    after = [o for o in world if o[0] != target] + [("placed block", block_box(place["xy"], place["level"]))]
    place["exit"] = detour(place["back"], after, True)
    others = [o for o in world if o[0] != target]                 # the target block is held / handled
    placed = ("placed block", block_box(place["xy"], place["level"]))
    segs = [  # label, path, start q, block held?, obstacles, obstacles the fingers may touch
        ("approach", line_path(take["pre"], take["grip"]), take["pre"]["q"], False, others, ()),
        ("lift", line_path(take["grip"], take["back"]), take["grip"]["q"], True, others, ()),
        ("carry", take["carry"], take["back"]["q"], True, others, ()),
        ("lower", line_path(place["pre"], place["above"]), place["pre"]["q"], True, others, ()),
        ("release", line_path(place["above"], place["release"]), place["above"]["q"], True, others, ()),
        ("lift off", line_path(place["release"], place["back"]), place["release"]["q"], False,
         others + [placed], ("placed block",)),
    ]
    warn, pts = [], 0
    e, x = take["entry"] or take["pre"], place["exit"] or place["back"]
    free = [("from neutral", [HOME_Q + s * (e["q"] - HOME_Q) for s in np.linspace(0, 1, 20)], False, world, ()),
            ("to neutral", [x["q"] + s * (HOME_Q - x["q"]) for s in np.linspace(0, 1, 20)], False, others + [placed], ())]
    if take["entry"]:
        segs.insert(0, ("entry", detour_path(take["entry"], take["pre"]), take["entry"]["q"], False, world, ()))
    if place["exit"]:
        segs.append(("exit", detour_path(place["back"], place["exit"]), place["back"]["q"], False, others + [placed], ()))
    checks = []
    for label, path, q0, held, obs, ign in segs:
        try:
            qs = solve_path(path, q0, np.zeros(3))
        except RuntimeError as exc:
            warn.append(f"{label}: {exc}")
            continue
        pts += len(qs)
        checks.append((label, qs, held, obs, ign))
    for label, qs, held, obs, ign in free + checks:
        found = set()
        for qq in qs:
            found |= collisions(qq, obs, held, ign)
        if found:
            warn.append(f"{label}: hits {', '.join(sorted(found))}")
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


def settle_height(mc, key, q_cmd, corr, label, max_down=HEIGHT_MAX_NUDGE_MM):
    """At a grip / release point (fingers beside the cube), nudge STRAIGHT UP / DOWN only until the
    measured jaw height is within HEIGHT_TOL_MM. Sideways nudges here could catch the cube; vertical
    ones cannot. Returns (correction, joints)."""
    corr = np.asarray(corr, dtype=float).copy()
    z0 = corr[2]
    for _ in range(HEIGHT_ITERS):
        jaw_meas, _ = measured_jaw(mc)
        if jaw_meas is None:
            break
        dz = float(key["jaw"][2] - jaw_meas[2])           # > 0: the jaws are too high
        if abs(dz) <= HEIGHT_TOL_MM:
            break
        new_z = corr[2] + ADJUST_GAIN * dz
        new_z = float(np.clip(new_z, z0 - max_down, z0 + HEIGHT_MAX_NUDGE_MM))
        if abs(new_z - corr[2]) < 0.3:
            break
        trial = corr.copy()
        trial[2] = new_z
        try:
            q_new, _ = solve_key(key, q_cmd, trial)
        except RuntimeError:
            break
        print(f"   {label}: jaws {-dz:+.1f} mm from the {label} height, moving {new_z - corr[2]:+.1f} mm vertically")
        corr, q_cmd = trial, q_new
        single_move(mc, q_cmd, min_wait=0.5)
    return corr, q_cmd


def gripper(mc, flag):
    mc.set_gripper_state(flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)


class GripFailed(Exception):
    """Carries the measured jaw error at the grip point (target - measured), for the retry."""


def grip_ok(mc, key, q_cmd):
    """Fingers open around the cube: was the arm stopped before reaching its command (a finger on the
    cube)? Returns (ok, sideways miss to learn: target - measured, across the approach only)."""
    jaw_meas, _ = measured_jaw(mc)
    if jaw_meas is None:
        return True, np.zeros(3)
    axis = key_rotation(key)[:, 2]
    lag = jaw_meas - jaw_point(q_cmd)
    short = -float(lag @ axis)                      # > 0: stopped before the commanded point
    miss = key["jaw"] - jaw_meas
    miss_side = miss - (miss @ axis) * axis
    if short > BLOCKED_LAG_MM:
        print(f"   GRIP CHECK FAILED: the arm stopped {short:.1f} mm before its target (a finger on the cube?)")
        return False, miss_side
    return True, miss_side


def robot_action(mc, take, place, writer, open_flag, close_flag, learned=np.zeros(3)):
    """Neutral -> above -> straight down -> grip -> straight up -> carry arc -> above -> check ->
    lower -> check -> release -> straight up -> neutral."""
    if take["entry"]:                                          # detour around a tall stack
        single_move(mc, take["entry"]["q"])
        q = move_path(mc, detour_path(take["entry"], take["pre"]), take["entry"]["q"], np.zeros(3), target=take["pre"])
    else:
        q = take["pre"]["q"]
        single_move(mc, q)
    c, q = adjust_at(mc, take["pre"], q)
    log_row(writer, mc, take["pre"], c, q)
    if np.any(learned):                     # retry: the descent drifted by this much last time
        print(f"   retry: shifting the descent {np.round(learned, 1)} mm sideways (learned from the failed grip)")
    c_side = c.copy()
    c_side[2] = 0.0                       # the height error measured up here does not hold at the grip
    q = move_path(mc, line_path(take["pre"], take["grip"]), q, c, c_side + learned, target=take["grip"])
    c = c_side + learned
    ok, grip_err = grip_ok(mc, take["grip"], q)
    if ok:
        c, q = settle_height(mc, take["grip"], q, c, "grip")
    log_row(writer, mc, take["grip"], c, q)
    if not ok:
        move_path(mc, line_path(take["grip"], take["pre"]), q, c, np.zeros(3), target=take["pre"])
        lab3.go_home(mc, True)
        raise GripFailed(learned + grip_err)
    gripper(mc, close_flag)
    q = move_path(mc, line_path(take["grip"], take["back"]), q, c, np.zeros(3), target=take["back"])
    q = move_path(mc, take["carry"], q, np.zeros(3), target=place["pre"])
    c, q = adjust_at(mc, place["pre"], q)
    log_row(writer, mc, place["pre"], c, q)
    q = move_path(mc, line_path(place["pre"], place["above"]), q, c, target=place["above"])
    c, q = adjust_at(mc, place["above"], q, c, ABOVE_MAX_NUDGE_MM)
    q = move_path(mc, line_path(place["above"], place["release"]), q, c, target=place["release"])
    clearance = TILT_CORNER_CLEARANCE_MM if place["release"]["tilt"] else PLACE_CLEARANCE_MM
    c, q = settle_height(mc, place["release"], q, c, "release", max_down=clearance)   # never press into the support
    log_row(writer, mc, place["release"], c, q)
    gripper(mc, open_flag)
    q = move_path(mc, line_path(place["release"], place["back"]), q, c, np.zeros(3), target=place["back"])
    if place["exit"]:
        move_path(mc, detour_path(place["back"], place["exit"]), q, np.zeros(3), target=place["exit"])
    if not lab3.go_home(mc, True):
        print("   WARNING: neutral pose not confirmed")


def human_turn(n, action, level, args):
    if action == "take":
        what = f"REMOVE the top block (L{level}) from tower A and keep it off the table"
    else:
        what = f"PLACE your L{level} block on tower B, edges aligned with the block below"
    print(f"\n=== Step {n}: TEAM MEMBER's turn: {what} ===")
    if args.step:
        input("    Press Enter when done (practice mode). ")
    else:
        for left in range(int(round(args.human_delay)), 0, -1):
            print(f"    {left} s", flush=True)
            time.sleep(1)


def _key_to_json(k):
    if k is None:
        return None
    return {"name": k["name"], "step": k["step"], "jaw": list(map(float, k["jaw"])), "psi": float(k["psi"]),
            "tilt": float(k["tilt"]), "q": list(map(float, k["q"])) if "q" in k else None}


def _key_from_json(d):
    if d is None:
        return None
    k = dict(d, jaw=np.array(d["jaw"]))
    if d["q"] is not None:
        k["q"] = np.array(d["q"])
    else:
        k.pop("q")
    return k


def layout_signature():
    """Everything the plan depends on; a saved plan is used only if this matches."""
    import hashlib
    keys = ["BLOCK", "TOWER_A_XY", "TOWER_B_XY", "STAGING", "TCP_OFFSET_MM", "JAW_AXIS", "APPROACH_MM", "ABOVE_MM",
            "PLACE_CLEARANCE_MM", "TILT_CORNER_CLEARANCE_MM", "TILT_EXTRA_INWARD_MM", "GRIP_DEPTH_MM", "MIN_APPROACH_MM", "TILT_REACH_MARGIN_MM", "MAX_TILT_DEG", "CARRY_LIFT_MM",
            "STACK_CLEAR_MM", "STEP_MM", "STEP_DEG", "SEQUENCE", "DETOURS", "BODY_HALF_X", "BODY_HALF_Y"]
    blob = repr([globals()[k] for k in keys]) + repr(list(lab3.DH_PARAMETERS)) + repr([round(float(v), 6) for v in lab3.JOINT_LOWER_RAD])
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def save_plan(moves, path):
    import json
    data = {"signature": layout_signature(), "moves": []}
    for n, label, t, p in moves:
        data["moves"].append({
            "n": n, "label": label,
            "take": {k: _key_to_json(t[k]) for k in ("pre", "grip", "back", "entry")} | {
                "level": t["level"], "spot": t["spot"], "xy": list(map(float, t["xy"])),
                "carry": [[list(map(float, j)), float(ps), float(tl)] for j, ps, tl in t["carry"]]},
            "place": {k: _key_to_json(p[k]) for k in ("pre", "above", "release", "back", "exit")} | {
                "level": p["level"], "spot": p["spot"], "xy": list(map(float, p["xy"]))}})
    with open(path, "w") as f:
        json.dump(data, f)
    print(f"Plan saved to {path} (signature {data['signature']})")


def load_plan(path):
    """Saved moves if the file exists and matches this layout, else None."""
    import json
    import os
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if data.get("signature") != layout_signature():
        print(f"{path} was planned for a different layout / settings: planning again")
        return None
    moves = []
    for m in data["moves"]:
        t = {k: _key_from_json(m["take"][k]) for k in ("pre", "grip", "back", "entry")}
        t.update(level=m["take"]["level"], spot=m["take"]["spot"], xy=np.array(m["take"]["xy"]),
                 carry=[(np.array(j), ps, tl) for j, ps, tl in m["take"]["carry"]])
        p = {k: _key_from_json(m["place"][k]) for k in ("pre", "above", "release", "back", "exit")}
        p.update(level=m["place"]["level"], spot=m["place"]["spot"], xy=np.array(m["place"]["xy"]))
        moves.append((m["n"], m["label"], t, p))
    print(f"Loaded the saved plan from {path} (signature {data['signature']}): no planning needed")
    return moves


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
                except GripFailed as fail:
                    learned = np.asarray(fail.args[0], dtype=float)
                    if np.linalg.norm(learned) > MAX_CORRECTION_MM:
                        learned = learned * (MAX_CORRECTION_MM / np.linalg.norm(learned))
                    print("   Retrying this step once (square the block up if it was pushed).")
                    time.sleep(max(args.human_delay, 3.0))
                    try:
                        robot_action(mc, t, p, writer, open_flag, close_flag, learned)
                    except GripFailed:
                        raise SystemExit(f"Step {n}: grip failed twice. Fix the block, then resume with --start {n}.")
                f.flush()
        finally:
            print("\nReturning to the neutral pose...")
            lab3.go_home(mc, True)
    print(f"Done. Log saved to {LOG_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="plan, check every path and collisions; no robot")
    parser.add_argument("--auto", action="store_true", help="no input at all (demo); human turns are timed")
    parser.add_argument("--step", action="store_true", help="practice: press Enter after each human turn")
    parser.add_argument("--human-delay", type=float, default=HUMAN_TURN_S, help="seconds per team-member turn")
    parser.add_argument("--start", type=int, default=1, help="start at this step (1-10)")
    parser.add_argument("--stop", type=int, default=10, help="stop after this step")
    parser.add_argument("--save-plan", action="store_true", help=f"with --dry-run: save the plan to {PLAN_FILE}")
    parser.add_argument("--replan", action="store_true", help=f"ignore {PLAN_FILE} and plan here")
    args = parser.parse_args()

    lab3.SPEED, lab3.MOVE_TIME, lab3.GRIPPER_WAIT = SPEED_PCT, MOVE_TIME_S, GRIPPER_WAIT_S
    lab3.TCP_OFFSET_MM = TCP_OFFSET_MM
    spots = {s: spot_xy(s) for s in ("A", "B", "S1", "S2", "S3")}
    print("Layout (x, y mm): " + ", ".join(f"{k} {np.round(v, 1)}" for k, v in spots.items()))
    cached = None if (args.dry_run or args.replan) else load_plan(PLAN_FILE)
    moves = cached or robot_moves()
    print(f"\n{'step':>4}  {'robot action':<40}{'tilt pre/grip':>14}{'tilt pre/release':>18}{'pts':>6}  checks")
    bad = False
    for n, label, t, p in moves:
        pts, warn = (0, []) if cached else plan_move(n, t, p, full=args.dry_run)
        bad |= bool(warn)
        print(f"{n:>4}  {label:<40}{t['pre']['tilt']:>7.0f}/{t['grip']['tilt']:<6.0f}"
              f"{p['pre']['tilt']:>10.0f}/{p['release']['tilt']:<7.0f}{pts:>6}  {'; '.join(warn) or 'ok'}")
    print("\nSequence: " + " | ".join(f"{n}:{a[0].upper()} {b} L{lv}" for n, (a, b, lv, _) in enumerate(SEQUENCE, 1)))
    if args.dry_run:
        print("\nDRY RUN: " + ("PROBLEMS FOUND (see checks)" if bad else "all paths solved, no collisions found"))
        if args.save_plan and not bad:
            save_plan(moves, PLAN_FILE)
        elif args.save_plan:
            print("Plan NOT saved: fix the problems first.")
        return
    if not args.auto and not args.step:
        input("\nCheck the plan. Press Enter to start the robot... ")
    run_on_robot(args, moves)


if __name__ == "__main__":
    main()
