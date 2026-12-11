"""EE 347 Lab 4, Challenge 1 (Group 9): build a 12-block "A" with the mechArm 270.

The letter lies SIDEWAYS so its long side runs across the robot's front instead of toward it
(top view, robot base at the bottom, +x = away from the robot, +y = robot's left):

    far  (x = 166)   . 5 4 3 2 1        letter rows run along y: TOP of the A is at +y (left),
    mid  (x = 132)   C . . B . .        BOTTOM of the A is at -y (the robot's RIGHT)
    near (x =  98)   . A 9 8 7 6
                     +y ........ -y     digits = placement order (A, B, C = 10, 11, 12)
                     (robot base below)

    3 blocks wide x 6 tall = 12 blocks (+10 bonus if the blind read passes).
    Tell the TA: the BOTTOM of the letter is the side on the robot's RIGHT (the -y end).

Why this shape and position
---------------------------
* A vertical gripper reaches ~196 mm from J1 at hover height (a3 = 10 mm model), and the
  arm is least accurate close to the base (elbow folded, largest model error). Three
  columns at x = 98 / 132 / 166 keep every block between ~100 and ~187 mm from J1. Lab 3
  placed at ~162 mm, inside the same band.
* The gripper stays vertical. Tilting it would tilt the gripped cube, which then lands on
  an edge and slides or tips; the whole letter is reachable without tilt.

Method
------
* Inverse kinematics only: every waypoint is solved with the Lab 3 pose-error IK
  (mecharm_INVK_advanced_group_09.py) and sent with send_angles. No drag-teaching.
* Per block: pick_hover -> pick_mid -> pick (close) -> pick_rise -> place_hover ->
  place_mid -> place (open) -> place_retreat.
* Feedback correction happens at the HOVER waypoints, where nothing can be hit. The XYZ
  correction found there is applied to the mid / low / retreat waypoints of the same spot,
  so the arm descends straight onto the corrected target and only a small final touch-up
  (if any) happens next to placed blocks.
* The mid waypoint halves each descent, so the joint-space path (send_angles interpolates
  joints, not the hand) drifts less sideways near neighbours.
* Placement order: far column, then near column (each from the letter's bottom up), then
  the middle column. Jaw direction is chosen per block from the blocks already placed, so
  the opening jaws never push into a neighbour.
* Blocks are hand-fed at ONE pick spot (the allowed alternative strategy).

Usage (needs mecharm_INVK_advanced_group_09.py next to this file or in ../lab3)
-----
    python3 challenge_letter_group_09.py --dry-run      # plan + checks, no robot
    python3 challenge_letter_group_09.py --check-jaw    # practice only: verify the jaw axis
    python3 challenge_letter_group_09.py                # practice: console between blocks
    python3 challenge_letter_group_09.py --auto --feed-delay 6   # DEMO: no human input
    python3 challenge_letter_group_09.py --start 5      # resume from block 5

EDIT THE "LAYOUT / CALIBRATION" SECTION BEFORE RUNNING ON THE ROBOT.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np

# Use a copy next to this file if there is one, otherwise the Lab 3 folder of the repo.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab3"))

import mecharm_INVK_advanced_group_09 as lab3  # noqa: E402
from mecharm_INVK_advanced_group_09 import (  # noqa: E402
    forward_kinematics, solve_waypoint, residuals, transf_to_pose, wrap_angles,
)

# ============================================================================
# LAYOUT / CALIBRATION  (mm, base frame, table at z = 0)
# ============================================================================
# The letter as drawn upright, row 0 = TOP. "X" = block. Row 0 goes to +y (robot's left).
LETTER = [
    ".X.",
    "X.X",
    "X.X",
    "XXX",
    "X.X",
    "X.X",
]
COLUMN_ORDER = [2, 0, 1]        # letter columns in placement order: far, near, then middle

BLOCK = 30.0                    # block edge length: MEASURE
COL_GAP = 4.0                   # edge gap between letter columns (radial direction)
ROW_GAP = 4.0                   # edge gap between letter rows (along y); << 40 mm limit
LETTER_CENTER = (132.0, 0.0)    # x, y of the middle column / letter centre

PICK_XY = (30.0, 160.0)         # the single hand-fed pick spot (block centre), well clear
                                # of the letter (the apex is at (132, 85))
PICK_OPEN_DIR_DEG = 90.0        # jaws open along world y when picking (tape the pick
                                # square square to the table)

JAW_AXIS = "x"                  # which tool axis the jaws open along ("x" or "y"); --check-jaw

APPROACH_MM = 55.0              # hover height above grasp / place height
PLACE_CLEARANCE_MM = 3.0        # release the block this far above the table
TRANSIT_MARGIN_MM = 10.0        # extra clearance when carrying a block over placed blocks
MIN_RADIUS_MM = 95.0            # refuse waypoints closer than this to J1 (inaccurate zone)
MAX_RADIUS_MM = 190.0           # refuse waypoints farther than this (hover reach ~196 mm)

# Fine-tuning (paste values here after practice runs; the console can also nudge them live)
PLACE_OFFSET = [0.0, 0.0]       # global x, y shift of every placement
PICK_OFFSET = [0.0, 0.0]        # global x, y shift of every pick
CELL_OFFSETS = {}               # per-cell shifts, e.g. {"R3C1": (0.0, -2.0)}

KNOWN_GRIPPER = (0, 1)          # (open_flag, close_flag): pymycobot uses 0 = open, 1 = close.
                                # Set to None to be asked (NOT during the demo: that is input)
SPEED_PCT = 35                  # send_angles speed (Lab 3 used 30)
MOVE_TIME_S = 2.5               # minimum wait per move; the arm is polled until it stops
GRIPPER_WAIT_S = 1.0
LOG_FILE = "letter_log.csv"

GRASP_Z = BLOCK / 2.0
PLACE_Z = BLOCK / 2.0 + PLACE_CLEARANCE_MM
TRANSIT_MIN_JAW_Z = 1.5 * BLOCK + TRANSIT_MARGIN_MM   # carried block bottom must clear placed ones

LOG_HEADER = lab3.LOG_HEADER + ["corr_x", "corr_y", "corr_z"]


# ============================================================================
# LETTER GEOMETRY
# ============================================================================
def build_layout():
    """Return (cells in placement order, neighbour pairs).

    Cell "R{r}C{c}" is letter row r (0 = top) and column c (0 = near the robot).
    Rows run along y (top of the letter at +y), columns run along x.
    """
    rows, cols = len(LETTER), len(LETTER[0])
    rp, cp = BLOCK + ROW_GAP, BLOCK + COL_GAP
    cx, cy = LETTER_CENTER
    cells = {}
    for r in range(rows):
        for c in range(cols):
            if LETTER[r][c] == "X":
                cells[(r, c)] = dict(name=f"R{r}C{c}", r=r, c=c,
                                     x=cx + (c - (cols - 1) / 2) * cp,
                                     y=cy + ((rows - 1) / 2 - r) * rp)
    order = [cells[(r, c)] for c in COLUMN_ORDER for r in reversed(range(rows)) if (r, c) in cells]
    if len(order) != len(cells):
        raise ValueError("COLUMN_ORDER must list every letter column once")
    assign_jaw_directions(order, cells)
    pairs = []
    for (r, c) in cells:
        for (dr, dc) in ((0, 1), (1, 0), (1, 1), (1, -1)):      # sides and diagonals
            if (r + dr, c + dc) in cells:
                pairs.append((cells[(r, c)]["name"], cells[(r + dr, c + dc)]["name"]))
    return order, pairs


def assign_jaw_directions(order, cells):
    """Open the jaws along an axis with no block already placed on either side.

    Prefer world x (jaws point along the arm, J6 stays small); fall back to world y.
    """
    placed = set()
    for cell in order:
        r, c = cell["r"], cell["c"]
        x_blocked = (r, c - 1) in placed or (r, c + 1) in placed     # neighbours along x
        y_blocked = (r - 1, c) in placed or (r + 1, c) in placed     # neighbours along y
        if not x_blocked:
            cell["open_dir"] = 0.0
        elif not y_blocked:
            cell["open_dir"] = 90.0
        else:
            raise ValueError(f"{cell['name']}: placed neighbours on both axes; change COLUMN_ORDER")
        placed.add((r, c))


def edge_gap(a, b):
    """Nearest edge to nearest edge distance between two axis-aligned square blocks."""
    gx = max(0.0, abs(a["x"] - b["x"]) - BLOCK)
    gy = max(0.0, abs(a["y"] - b["y"]) - BLOCK)
    return float(np.hypot(gx, gy))


def check_layout(cells, pairs):
    by = {c["name"]: c for c in cells}
    gaps = {(a, b): edge_gap(by[a], by[b]) for a, b in pairs}
    worst = max(gaps.items(), key=lambda kv: kv[1])
    print(f"Layout: {len(cells)} blocks. Largest neighbour edge gap {worst[1]:.1f} mm "
          f"({worst[0][0]}-{worst[0][1]}), limit 40 mm.")
    if worst[1] >= 40.0:
        raise ValueError("A neighbour gap is 40 mm or more: reduce COL_GAP / ROW_GAP")
    radii = [np.hypot(c["x"], c["y"]) for c in cells]
    print(f"Block distance from J1: {min(radii):.0f} to {max(radii):.0f} mm "
          f"(allowed {MIN_RADIUS_MM:.0f} to {MAX_RADIUS_MM:.0f})")
    for c, r in zip(cells, radii):
        if not MIN_RADIUS_MM <= r <= MAX_RADIUS_MM:
            raise ValueError(f"{c['name']}: radius {r:.0f} mm outside [{MIN_RADIUS_MM}, {MAX_RADIUS_MM}]")
    px, py = PICK_XY
    pick = dict(x=px, y=py)
    nearest = min(edge_gap(pick, c) for c in cells)
    if nearest < 40.0:
        raise ValueError(f"Pick spot is only {nearest:.0f} mm from the letter: move PICK_XY")


def draw_layout(cells):
    """Top view: placement order per cell (A, B, C = 10, 11, 12), robot base at the bottom."""
    rows, cols = len(LETTER), len(LETTER[0])
    label = {(c["r"], c["c"]): "123456789ABCDEFGH"[n] for n, c in enumerate(cells)}
    print("\nTop view (up = away from robot, left = +y = TOP of the letter):")
    for c in reversed(range(cols)):
        print("   " + " ".join(label.get((r, c), ".") for r in range(rows)))
    print("   [robot base below]\n")


# ============================================================================
# POSES AND PLANNING
# ============================================================================
def _rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def tool_rotation_world(psi):
    """Gripper pointing straight down with tool yaw psi (tool x lies along psi, tool y along psi+90)."""
    return _rz(psi) @ _rz(np.pi) @ np.diag([1.0, -1.0, -1.0])


def grasp_psi(open_dir_deg, azimuth):
    """Tool yaw that puts the jaw-opening axis along world direction open_dir_deg.

    The jaws are symmetric, so psi and psi+180 are equivalent; take the one nearest the
    arm's azimuth to keep J6 small.
    """
    base = np.deg2rad(open_dir_deg - (0.0 if JAW_AXIS == "x" else 90.0))
    return min((base, base + np.pi), key=lambda p: abs(float(wrap_angles(p - azimuth))))


def jaw_to_flange_pose(jaw_xyz, open_dir_deg):
    """Pose the IK must reach so the jaw centre lands on jaw_xyz with the given jaw direction."""
    jaw_xyz = np.asarray(jaw_xyz, dtype=float)
    psi = grasp_psi(open_dir_deg, np.arctan2(jaw_xyz[1], jaw_xyz[0]))
    R = tool_rotation_world(psi)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = jaw_xyz - lab3.TCP_OFFSET_MM * R[:, 2]      # flange sits behind the jaws
    return transf_to_pose(T)


def jaw_point(q_rad):
    """Jaw centre (mm) for six joint angles, from the Lab 3 forward kinematics."""
    T = forward_kinematics(q_rad)
    return T[:3, 3] + lab3.TCP_OFFSET_MM * T[:3, 2]


def transit_min_z(q_a, q_b, n=25):
    """Lowest jaw height along a straight joint-space move (send_angles interpolates joints)."""
    return min(float(jaw_point(q_a + s * (q_b - q_a))[2]) for s in np.linspace(0, 1, n))


def check_waypoint(wp):
    x, y, z = wp["jaw"]
    r = float(np.hypot(x, y))
    if z < lab3.MIN_JAW_Z_MM:
        raise ValueError(f"{wp['name']}: jaw z={z:.1f} mm below MIN_JAW_Z_MM")
    if not MIN_RADIUS_MM <= r <= MAX_RADIUS_MM:
        raise ValueError(f"{wp['name']}: radius {r:.0f} mm outside [{MIN_RADIUS_MM}, {MAX_RADIUS_MM}]")


def block_waypoints(index, cell, pick_off, place_off):
    """The eight waypoints for one block.

    learn=True : run the feedback correction here (hover, safe height) and remember it.
    refine=True: final touch-up at the low waypoint (only if still > threshold off).
    Waypoints after a 'learn' one reuse its correction until the next 'learn'.
    """
    px, py = PICK_XY[0] + pick_off[0], PICK_XY[1] + pick_off[1]
    cdx, cdy = CELL_OFFSETS.get(cell["name"], (0.0, 0.0))
    gx, gy = cell["x"] + place_off[0] + cdx, cell["y"] + place_off[1] + cdy
    tag = f"b{index}_{cell['name']}"
    po, co = PICK_OPEN_DIR_DEG, cell["open_dir"]
    hp, hg = GRASP_Z + APPROACH_MM, PLACE_Z + APPROACH_MM
    spec = [  # name, jaw xyz, open dir, learn, refine, gripper action
        ("pick_hover", (px, py, hp), po, True, False, None),
        ("pick_mid", (px, py, GRASP_Z + APPROACH_MM / 2), po, False, False, None),
        ("pick", (px, py, GRASP_Z), po, False, True, "close"),
        ("pick_rise", (px, py, hp), po, False, False, None),
        ("place_hover", (gx, gy, hg), co, True, False, None),
        ("place_mid", (gx, gy, PLACE_Z + APPROACH_MM / 2), co, False, False, None),
        ("place", (gx, gy, PLACE_Z), co, False, True, "open"),
        ("place_retreat", (gx, gy, hg), co, False, False, None),
    ]
    return [dict(name=f"{tag}_{n}", step=n, jaw=j, open_dir=o, tilt=0.0, learn=le, refine=rf, after=a)
            for n, j, o, le, rf, a in spec]


def plan_block(waypoints, q_prev):
    """Solve IK for each waypoint, warm-started from the previous one; add transit-height warnings."""
    q = np.asarray(q_prev, dtype=float)
    for wp in waypoints:
        check_waypoint(wp)
        wp["pose"] = jaw_to_flange_pose(wp["jaw"], wp["open_dir"])
        result = solve_waypoint(wp["pose"], q)
        wp["q"] = result.x
        wp["ik_pos_mm"], wp["ik_rot_deg"] = residuals(result)
        q = result.x
    by = {wp["step"]: wp for wp in waypoints}
    warn = []
    z = transit_min_z(by["pick_rise"]["q"], by["place_hover"]["q"])       # the carrying move
    if z < TRANSIT_MIN_JAW_Z:
        warn.append(f"carry move dips to jaw z={z:.0f} mm (< {TRANSIT_MIN_JAW_Z:.0f}); raise APPROACH_MM")
    z = transit_min_z(np.asarray(q_prev, dtype=float), by["pick_hover"]["q"])
    if z < TRANSIT_MIN_JAW_Z and np.linalg.norm(q_prev) > 1e-9:
        warn.append(f"approach move dips to jaw z={z:.0f} mm (< {TRANSIT_MIN_JAW_Z:.0f})")
    waypoints[0]["warnings"] = warn
    return waypoints, q


def plan_all(cells, pick_off, place_off):
    """Plan every block in order from the neutral pose (dry run / preview)."""
    q = np.zeros(6)
    plans = []
    for i, cell in enumerate(cells, start=1):
        wps, q = plan_block(block_waypoints(i, cell, pick_off, place_off), q)
        plans.append(wps)
    return plans


def print_summary(cells, plans):
    print(f"{'#':>2} {'cell':<6}{'place x,y (mm)':<17}{'r':>5}  {'jaws':<6}{'max IK err mm/deg':<19}"
          f"{'J6 place':>8}  notes")
    for i, (cell, wps) in enumerate(zip(cells, plans), start=1):
        pos = max(w["ik_pos_mm"] for w in wps)
        rot = max(w["ik_rot_deg"] for w in wps)
        place = next(w for w in wps if w["step"] == "place")
        notes = "; ".join(wps[0].get("warnings", [])) or "ok"
        print(f"{i:>2} {cell['name']:<6}{cell['x']:6.1f},{cell['y']:7.1f}   {np.hypot(cell['x'], cell['y']):5.0f}  "
              f"{'x' if cell['open_dir'] == 0 else 'y':<6}{pos:6.3f}/{rot:6.3f}     "
              f"{np.degrees(place['q'][5]):7.1f}   {notes}")


# ============================================================================
# ROBOT RUN
# ============================================================================
def send_and_wait(mc, q_rad, min_wait=None):
    mc.send_angles(np.degrees(q_rad).tolist(), lab3.SPEED)
    lab3.wait_for_motion(mc, min_wait)


def execute_waypoint(mc, wp, corr, writer, open_flag, close_flag):
    """Move to one waypoint, apply / update the XYZ correction, log, then grip or release.

    corr is the flange XYZ shift (mm) found at the last 'learn' waypoint; it is updated in place.
    The robot is commanded to pose + corr, and its reported coordinates are compared with pose.
    """
    target = wp["pose"]
    cmd = target.copy()
    cmd[:3] += corr
    q = solve_waypoint(cmd, wp["q"]).x if np.any(corr) else wp["q"]
    print(f">> {wp['name']}: jaw {np.round(wp['jaw'], 1)} mm, correction {np.round(corr, 1)} mm")
    send_and_wait(mc, q)
    angles, coords = lab3.read_state(mc)

    iters = 0
    if (wp["learn"] or wp["refine"]) and coords is not None:
        for _ in range(lab3.REFINE_ITERS):
            err = target[:3] - coords[:3]
            if np.linalg.norm(err) < lab3.REFINE_THRESHOLD_MM:
                break
            if np.linalg.norm(err) > lab3.REFINE_MAX_MM:
                raise RuntimeError(f"{wp['name']}: robot is {np.linalg.norm(err):.0f} mm off target, aborting")
            cmd[:3] += err
            q = solve_waypoint(cmd, q).x
            iters += 1
            print(f"   correction {iters}: {np.linalg.norm(err):.1f} mm off, re-sending")
            send_and_wait(mc, q, lab3.MOVE_TIME / 2)
            angles, coords = lab3.read_state(mc)
            if coords is None:
                break
        corr[:] = cmd[:3] - target[:3]
    elif (wp["learn"] or wp["refine"]) and not lab3.BLIND_MODE:
        print("   no coordinates from the robot: skipping correction")

    q_deg = np.degrees(q)
    angles = np.full(6, np.nan) if angles is None else angles
    if np.nanmax(np.abs(angles - q_deg), initial=0.0) > lab3.ARRIVE_TOL_DEG:
        print(f"   WARNING: a joint is {np.nanmax(np.abs(angles - q_deg)):.1f} deg from its command")
    if coords is None:
        coords, xyz_err = np.full(6, np.nan), float("nan")
    else:
        xyz_err = float(np.linalg.norm(coords[:3] - target[:3]))
        print(f"   reported xyz {np.round(coords[:3], 1)}, error vs target {xyz_err:.1f} mm")

    writer.writerow([wp["name"], *np.round(wp["jaw"], 2), wp["tilt"], *np.round(target[:3], 2),
                     *np.round(np.degrees(target[3:]), 2), *np.round(q_deg, 2),
                     round(wp["ik_pos_mm"], 4), round(wp["ik_rot_deg"], 4), iters,
                     *np.round(angles, 2), *np.round(coords, 2), round(xyz_err, 2), *np.round(corr, 2)])

    if wp["after"] is not None:
        mc.set_gripper_state(close_flag if wp["after"] == "close" else open_flag, lab3.GRIPPER_SPEED, 1)
        time.sleep(lab3.GRIPPER_WAIT)


def console(index, total, cell, pick_off, place_off):
    """Per-block prompt (practice only). Returns 'go', 'skip' or 'quit'. Offsets change in place."""
    names = {"dx": (place_off, 0), "dy": (place_off, 1), "px": (pick_off, 0), "py": (pick_off, 1)}
    while True:
        s = input(f"\nBlock {index}/{total} ({cell['name']}). Load a block on the pick spot, then "
                  "Enter=go | dx/dy/px/py <mm> | skip | q: ").strip().lower()
        if s == "":
            return "go"
        if s in ("q", "quit"):
            return "quit"
        if s == "skip":
            return "skip"
        parts = s.split()
        try:
            for k, v in zip(parts[::2], parts[1::2]):
                target, j = names[k]
                target[j] += float(v)
        except (KeyError, ValueError):
            print("   use e.g. 'dx 2 dy -1.5' (mm); keys: dx dy (place) px py (pick)")
            continue
        print(f"   place offset {np.round(place_off, 1)} mm, pick offset {np.round(pick_off, 1)} mm")


def check_jaw_axis(mc, open_flag):
    """Hover over the letter with jaws meant to open along world x and ask the operator."""
    global JAW_AXIS
    jaw = (LETTER_CENTER[0], LETTER_CENTER[1], 90.0)
    q = solve_waypoint(jaw_to_flange_pose(jaw, 0.0), np.zeros(6)).x
    send_and_wait(mc, q)
    mc.set_gripper_state(open_flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)
    ok = input("Do the open jaws line up with world X (toward / away from the base)? (y/n): ").strip().lower() == "y"
    if not ok:
        JAW_AXIS = "y" if JAW_AXIS == "x" else "x"
    print(f"JAW_AXIS = {JAW_AXIS!r}. Set this in the config before the demo.")


def run_on_robot(cells, args):
    from pymycobot import MechArm270, PI_PORT, PI_BAUD   # late import: --dry-run needs no robot

    mc = MechArm270(PI_PORT, PI_BAUD)
    time.sleep(1)
    mc.power_on()
    time.sleep(2)
    try:
        lab3.read_state(mc, tries=8)
    except RuntimeError as exc:
        print(f"\n{exc}\n")
        if input("Continue WITHOUT reading the robot (no feedback correction)? (y/n): ").strip().lower() != "y":
            raise SystemExit("Stopped. Fix the connection first (see diagnose_robot.py).")
        lab3.BLIND_MODE = True
    if not lab3.go_home(mc, args.auto):
        input("Neutral pose not reached. Enter to continue anyway, Ctrl+C to stop. ")
    open_flag, close_flag = KNOWN_GRIPPER or lab3.calibrate_gripper(mc)
    mc.set_gripper_state(open_flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)
    if args.check_jaw:
        check_jaw_axis(mc, open_flag)

    pick_off, place_off = list(PICK_OFFSET), list(PLACE_OFFSET)
    q_prev = np.zeros(6)                   # the arm starts at the neutral pose
    placed = 0
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADER)
        try:
            for i, cell in enumerate(cells, start=1):
                if i < args.start:
                    continue
                if args.auto:
                    print(f"\nLoad block {i}/{len(cells)} ({cell['name']}) on the pick spot...")
                    time.sleep(max(args.feed_delay, 0.0))
                else:
                    action = console(i, len(cells), cell, pick_off, place_off)
                    if action == "quit":
                        break
                    if action == "skip":
                        continue
                wps, q_prev_new = plan_block(block_waypoints(i, cell, pick_off, place_off), q_prev)
                for w in wps[0].get("warnings", []):
                    print(f"   WARNING: {w}")
                corr = np.zeros(3)
                for wp in wps:
                    if wp["learn"]:
                        corr[:] = 0.0              # new spot: learn its correction afresh
                    execute_waypoint(mc, wp, corr, writer, open_flag, close_flag)
                q_prev = q_prev_new
                placed += 1
        finally:
            print("\nReturning to the neutral pose...")
            lab3.go_home(mc, True)
    print(f"Done. {placed} blocks placed. Log saved to {LOG_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="plan and check only; do not connect")
    parser.add_argument("--auto", action="store_true", help="no input at all while running (use for the demo)")
    parser.add_argument("--feed-delay", type=float, default=6.0, help="seconds to load each block in --auto mode")
    parser.add_argument("--start", type=int, default=1, help="resume from this block number")
    parser.add_argument("--check-jaw", action="store_true", help="verify the jaw-opening axis on the robot first")
    args = parser.parse_args()

    lab3.SPEED, lab3.MOVE_TIME, lab3.GRIPPER_WAIT, lab3.LOG_FILE = SPEED_PCT, MOVE_TIME_S, GRIPPER_WAIT_S, LOG_FILE
    cells, pairs = build_layout()
    check_layout(cells, pairs)
    draw_layout(cells)
    plans = plan_all(cells, PICK_OFFSET, PLACE_OFFSET)     # all IK solved before the arm moves
    print_summary(cells, plans)
    if args.dry_run:
        return
    if not args.auto:
        input("\nCheck the plan above and the calibration section. Press Enter to start the robot... ")
    run_on_robot(cells, args)


if __name__ == "__main__":
    main()
