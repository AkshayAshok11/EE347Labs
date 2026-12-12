"""EE 347 Lab 4, Challenge 1 (Group 9): build a 12-block "A" with the mechArm 270.

The letter lies SIDEWAYS (top view, robot base at the bottom, +x = away from the robot,
+y = left). The letter's apex points to the robot's RIGHT (-y):

    far (+x)   F4 F3 F2 F1 F0        <- far row, 5 blocks (gripper tilted outward)
                     MB    CA        <- middle bar (between F2/N2) and top cap (between F0/N0)
    near       N4 N3 N2 N1 N0        <- near row, 5 blocks
    (robot base below)              left (+y) = letter BOTTOM ... right (-y) = letter TOP

    Rows: 5 blocks each. Cap: 1. Middle bar: 1. Total 12 (bonus +10 if the blind read passes).
    Blocks are 1.5 in (38.1 mm) cubes.
    Tell the TA: the BOTTOM of the letter is the side on the robot's LEFT (the +y end).

Method
------
* Inverse kinematics only: every waypoint is solved with the Lab 3 pose-error IK
  (mecharm_INVK_advanced_group_09.py) and sent with send_angles. No drag-teaching.
* Pick-and-place per block: hover -> descend -> close -> rise -> hover over target ->
  descend -> open -> retreat. The position error measured at
  each hover point is built into the descent (no shifting at the bottom). Every move is logged
  to CSV and the arm returns to the neutral pose after each block.
* Placement order: far row, near row (each from the -y end toward the pick side), then the
  cap, then the middle bar.
* Gripper yaw is set per block so the open jaws never straddle a neighbour:
    row blocks     (neighbours along y) -> jaws open along world x
    cap and middle (neighbours along x) -> jaws open along world y
  Blocks are cubes, so rotating one in the gripper does not matter.
* Blocks are hand-fed at ONE pick spot (the allowed alternative strategy), or taken
  from PICK_SLOTS if you fill that list in.

Usage (needs mecharm_INVK_advanced_group_09.py in the same folder)
-----
    python3 challenge_letter_group_09.py --dry-run      # plan + checks, no robot
    python3 challenge_letter_group_09.py --check-jaw    # on robot: verify the jaw axis first
    python3 challenge_letter_group_09.py                # on robot, console between blocks
    python3 challenge_letter_group_09.py --auto --feed-delay 6   # hands-off run (6 s to load)
    python3 challenge_letter_group_09.py --start 5      # resume from block 5
    python3 challenge_letter_group_09.py --start 11 --stop 11   # place only block 11

EDIT THE "LAYOUT / CALIBRATION" SECTION BEFORE RUNNING ON THE ROBOT.
"""

import argparse
import csv
import time

import numpy as np

import mecharm_INVK_advanced_group_09 as lab3
from mecharm_INVK_advanced_group_09 import (
    forward_kinematics, residuals, solve_waypoint, transf_to_pose, wrap_angles,
)

# ============================================================================
# LAYOUT / CALIBRATION  (mm, base frame, table at z = 0)
# ============================================================================
BLOCK = 38.1                    # block edge length (1.5 in)
COL_GAP = 10.0                  # edge gap between the cap / middle bar and the two rows
ROW_GAP = 6.0                   # edge gap between blocks within a row (<< 40 mm limit)
# Reach note: with a vertical gripper the arm reaches only ~200 mm from J1 at hover height, and the
# jaws cannot go closer than ~100 mm to J1 (they touch the base; measured by hand with
# survey_reach.py). The far row is therefore placed with the gripper tilted outward by
# FAR_TILT_DEG (~233 mm reach at 15 deg; measured ~244 mm at 18 deg). A tilted block is released
# slightly tipped and rocks flat, moving outward by tilt_settle_mm(); the target is pulled in by
# that much and the release height is raised so the lowest corner clears the table.
# The near row's inner edge is ~93 mm from J1.
FAR_TILT_DEG = 15.0
FAR_UNTILTED = ("F0", "F1", "F2", "F3", "F4")   # far-row blocks placed with the gripper vertical
FAR_X = {}                      # per-block x (mm) for far-row blocks, e.g. {"F1": 190.0, "F2": 195.0}.
                                # Missing blocks use the row's x. A vertical gripper reaches only
                                # ~195 mm from J1, so these must be small enough to be in reach.
                                # The middle bar (block 12) is always centred between F2 and N2.
LETTER_CENTER = (160.1, 0.0)    # x, y of the letter centre (the crossbar centre)

PICK_XY = (105.0, 150.0)        # the single hand-fed pick spot (block centre)
PICK_SLOTS = []                 # optional: [(x, y), ...] one pre-loaded block per slot
PICK_OPEN_DIR_DEG = 90.0        # jaws open along world y when picking

JAW_AXIS = "x"                  # which tool axis the jaws open along ("x" or "y"); --check-jaw
OUTER_OPEN_DIR_DEG = 0.0        # column blocks (neighbours along y): jaws open along x
BAR_OPEN_DIR_DEG = 90.0         # crossbar blocks (neighbours along x): jaws open along y

TCP_OFFSET_MM = 60.0            # flange -> jaw centre; LOWER this if the grip is too high
APPROACH_MM = 47.0              # hover height above grasp / place height
PLACE_CLEARANCE_MM = 3.0        # release the block this far above the table
TRANSIT_MARGIN_MM = 8.0         # extra clearance when carrying a block over placed blocks
MIN_RADIUS_MM = 75.0            # refuse waypoints closer than this to J1 (singularity zone)
MAX_RADIUS_MM = 199.0           # refuse waypoints farther than this (vertical-gripper reach)
TILT_MAX_RADIUS_MM = 230.0      # same limit for tilted (far row) waypoints

# Fine-tuning (paste values here after practice runs; the console can also nudge them live)
PLACE_OFFSET = [0.0, 0.0]       # global x, y shift of every placement
PICK_OFFSET = [0.0, 0.0]        # global x, y shift of every pick
CELL_OFFSETS = {"CA": (4.0, 0.0)}              # per-cell shifts, e.g. {"F3": (0.0, -2.0), "MB": (1.0, 0.0)}

KNOWN_GRIPPER = (0, 1)          # (open_flag, close_flag) once known, e.g. (0, 1); None = ask
SPEED_PCT = 35                  # send_angles speed (Lab 3 used 30)
MOVE_TIME_S = 2.5               # minimum wait per move; the arm is polled until it stops
GRIPPER_WAIT_S = 1.0
GRIPPER_OPEN_VALUE = None       # None = normal open command. Set to 100 (or what test_gripper.py
                                # found widest) to open with set_gripper_value instead
MAX_CORRECTION_MM = 12.0        # ignore a hover error larger than this (bad reading)
ADJUST_TOL_MM = 1.0             # hover adjustment stops once the arm reports it is this close
ADJUST_ITERS = 3                # at most this many small adjustments at each hover point
LOG_FILE = "letter_log.csv"

GRASP_Z = BLOCK / 2.0
PLACE_Z = BLOCK / 2.0 + PLACE_CLEARANCE_MM
TRANSIT_MIN_JAW_Z = 1.5 * BLOCK + TRANSIT_MARGIN_MM   # carried block bottom must clear placed ones

# ============================================================================
# LETTER GEOMETRY
# ============================================================================
def build_layout():
    """Return (cells in placement order, neighbour pairs).

    F = far row (+x side), N = near row (-x side). Index 0..4 runs along +y, so index 0 is the
    letter's apex (-y end). CA is the cap between F0/N0, MB the middle bar between F2/N2.
    """
    rp, cp = BLOCK + ROW_GAP, BLOCK + COL_GAP
    cx, cy = LETTER_CENTER
    cells = {}
    for r in range(5):
        y = cy + (r - 2) * rp
        for s, x in (("F", cx + cp), ("N", cx - cp)):
            cells[f"{s}{r}"] = dict(name=f"{s}{r}", x=x, y=y, group="outer", open_dir=OUTER_OPEN_DIR_DEG,
                                  tilt=-FAR_TILT_DEG if s == "F" and f"{s}{r}" not in FAR_UNTILTED else 0.0)
            if s == "F" and f"{s}{r}" in FAR_X:
                cells[f"{s}{r}"]["x"] = FAR_X[f"{s}{r}"]
    for name, r in (("CA", 0), ("MB", 2)):
        cells[name] = dict(name=name, x=cx, y=cy + (r - 2) * rp, group="bar", open_dir=BAR_OPEN_DIR_DEG, tilt=0.0)
    cells["MB"]["x"] = (cells["F2"]["x"] + cells["N2"]["x"]) / 2.0     # centred between blocks 3 and 8
    order = [f"F{r}" for r in range(5)] + [f"N{r}" for r in range(5)] + ["CA", "MB"]
    pairs = [(f"{s}{r}", f"{s}{r + 1}") for s in "FN" for r in range(4)]
    pairs += [("F0", "CA"), ("N0", "CA"), ("F2", "MB"), ("N2", "MB")]
    return [cells[n] for n in order], pairs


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
    place = {c["name"]: (c["x"] + PLACE_OFFSET[0] + CELL_OFFSETS.get(c["name"], (0.0, 0.0))[0],
                         c["y"] + PLACE_OFFSET[1] + CELL_OFFSETS.get(c["name"], (0.0, 0.0))[1]) for c in cells}
    names = list(place)
    for i, a in enumerate(names):                     # two blocks may never occupy the same spot
        for b in names[i + 1:]:
            if abs(place[a][0] - place[b][0]) < BLOCK and abs(place[a][1] - place[b][1]) < BLOCK:
                raise ValueError(f"{a} and {b} would overlap (blocks are {BLOCK} mm wide): "
                                 f"{a} at {np.round(place[a], 1)}, {b} at {np.round(place[b], 1)}")
    for c in cells:
        r = np.hypot(c["x"], c["y"])
        limit = TILT_MAX_RADIUS_MM if c["tilt"] else MAX_RADIUS_MM
        if not MIN_RADIUS_MM <= r <= limit:
            raise ValueError(f"{c['name']}: radius {r:.0f} mm outside [{MIN_RADIUS_MM}, {limit}]")


def draw_layout(cells):
    """Top-view preview: digits are placement order (A, B, C = 10, 11, 12), robot base at the bottom."""
    sx, sy = 6.0, 12.0
    xs = [c["x"] for c in cells]
    ys = [c["y"] for c in cells]
    xmin, xmax = min(xs) - BLOCK / 2, max(xs) + BLOCK / 2
    ymin, ymax = min(ys) - BLOCK / 2, max(ys) + BLOCK / 2
    w, h = int((ymax - ymin) / sx) + 1, int((xmax - xmin) / sy) + 1
    canvas = [[" "] * w for _ in range(h)]
    for n, c in enumerate(cells, start=1):
        ch = "123456789ABC"[n - 1] if n <= 12 else "+"
        for xx in np.arange(c["x"] - BLOCK / 2 + 1, c["x"] + BLOCK / 2, sy / 2):
            for yy in np.arange(c["y"] - BLOCK / 2 + 1, c["y"] + BLOCK / 2, sx / 2):
                canvas[int((xmax - xx) / sy)][int((ymax - yy) / sx)] = ch
    print("\nTop view (up = away from robot, left = +y):")
    for row in canvas:
        print("   " + "".join(row))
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


def jaw_to_flange_pose(jaw_xyz, open_dir_deg, tilt_deg=0.0):
    """Pose the IK must reach so the jaw centre lands on jaw_xyz with the given jaw direction."""
    jaw_xyz = np.asarray(jaw_xyz, dtype=float)
    psi = grasp_psi(open_dir_deg, np.arctan2(jaw_xyz[1], jaw_xyz[0]))
    R = tool_rotation_world(psi)
    if tilt_deg:                                  # negative = jaws swung outward (Lab 3 convention)
        az = np.arctan2(jaw_xyz[1], jaw_xyz[0])
        k = np.array([np.sin(az), -np.cos(az), 0.0])         # horizontal axis across the radius
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        a = np.deg2rad(-tilt_deg)
        R = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ R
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
    limit = TILT_MAX_RADIUS_MM if wp["tilt"] else MAX_RADIUS_MM
    if not MIN_RADIUS_MM <= r <= limit:
        raise ValueError(f"{wp['name']}: radius {r:.0f} mm outside [{MIN_RADIUS_MM}, {limit}]")


def pick_xy(index, offset):
    base = PICK_SLOTS[index - 1] if PICK_SLOTS else PICK_XY
    return base[0] + offset[0], base[1] + offset[1]


def tilt_settle_mm(tilt_deg):
    """How far a block tipped by tilt_deg moves outward as it rocks flat after release."""
    t = np.deg2rad(abs(tilt_deg))
    return BLOCK / 2.0 * (1.0 - np.cos(t) + np.sin(t))


def tilted_place_z(tilt_deg):
    """Release height (jaw z) at which the lowest corner of a tipped block is 2 mm off the table."""
    t = np.deg2rad(abs(tilt_deg))
    return max(PLACE_Z, BLOCK / 2.0 * (np.cos(t) + np.sin(t)) + 2.0)


def block_waypoints(index, cell, pick_off, place_off):
    """The seven waypoints for one block, as dicts compatible with lab3.move_and_log."""
    px, py = pick_xy(index, pick_off)
    cdx, cdy = CELL_OFFSETS.get(cell["name"], (0.0, 0.0))
    gx, gy = cell["x"] + place_off[0] + cdx, cell["y"] + place_off[1] + cdy
    tilt = cell["tilt"]
    pz = PLACE_Z
    if tilt:                                    # allow for the block rocking flat after release
        k = 1.0 - tilt_settle_mm(tilt) / np.hypot(gx, gy)
        gx, gy = gx * k, gy * k
        pz = tilted_place_z(tilt)
    tag = f"b{index}_{cell['name']}"
    po, co = PICK_OPEN_DIR_DEG, cell["open_dir"]
    spec = [
        ("pick_hover", (px, py, GRASP_Z + APPROACH_MM), po, False, None, 0.0),
        ("pick", (px, py, GRASP_Z), po, False, "close", 0.0),
        ("pick_rise", (px, py, GRASP_Z + APPROACH_MM), po, False, None, 0.0),
        ("place_hover", (gx, gy, pz + APPROACH_MM), co, False, None, tilt),
        ("place", (gx, gy, pz), co, False, "open", tilt),
        ("place_retreat", (gx, gy, pz + APPROACH_MM), co, False, None, tilt),
    ]
    return [dict(name=f"{tag}_{n}", jaw=j, open_dir=o, tilt=t, refine=r, after=a)
            for n, j, o, r, a, t in spec]


def plan_block(waypoints, q_prev):
    """Solve IK for each waypoint, warm-started from the previous one; add transit-height warnings."""
    q = np.asarray(q_prev, dtype=float)
    first_q = None
    for wp in waypoints:
        check_waypoint(wp)
        wp["pose"] = jaw_to_flange_pose(wp["jaw"], wp["open_dir"], wp["tilt"])
        result = solve_waypoint(wp["pose"], q)
        wp["q"] = result.x
        wp["ik_pos_mm"], wp["ik_rot_deg"] = residuals(result)
        q = result.x
        first_q = result.x if first_q is None else first_q
    by = {wp["name"].split("_", 2)[2]: wp for wp in waypoints}
    wp_warn = []
    for a, b in (("pick_rise", "place_hover"),):           # the carrying move
        z = transit_min_z(by[a]["q"], by[b]["q"])
        if z < TRANSIT_MIN_JAW_Z:
            wp_warn.append(f"carry move dips to jaw z={z:.0f} mm (< {TRANSIT_MIN_JAW_Z:.0f}); raise APPROACH_MM")
    z = transit_min_z(np.asarray(q_prev, dtype=float), first_q)
    if z < TRANSIT_MIN_JAW_Z and np.linalg.norm(q_prev) > 1e-9:
        wp_warn.append(f"approach move dips to jaw z={z:.0f} mm (< {TRANSIT_MIN_JAW_Z:.0f})")
    waypoints[0]["warnings"] = wp_warn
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
    print(f"{'#':>2} {'cell':<5}{'place x,y (mm)':<18}{'max IK err mm/deg':<20}{'J6 at place':>12}  notes")
    for i, (cell, wps) in enumerate(zip(cells, plans), start=1):
        pos = max(w["ik_pos_mm"] for w in wps)
        rot = max(w["ik_rot_deg"] for w in wps)
        j6 = np.degrees(wps[4]["q"][5])
        notes = "; ".join(wps[0].get("warnings", [])) or "ok"
        print(f"{i:>2} {cell['name']:<5}{cell['x']:7.1f},{cell['y']:7.1f}   {pos:6.3f}/{rot:6.3f}      "
              f"{j6:9.1f}    {notes}")


# ============================================================================
# ROBOT RUN
# ============================================================================
def console(index, total, cell, pick_off, place_off, load_reminder):
    """Per-block prompt. Returns 'go', 'skip' or 'quit'. Offsets are changed in place."""
    names = {"dx": (place_off, 0), "dy": (place_off, 1), "px": (pick_off, 0), "py": (pick_off, 1)}
    while True:
        msg = f"\nBlock {index}/{total} ({cell['name']}). "
        msg += "Load a block on the pick spot, then " if load_reminder else ""
        s = input(msg + "Enter=go | dx/dy/px/py <mm> | skip | home | q: ").strip().lower()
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
    mc.send_angles(np.degrees(q).tolist(), lab3.SPEED)
    lab3.wait_for_motion(mc)
    mc.set_gripper_state(open_flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)
    ok = input("Do the open jaws line up with world X (toward / away from the base)? (y/n): ").strip().lower() == "y"
    if not ok:
        JAW_AXIS = "y" if JAW_AXIS == "x" else "x"
    print(f"JAW_AXIS = {JAW_AXIS!r}. Set this in the config to skip --check-jaw next time.")


def adjust_at_hover(mc, wp):
    """Nudge the arm at a hover point until it reports it is on target; return the total correction."""
    correction = np.zeros(3)
    for attempt in range(ADJUST_ITERS + 1):
        _, coords = lab3.read_state(mc)
        if coords is None:
            print("   no position reading: not adjusting")
            break
        error = wp["pose"][:3] - coords[:3]
        size = float(np.linalg.norm(error))
        print(f"   {wp['name']}: off by {size:.1f} mm (x, y, z to add: {np.round(error, 1)})")
        if size <= ADJUST_TOL_MM or attempt == ADJUST_ITERS:
            break
        if size > MAX_CORRECTION_MM:
            print("   error too large to trust: not adjusting further")
            break
        target = wp["pose"].copy()
        target[:3] += correction + error
        try:
            q = solve_waypoint(target, wp["q"]).x
        except RuntimeError:
            print("   adjusted point is out of reach: not adjusting further")
            break
        correction = correction + error
        mc.send_angles(np.degrees(q).tolist(), lab3.SPEED)
        lab3.wait_for_motion(mc, 1.0)
    return correction


def run_block(mc, waypoints, writer, open_flag, close_flag):
    """Pick and place one block, adjusting only while hovering (just before pick / placement).

    The correction found at each hover point is built into the following descent and rise, so
    there is no re-positioning at the bottom.
    """
    correction = np.zeros(3)
    for wp in waypoints:
        hover = wp["name"].endswith("_hover")
        if not hover and np.any(correction):
            target = wp["pose"].copy()
            target[:3] += correction
            try:
                wp["q"] = solve_waypoint(target, wp["q"]).x
            except RuntimeError:
                print(f"   {wp['name']}: corrected point out of reach, using the planned one")
        lab3.move_and_log(mc, wp, True, writer, open_flag, close_flag)
        if hover:
            correction = adjust_at_hover(mc, wp)


class WideOpenGripper:
    """Wraps the robot so every 'open' command uses set_gripper_value(GRIPPER_OPEN_VALUE)."""

    def __init__(self, mc, open_flag):
        self._mc, self._open_flag = mc, open_flag

    def __getattr__(self, name):
        return getattr(self._mc, name)

    def set_gripper_state(self, flag, speed, *args):
        if flag == self._open_flag and GRIPPER_OPEN_VALUE is not None:
            return self._mc.set_gripper_value(GRIPPER_OPEN_VALUE, speed)
        return self._mc.set_gripper_state(flag, speed, *args)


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
    mc = WideOpenGripper(mc, open_flag)
    mc.set_gripper_state(open_flag, lab3.GRIPPER_SPEED, 1)
    time.sleep(lab3.GRIPPER_WAIT)
    if args.check_jaw:
        check_jaw_axis(mc, open_flag)

    pick_off, place_off = list(PICK_OFFSET), list(PLACE_OFFSET)
    q_prev = np.zeros(6)                   # every block starts from the neutral pose
    placed = 0
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(lab3.LOG_HEADER)
        try:
            for i, cell in enumerate(cells, start=1):
                if i < args.start:
                    continue
                if i > args.stop:
                    break
                single = not PICK_SLOTS
                if args.auto:
                    if single:
                        print(f"\nLoad block {i}/{len(cells)} on the pick spot...")
                        time.sleep(max(args.feed_delay, 0.0))
                else:
                    action = console(i, len(cells), cell, pick_off, place_off, single)
                    if action == "quit":
                        break
                    if action == "skip":
                        continue
                wps, _ = plan_block(block_waypoints(i, cell, pick_off, place_off), q_prev)
                for w in wps[0].get("warnings", []):
                    print(f"   WARNING: {w}")
                run_block(mc, wps, writer, open_flag, close_flag)
                if not lab3.go_home(mc, True):         # back to neutral after every block
                    input("Neutral pose not reached. Enter to continue anyway, Ctrl+C to stop. ")
                placed += 1
        finally:
            print("\nReturning to the neutral pose...")
            lab3.go_home(mc, True)
    print(f"Done. {placed} blocks placed. Log saved to {LOG_FILE}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="plan and check only; do not connect")
    parser.add_argument("--auto", action="store_true", help="no console between blocks")
    parser.add_argument("--feed-delay", type=float, default=6.0, help="seconds to load each block in --auto mode")
    parser.add_argument("--start", type=int, default=1, help="resume from this block number")
    parser.add_argument("--stop", type=int, default=99, help="stop after this block number (test one block)")
    parser.add_argument("--check-jaw", action="store_true", help="verify the jaw-opening axis on the robot first")
    args = parser.parse_args()

    lab3.SPEED, lab3.MOVE_TIME, lab3.GRIPPER_WAIT, lab3.LOG_FILE = SPEED_PCT, MOVE_TIME_S, GRIPPER_WAIT_S, LOG_FILE
    lab3.TCP_OFFSET_MM = TCP_OFFSET_MM
    cells, pairs = build_layout()
    check_layout(cells, pairs)
    draw_layout(cells)
    plans = plan_all(cells, PICK_OFFSET, PLACE_OFFSET)     # all IK solved before the arm moves
    print_summary(cells, plans)
    if args.dry_run:
        return
    input("\nCheck the plan above and the calibration section. Press Enter to start the robot... ")
    run_on_robot(cells, args)


if __name__ == "__main__":
    main()
