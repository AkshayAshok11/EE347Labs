"""EE 347 Lab 4, Challenge 2, Group 9: coordinated tower manipulation.

A 5-block tower is deconstructed and rebuilt in a new place. The robot and a
teammate (the "second robot") alternate:

    Deconstruct (top to bottom): robot, human, robot, human, robot
    Reconstruct (bottom to top): robot, human, robot, human, robot

so the robot moves 3 blocks each way and the human moves 2. Only inverse
kinematics is used (no drag-teaching): all poses come from the pose-error
least-squares solver in mecharm_INVK_advanced_group_09.py, which must sit in the
same folder (Lab 4 asks for earlier-lab code to be submitted too).

Flow
----
 1. Robot takes block 5 (top) from the tower      -> staging slot R1
 2. HUMAN removes block 4 and sets it aside
 3. Robot takes block 3                           -> staging slot R2
 4. HUMAN removes block 2 and sets it aside
 5. Robot takes block 1 (bottom)                  -> staging slot R3
 6. Robot places a block as the new foundation    (from R1)
 7. HUMAN places block 2 on the new tower
 8. Robot places the 3rd layer                    (from R2)
 9. HUMAN places block 4
10. Robot places the top layer                    (from R3)

Usage
-----
    python3 challenge_tower_group_09.py --dry-run   # IK only, no robot
    python3 challenge_tower_group_09.py             # run on the robot (Pi)
    python3 challenge_tower_group_09.py --auto      # no Enter between robot moves
                                                    # (human steps still wait)

EDIT THE "LAYOUT" SECTION BEFORE RUNNING ON THE ROBOT.
"""

import argparse
import csv
import time

import numpy as np

import mecharm_INVK_advanced_group_09 as adv
from mecharm_INVK_advanced_group_09 import (
    GRIPPER_SPEED, GRIPPER_WAIT, LOG_HEADER, calibrate_gripper, check_waypoint,
    go_home, jaw_to_flange_pose, move_and_log, pause, print_plan, read_state,
    residuals, solve_waypoint,
)

# ============================================================================
# LAYOUT  (EDIT: mm, robot base frame, table surface at z = 0)
# ============================================================================
BLOCK_SIZE_MM = 38.1            # 1.5 inch cubes (1.5 * 25.4)
N_BLOCKS = 5
TOWER_XY = (130.0, -100.0)      # original tower centre
REBUILD_XY = (130.0, 100.0)     # new tower centre
# Staging slots (table level) for the three blocks the robot removes. The
# robot picks them up again from here during reconstruction. Spaced 55 mm
# apart (centre to centre) so the open jaws clear the neighbouring block.
STAGING_XY = [(165.0, -55.0), (165.0, 0.0), (165.0, 55.0)]

APPROACH_MM = 40.0              # hover above a grasp / release height
PLACE_CLEARANCE_MM = 3.0        # release this far above the block below
TRANSIT_TILT_DEG = 0.0          # tilt for all moves (0 = tool straight down)
# Tilt tried (in order) if a waypoint is unreachable with the tool vertical.
FALLBACK_TILTS_DEG = [-20.0, -35.0, -45.0]

# ============================================================================
# STEP SEQUENCE
# ============================================================================
def block_center_z(layer):
    """Height of the centre of block number `layer` (1 = bottom)."""
    return (layer - 0.5) * BLOCK_SIZE_MM


def robot_pick_place(label, src_xy, src_z, dst_xy, dst_z):
    """Hover/grasp/rise over the source, then hover/release/retreat at the target."""
    up = APPROACH_MM
    mk = lambda n, xy, z, after=None, refine=False: dict(
        kind="move", name=f"{label}_{n}", jaw=(xy[0], xy[1], z), tilt=TRANSIT_TILT_DEG,
        refine=refine, after=after)
    return [
        mk("pick_hover", src_xy, src_z + up),
        mk("pick", src_xy, src_z, "close", refine=True),
        mk("pick_rise", src_xy, src_z + up),
        mk("place_hover", dst_xy, dst_z + up),
        mk("place", dst_xy, dst_z, "open", refine=True),
        mk("place_retreat", dst_xy, dst_z + up),
    ]


def human_step(message):
    return [dict(kind="human", name="human", message=message)]


def build_steps():
    """Return the whole task as an ordered list of robot-move and human steps."""
    steps = []
    # --- deconstruction: robot takes layers 5, 3, 1; human takes 4 and 2 ---
    steps += robot_pick_place("decon_L5", TOWER_XY, block_center_z(5), STAGING_XY[0], BLOCK_SIZE_MM / 2)
    steps += human_step("HUMAN: remove block 4 from the tower and put it aside")
    steps += robot_pick_place("decon_L3", TOWER_XY, block_center_z(3), STAGING_XY[1], BLOCK_SIZE_MM / 2)
    steps += human_step("HUMAN: remove block 2 from the tower and put it aside")
    steps += robot_pick_place("decon_L1", TOWER_XY, block_center_z(1), STAGING_XY[2], BLOCK_SIZE_MM / 2)
    # --- reconstruction: robot places layers 1, 3, 5; human places 2 and 4 ---
    place = lambda layer: block_center_z(layer) + PLACE_CLEARANCE_MM
    steps += robot_pick_place("rebuild_L1", STAGING_XY[0], BLOCK_SIZE_MM / 2, REBUILD_XY, place(1))
    steps += human_step("HUMAN: place block 2 on the new tower, edges aligned")
    steps += robot_pick_place("rebuild_L3", STAGING_XY[1], BLOCK_SIZE_MM / 2, REBUILD_XY, place(3))
    steps += human_step("HUMAN: place block 4 on the new tower, edges aligned")
    steps += robot_pick_place("rebuild_L5", STAGING_XY[2], BLOCK_SIZE_MM / 2, REBUILD_XY, place(5))
    return steps


# ============================================================================
# PLANNING
# ============================================================================
def solve_with_fallback(wp, q_prev):
    """Solve IK; if the vertical tool cannot reach, try the fallback tilts."""
    for tilt in [wp["tilt"]] + FALLBACK_TILTS_DEG:
        pose = jaw_to_flange_pose(wp["jaw"], tilt)
        try:
            result = solve_waypoint(pose, q_prev)
        except RuntimeError:
            continue
        wp["tilt"], wp["pose"] = tilt, pose
        return result
    raise RuntimeError(f"{wp['name']}: unreachable at jaw {np.round(wp['jaw'], 1)} mm "
                       f"(radius {np.hypot(*wp['jaw'][:2]):.0f} mm, z {wp['jaw'][2]:.0f} mm)")


def match_hover_tilts(steps):
    """Give each hover/rise/retreat the same tilt as the grasp or release it serves.

    The grasp/release waypoint (refine=True) gets the least tilt that is
    reachable; its neighbours then use that tilt so the wrist does not swing
    while the jaws are near the blocks.
    """
    for i, st in enumerate(steps):
        if st["kind"] != "move" or not st["refine"]:
            continue
        for tilt in [st["tilt"]] + FALLBACK_TILTS_DEG:
            try:
                solve_waypoint(jaw_to_flange_pose(st["jaw"], tilt), np.zeros(6))
            except RuntimeError:
                continue
            st["tilt"] = tilt
            break
        stem = st["name"].rsplit("_", 1)[0]           # e.g. decon_L5 + pick
        phase = st["name"].rsplit("_", 1)[1]          # pick or place
        for other in steps:
            if other["kind"] == "move" and other["name"].startswith(f"{stem}_{phase}"):
                other["tilt"] = st["tilt"]
    return steps


def plan(steps):
    """Solve IK for every robot move in order, warm-starting from the last one."""
    match_hover_tilts(steps)
    q_prev = np.zeros(6)
    for st in steps:
        if st["kind"] != "move":
            continue
        check_waypoint(st)
        result = solve_with_fallback(st, q_prev)
        st["q"] = result.x
        st["ik_pos_mm"], st["ik_rot_deg"] = residuals(result)
        q_prev = result.x
    return steps


# ============================================================================
# EXECUTION
# ============================================================================
def run_on_robot(steps, auto):
    from pymycobot import MechArm270, PI_PORT, PI_BAUD

    mc = MechArm270(PI_PORT, PI_BAUD)
    time.sleep(1)
    mc.power_on()
    time.sleep(2)
    try:
        read_state(mc, tries=8)
    except RuntimeError as exc:
        print(f"\n{exc}\n")
        if input("Continue WITHOUT reading the robot? (y/n): ").strip().lower() != "y":
            raise SystemExit("Stopped. Fix the connection first.")
        adv.BLIND_MODE = True
    pause("Go to the neutral pose first", auto)
    if not go_home(mc, auto):
        input("Neutral pose not reached. Enter to continue anyway, Ctrl+C to stop. ")
    open_flag, close_flag = calibrate_gripper(mc)
    mc.set_gripper_state(open_flag, GRIPPER_SPEED, 1)
    time.sleep(GRIPPER_WAIT)

    with open("tower_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADER)
        try:
            for st in steps:
                if st["kind"] == "human":
                    input(f"\n*** {st['message']}  [Enter when done] ")
                else:
                    move_and_log(mc, st, auto, writer, open_flag, close_flag)
        finally:
            print("\nReturning to the neutral pose...")
            go_home(mc, True)
    print("Done. Log saved to tower_log.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="solve and print the plan; do not connect")
    parser.add_argument("--auto", action="store_true", help="no Enter between robot moves")
    args = parser.parse_args()

    steps = plan(build_steps())
    print_plan([s for s in steps if s["kind"] == "move"])
    if args.dry_run:
        return
    pause("Check the plan above and the LAYOUT section. Start the robot", False)
    run_on_robot(steps, args.auto)


if __name__ == "__main__":
    main()