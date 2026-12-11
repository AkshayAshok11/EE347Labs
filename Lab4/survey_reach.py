"""Measure how far the mechArm can really reach, by hand. READ-ONLY: the program never moves the arm.

The servos are released so you can move the arm by hand. At each spot press Enter and the
program records the arm's own reported position, how far the gripper is tilted from straight
down, and how far from the base axis (J1) the jaws are. This is for MEASURING the limits only;
do not use the recorded poses as waypoints (drag-teaching is not allowed for the challenges).

    python3 survey_reach.py

SAFETY: the arm drops when the servos release. Hold it with one hand BEFORE pressing Enter at
the first prompt, and never force it past where it stops easily.

What to record (hold the gripper pointing straight down, jaw tips at about the height of a
cube on the table, i.e. 10-25 mm):
  * as FAR from the base as it goes comfortably: straight ahead, and 45 degrees left and right
  * as CLOSE to the base as it goes before the gripper touches the base
Then tilt the gripper outward 10 and 20 degrees and record the far limit again.
Type a note (for example "far, straight ahead") before pressing Enter, or just press Enter.
Type q to finish. Results go to reach_survey.csv.
"""

import csv
import time

import numpy as np

import mecharm_INVK_advanced_group_09 as lab3

JAW_OFFSET_MM = 60.0              # flange -> jaw centre (same as TCP_OFFSET_MM in the letter script)


def main():
    from pymycobot import MechArm270, PI_PORT, PI_BAUD

    mc = MechArm270(PI_PORT, PI_BAUD)
    time.sleep(1)
    input("Hold the arm with one hand, then press Enter to release the servos... ")
    mc.release_all_servos()
    time.sleep(1)

    rows = []
    while True:
        note = input("\nMove the arm by hand. Note (optional), Enter = record, q = finish: ").strip()
        if note.lower() == "q":
            break
        angles = coords = None
        for _ in range(10):
            angles, coords = mc.get_angles(), mc.get_coords()
            if isinstance(angles, (list, tuple)) and len(angles) == 6 and isinstance(coords, (list, tuple)) and len(coords) == 6:
                break
            time.sleep(0.3)
        else:
            print("   could not read the arm, try again")
            continue
        q = np.radians(angles)
        T = lab3.forward_kinematics(q)
        axis = T[:3, 2]                                       # tool axis (jaws are along +z of the tool)
        tilt = float(np.degrees(np.arccos(np.clip(-axis[2], -1, 1))))
        jaw = T[:3, 3] + JAW_OFFSET_MM * axis
        radius = float(np.hypot(jaw[0], jaw[1]))
        model_gap = float(np.linalg.norm(T[:3, 3] - np.array(coords[:3])))
        beyond = [i + 1 for i in range(6)
                  if not np.degrees(lab3.JOINT_LOWER_RAD[i]) - 1 <= angles[i] <= np.degrees(lab3.JOINT_UPPER_RAD[i]) + 1]
        print(f"   jaw {np.round(jaw, 0)} mm, {radius:.0f} mm from the base axis, tilt {tilt:.1f} deg from vertical")
        print(f"   joints {np.round(angles, 1)}; model vs robot position gap {model_gap:.1f} mm"
              + (f"; JOINT(S) {beyond} BEYOND the code's limits" if beyond else ""))
        rows.append([note, *np.round(jaw, 1), round(radius, 1), round(tilt, 1), *np.round(angles, 2),
                     *np.round(coords, 1), round(model_gap, 2)])

    mc.power_on()                                              # holds the arm again
    with open("reach_survey.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["note", "jaw_x", "jaw_y", "jaw_z", "radius", "tilt_deg"] + [f"j{i}" for i in range(1, 7)]
                   + ["x", "y", "z", "rx", "ry", "rz", "model_gap_mm"])
        w.writerows(rows)
    low = [r for r in rows if r[3] <= 40]
    flat = [r for r in low if r[5] <= 5]
    print(f"\n{len(rows)} poses saved to reach_survey.csv")
    if flat:
        print(f"Gripper within 5 deg of vertical, jaws at table height: "
              f"closest {min(r[4] for r in flat):.0f} mm, farthest {max(r[4] for r in flat):.0f} mm from the base axis "
              f"(the letter code currently assumes about 100 to 208 mm)")
    for lo, hi in ((5, 15), (15, 30)):
        band = [r for r in low if lo < r[5] <= hi]
        if band:
            print(f"Tilted {lo}-{hi} deg: farthest {max(r[4] for r in band):.0f} mm")
    print("Send me reach_survey.csv (or the numbers above).")


if __name__ == "__main__":
    main()
