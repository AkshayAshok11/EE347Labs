"""EE 347 Lab 4: reach probe for the mechArm 270 (drag teaching, no motion commands).

The servos are released, so YOU move the arm by hand. At each pose press Enter and the
script records joint angles, the robot's reported coordinates, and (if the Lab 3 module is
found) the jaw-centre position and gripper tilt from the Lab 3 forward kinematics.

What to probe (hold the gripper pointing STRAIGHT DOWN every time, as in the challenge):
  1. Reach along the centre line (y = 0), as far out as the arm goes, at HOVER height
     and at GRASP height.
  2. Same at the sides: swing J1 to about +60 and -60 degrees, reach out as far as it goes.
  3. A few points at the NEAR end too (where the arm gets inaccurate / folds up).
  Also try one pose where you let the gripper tilt a little, to see how much reach it buys.

Heights (jaw centre above the table, mm): HOVER ~70, GRASP ~15 (block 30 mm).
Tip: use a block or ruler to hold the jaw at the right height, and a ruler on the table
to measure the real distance from the J1 axis. Type the measured value when asked.

Usage:
    python3 reach_probe_group_09.py
Commands at the prompt:
    <label>   capture a pose with this name, e.g. "far_center_grasp" (Enter alone = auto label)
    q         quit and print the summary

Then send me the printed summary (or reach_probe.csv).
"""

import csv
import os
import sys
import time

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lab3"))
try:
    import mecharm_INVK_advanced_group_09 as lab3
    HAVE_FK = True
except Exception as exc:  # the probe still works from the robot's own coordinates
    print(f"(Lab 3 module not found: {exc}. Using the robot's reported coordinates only.)")
    lab3 = None
    HAVE_FK = False

LOG_FILE = "reach_probe.csv"
HEADER = ["label", "j1", "j2", "j3", "j4", "j5", "j6",
          "rep_x", "rep_y", "rep_z", "rep_rx", "rep_ry", "rep_rz",
          "model_jaw_x", "model_jaw_y", "model_jaw_z", "model_radius", "tilt_deg",
          "measured_radius"]


def read_state(mc, tries=8):
    angles = coords = None
    for _ in range(tries):
        a, c = mc.get_angles(), mc.get_coords()
        if a and c and len(a) == 6 and len(c) == 6:
            return np.array(a, dtype=float), np.array(c, dtype=float)
        time.sleep(0.2)
    return None, None


def model_jaw(angles_deg):
    """Jaw centre and tilt from the Lab 3 forward kinematics (None if unavailable)."""
    if not HAVE_FK:
        return None, None
    T = lab3.forward_kinematics(np.radians(angles_deg))
    z_axis = T[:3, 2]
    jaw = T[:3, 3] + lab3.TCP_OFFSET_MM * z_axis
    tilt = float(np.degrees(np.arccos(np.clip(-z_axis[2], -1.0, 1.0))))   # 0 = pointing straight down
    return jaw, tilt


def summary(rows):
    if not rows:
        return
    print("\n" + "=" * 100)
    print(f"{'label':<24}{'jaw x':>7}{'jaw y':>7}{'jaw z':>7}{'radius':>8}{'tilt':>7}{'measured r':>12}   joints (deg)")
    for r in rows:
        jaw = r["jaw"]
        jt = "  n/a  " * 3 if jaw is None else f"{jaw[0]:7.1f}{jaw[1]:7.1f}{jaw[2]:7.1f}"
        rad = "    n/a" if jaw is None else f"{np.hypot(jaw[0], jaw[1]):8.1f}"
        tilt = "    n/a" if r["tilt"] is None else f"{r['tilt']:7.1f}"
        meas = f"{r['measured']:12.1f}" if r["measured"] is not None else f"{'':>12}"
        print(f"{r['label']:<24}{jt}{rad}{tilt}{meas}   {np.round(r['angles'], 1).tolist()}")
    print("=" * 100)
    ok = [r for r in rows if r["jaw"] is not None and r["tilt"] is not None and r["tilt"] < 5.0]
    if ok:
        best = max(ok, key=lambda r: np.hypot(r["jaw"][0], r["jaw"][1]))
        print(f"Farthest NEAR-VERTICAL pose (tilt < 5 deg): {best['label']} at "
              f"{np.hypot(best['jaw'][0], best['jaw'][1]):.1f} mm from J1, jaw z = {best['jaw'][2]:.1f} mm")
    print(f"Saved to {LOG_FILE}. Send me this table.")


def main():
    from pymycobot import MechArm270, PI_PORT, PI_BAUD

    mc = MechArm270(PI_PORT, PI_BAUD)
    time.sleep(1)
    mc.power_on()
    time.sleep(1)
    angles, _ = read_state(mc)
    if angles is None:
        raise SystemExit("Cannot read the robot. Check the connection first.")

    input("SUPPORT THE ARM with one hand, then press Enter to release the servos... ")
    mc.release_all_servos()
    print("Servos released. Drag the arm, then name the pose and press Enter to capture. 'q' = quit.\n")

    rows = []
    n = 0
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        while True:
            label = input(f"[{n + 1}] label (Enter = 'pose{n + 1}', q = quit): ").strip()
            if label.lower() in ("q", "quit"):
                break
            label = label or f"pose{n + 1}"
            angles, coords = read_state(mc)
            if angles is None:
                print("   could not read the robot, try again")
                continue
            jaw, tilt = model_jaw(angles)
            meas_s = input("   measured distance J1 axis -> jaw centre in mm (Enter to skip): ").strip()
            try:
                measured = float(meas_s) if meas_s else None
            except ValueError:
                measured = None
            n += 1
            rows.append(dict(label=label, angles=angles, coords=coords, jaw=jaw, tilt=tilt, measured=measured))
            jaw_out = [np.nan] * 3 if jaw is None else np.round(jaw, 2).tolist()
            writer.writerow([label, *np.round(angles, 2), *np.round(coords, 2), *jaw_out,
                             np.nan if jaw is None else round(float(np.hypot(jaw[0], jaw[1])), 2),
                             np.nan if tilt is None else round(tilt, 2),
                             np.nan if measured is None else measured])
            f.flush()
            if jaw is not None:
                print(f"   jaw ({jaw[0]:.0f}, {jaw[1]:.0f}, {jaw[2]:.0f}) mm, radius {np.hypot(jaw[0], jaw[1]):.0f} mm, "
                      f"tilt {tilt:.1f} deg; robot reports xyz {np.round(coords[:3], 0).tolist()}")
            else:
                print(f"   robot reports xyz {np.round(coords[:3], 0).tolist()} (flange, not jaw)")
            if jaw is not None and tilt > 5.0:
                print("   note: gripper is tilted, so this pose does not count for the vertical-gripper limit")

    mc.focus_all_servos()
    summary(rows)


if __name__ == "__main__":
    main()