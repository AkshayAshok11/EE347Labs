"""Compare ways of opening the gripper and see which opens widest. Moves ONLY the gripper.

    python3 test_gripper.py

Measure the gap between the open fingertips with a ruler or calipers each time, and compare
it with the cube (38.1 mm). You want at least ~6 mm of spare room on each side (>= 50 mm).
"""

import time

from pymycobot import MechArm270, PI_PORT, PI_BAUD

mc = MechArm270(PI_PORT, PI_BAUD)
time.sleep(1)
mc.power_on()
time.sleep(1)
results = []


def try_open(label, action):
    try:
        action()
    except Exception as exc:                      # an older pymycobot may not have the command
        print(f"   {label}: not available ({exc})")
        return
    time.sleep(2)
    gap = input(f"{label}: gap between the fingertips in mm (Enter to skip): ").strip()
    if gap:
        results.append((label, float(gap)))


print("Close the gripper, then open it each way. Keep fingers clear.")
mc.set_gripper_state(1, 50, 1)
time.sleep(2)
try_open("set_gripper_state(0)  [what the letter script uses]", lambda: mc.set_gripper_state(0, 50, 1))
for value in (100, 80):
    mc.set_gripper_state(1, 50, 1)
    time.sleep(2)
    try_open(f"set_gripper_value({value})", lambda v=value: mc.set_gripper_value(v, 50))

print()
for label, gap in sorted(results, key=lambda r: -r[1]):
    print(f"{gap:5.1f} mm  {label}")
if results:
    best = max(results, key=lambda r: r[1])
    print(f"\nWidest: {best[0]}. Cube is 38.1 mm, so the spare room per side is {(best[1] - 38.1) / 2:.1f} mm.")
