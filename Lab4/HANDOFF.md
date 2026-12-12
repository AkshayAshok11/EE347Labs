# Lab 4 Challenge 1 handoff (12-block "A"), 2026-12-12 (updated after robot run 1)

Read this first if you are picking the work up on another machine or in a new Claude session.

## Where things stand

- **Script:** `Lab4/Lab4_ch1` (submit it as `challenge_letter_group_09.py`). It needs
  `Lab4/mecharm_INVK_advanced_group_09.py` in the same folder. That copy has the fitted arm
  model, including the 10 mm elbow offset.
- **On the Pi:** the current script is `~/Downloads/lab4/challenge_letter_group_09_v10.py`, next to
  `mecharm_INVK_advanced_group_09.py` (both byte-identical to this commit). v8 and v9 are earlier
  versions. The Pi folder as it was
  before this change is backed up there as `~/Downloads/lab4_backup_20261212_080051`, and copied
  here in `pi_snapshot_2026-12-12/`.
- **Checked:** the dry run passes on the Mac and on the Pi (about 13 s there), and
  `python3 sim_robot_test.py` (fake robot, injected servo error) places all 12 blocks, each within
  about 1 mm of plan.
- **Robot run 1 (v8):** all 12 blocks placed (`robot_logs/`). The user reported the far and near
  rows placed well, but blocks 11 and 12 landed too close to the far row. The log showed hover
  nudges oscillating (servo play) and releases 3-7 mm off.
- **v9 changes:** each check keeps its best result (gain 0.7, reverts if a nudge makes it worse),
  and a second check runs `PRE_DROP_MM` = 12 mm above the grasp / release point (nudges capped at
  4 mm). In the servo-play simulation the worst release error went from 4.7 to 2.5 mm.
- **v10 changes:** blocks 11 and 12 moved 3 mm toward the near row (`GROUP_SHIFT_X["bar"] = -3`),
  and block 11's old +8 mm shift was removed. Both now aim 7 mm from the near row and 13 mm from
  the far row. The encoders put both on target in run 1, so the outward error is most likely the
  cube sitting off-centre in the fingers (pick loading).
- **v11:** the lift-off after a release fades the correction out (v10 crashed after block 1:
  the corrected lift point on the reach edge was unsolvable), and a corrected path that cannot be
  solved falls back to the planned one.
- **v12 (current, on the Pi as `challenge_letter_group_09_v12.py`):** `--holding` resumes when the
  arm is still gripping block `--start` (it carries the block from where it is).
- **Robot run 2 (v11 + v12), complete A:** blocks 1-10 placed (releases 1.3-3.5 mm off, block 6
  5.7 mm). The SSH session then dropped while block 11 was held, and the hang-up killed the program.
  It was resumed with `--start 11 --stop 12 --holding`: block 11 released 1.6 mm off, block 12
  0.7 mm off. Logs are in `robot_logs/`.
- **Run detached:** use `(echo | setsid nohup python3 -u <script> <args> > run.log 2>&1 &)` and
  read `run.log`, so an SSH drop cannot kill a run.
- **Next:** measure the real gaps of the finished A (especially blocks 11 and 12) and set
  `GROUP_SHIFT_X`. Consider a bad-grip check: block 11 in v10 was gripped with a finger on the
  cube's top edge (pick 4.9 mm off) and released 12 mm off.

## Layout (mm, from the point under J1, +x forward, +y left)

| Blocks | Row | x | y | Gripper |
|---|---|---|---|---|
| 1-5 (F0-F4) | far | 208.2 | -88.2, -44.1, 0, 44.1, 88.2 | tilted outward 13 / 8 / 6 / 8 / 13 deg |
| 6-10 (N0-N4) | near | 112.0 | same | vertical |
| 11 (CA) | cap | 157.1 (160.1 - 3 shift) | -88.2 | vertical |
| 12 (MB) | middle | 157.1 (160.1 - 3 shift) | 0 | vertical |

- Gaps: 6 mm along the rows. Blocks 11 and 12 each aim 7 mm from the near row and 13 mm from the
  far row (calibration after run 1).
- The pick spot is at (105, 150). Tell the TA the bottom of the letter is on the robot's left.

## Decisions already made (do not re-litigate)

- **12 blocks with a tilted far row.** The user tried no tilt; it is physically impossible here.
  The far row has to be at 208 mm or more to leave room for block 11, and a vertical gripper
  reaches only about 199 mm at hover height. A hand survey (`reach_survey.csv`) matched the model
  within 0.7 mm. The tilt is now the minimum per block.
- **Neutral pose after every block** (user request).
- **Blocks 1-5, then 6-10, then 11, then 12.**
- `TCP_OFFSET_MM = 60` (70 gripped only the top of the cube). Gripper flags are (0, 1).
  `JAW_AXIS = "x"` was verified on the arm.

## What the 2026-12-12 audit changed, and why

1. **Motion was not clean.** One long `send_angles` per move curves the path, because the
   firmware does not synchronise the joints. Every move near the blocks is now streamed in 8 mm
   Cartesian steps, each solved by the IK: straight vertical moves at the pick and place spots, and
   an arc around the base for the carry, with a 15 mm lift and the wrist turning gradually.
   Tuning: `STEP_MM`, `LINEAR_SPEED_MM_S`, `STREAM_SPEED_PCT`. If streaming misbehaves on the arm,
   set `SMOOTH_STREAMING = False` (it then stops at every step).
2. **Block 11 used to be released turned 180 deg** from how it was picked; it was the only one. Any
   loading offset therefore flipped direction for it. The place yaw is now the one closest to the
   pick yaw (`choose_psi`). Block 11's +8 mm shift was tuned under the old behaviour, so re-check it.
3. **The feedback corrected the wrist mount, not the fingers.** The last real log
   (`pi_snapshot_2026-12-12/letter_log.csv`) shows the fingers 5-7 mm off at every placement, mostly
   toward the base. The wrist also drooped 1-3 deg and reached only 11-12 of the 15 deg tilt. The
   hover adjustment now uses the finger position computed from the measured joint angles.
4. **Tilt reduced** from 15 deg on all far blocks to the minimum per block (`FAR_TILTS`). A tipped
   block is released with its low edge 1 mm above the table (it was 2 mm).

## Open issue: spacing

The user reported that the far row lands too far from the middle blocks, and the middle blocks
too close to the near row. This could not be calibrated yet without measurements. Once a build
is done:

- Measure the edge gaps: far row to block 12, block 12 to near row, and the same for block 11.
- Set `GROUP_SHIFT_X = {"far": ..., "near": ..., "bar": ...}` so blocks land where planned.
  Negative values move toward the base.
- Suggested: put a straightedge along the far side of the pick square (x = 124 mm) so cubes are
  loaded in the same place every time. The pick error perpendicular to the jaws carries straight
  into blocks 11 and 12.

The new `letter_log.csv` records the commanded and measured finger position at every key point.
Compare `meas_jaw_*` with `target_jaw_*`.

## Running on the robot

- The Pi is reached as `er@<ip>`. The IP changes; run `hostname -I` on the Pi to get it. Ask the
  user for the password (it is not in this repo).
- `cd ~/Downloads/lab4 && python3 challenge_letter_group_09_v8.py --dry-run`
- One block: `--start 1 --stop 1 --auto --feed-delay 10`. Full build: `--auto --feed-delay 6` (the user
  has also used 1 s). Run detached (see above).
  The script still waits for one Enter before it starts (pipe one in over SSH).
- The user wants Claude to SSH in and run things directly, but to check in right before the arm
  moves. Someone has to be at the arm to load cubes.

---

# Challenge 2 (Coordinated Tower Manipulation): `Lab4/challenge_tower_group_09.py`

Written 2026-12-12 from the lab document spec and the Challenge 1 lessons. The dry run passes on
the Mac and the Pi (it is in `~/Downloads/lab4` on the Pi). It has **not run on the arm yet**.

- **Sequence (spec):** the robot and the team member alternate, robot first. Deconstruction at
  tower A: R takes L5 to slot S1, H takes L4, R takes L3 to S2, H takes L2, R takes L1 to S3.
  Rebuild at tower B, in the original block order: R places L1 (from S3), H places L2, R places L3
  (from S2), H places L4, R places L5 (from S1). The robot handles 3 blocks in each phase and the
  team member 2. Team-member turns are timed waits (`--human-delay`, default 8 s) with the arm at
  neutral, so there is no input during `--auto`. `--step` waits for Enter instead (practice only).
  No poses are drag-taught.
- **Layout:** tower A at r = 225, -20 deg. Tower B at r = 225, +20 deg. Staging S1-S3 at
  r = 215, -55 / -75 / -95 deg. The team member works from the far side.
- **Grip from the side (user request):** the fingers close on the faces that point tangentially.
  The gripper is horizontal for heights of 50 mm and up (L2-L5); a vertical gripper cannot reach
  the 190 mm tower top. At table height (L1, staging) the same side grip is tilted 50 deg from
  vertical (a horizontal gripper there is unreachable / would hit the table). Every grip and
  release is approached straight along the gripper axis from 45 mm back.
- **Feedback and safety:** a jaw-position check at each approach point and 12 mm above each
  release (capped nudges). Release is 5 mm above the support. Grip check: if the arm is more than
  4 mm short of, or beside, the grip point with the fingers still open, it backs out, goes to
  neutral, retries once, then stops with a `--start n` resume hint.
- **Main risk:** the open fingers clear a 38.1 mm cube by only about 1 mm per side. The simulation
  with servo play lands the grip 1.3-2.5 mm off across the fingers. Measure the real maximum
  opening (`test_gripper.py`, `GRIPPER_OPEN_VALUE` is in Challenge 1) and set tower A up exactly on
  its tape, faces square to the line from the base.
- **Run detached:** `(echo | setsid nohup python3 -u challenge_tower_group_09.py --auto > tower_run.log 2>&1 &)`
