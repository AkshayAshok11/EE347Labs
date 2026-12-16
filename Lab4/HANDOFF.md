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

**Status (2026-12-12):** redesigned after the first try on the arm. The dry run (every path plus a
collision check) and a fake-robot simulation are clean. It is on the Pi (the dry run takes about
97 s there). It has **not run on the arm** in this version.

- **First try (side-grip version, kept as `challenge_tower_group_09_sidegrip_backup.py`):** the
  towers were 225 mm out and the gripper was horizontal. The grip check fired on the first
  approach, the second approach closed above the tower ("as if a sixth block"), and the block was
  carried far to the right. The Pi then crashed; there were no logs, probably a power dip with the
  arm fully stretched. The user asked to stay in the Challenge 1 workspace and to consider
  collisions.
- **Gripper facts:** the open pad gap is about 42 mm (1.95 mm per side around a 38.1 mm cube). It
  cannot open wider: state 0 and `set_gripper_value(100, speed, 1)` both read 98. Fingers are
  23 mm long with 21 mm wide pads. The body is 110 x 90 x 60 mm per the listing, modelled as
  90 x 90 across.
- **Reach facts:** a vertical gripper cannot reach a jaw height of 171 mm (the top block) anywhere;
  its limit is about 133 mm at r <= 164. At r = 120 the top level needs only about 6 deg of tilt.
- **Robot run (towers at r = 120, +/-55 deg):** completed all 10 steps (`robot_logs/tower_run_r120.log`).
  The grip check fired twice and both retries worked: in step 1 (L5) the arm stopped 8.3 mm high
  (a finger on top of the block), and in step 5 (L1) it was 4.7 mm to the side. That is consistent
  with the tower blocks sitting a few mm off their marks against the 1.95 mm finger clearance. The
  user then asked to move the towers away from the base.
- **Run at (75, +/-120):** the robot handled steps 1-10 (`robot_logs/tower_run_xy_*`). Step 5 grip
  checks fired falsely: the check compared the jaw with the TARGET, so normal servo sag (2-7 mm, always
  down / inward) looked like a hit. The retry also learned the height error and sent the jaws 10 mm low.
  The placement of L1 on B stopped 6.6 mm high (blocked near the base), and the user said tower B was
  too close to the base.
- **Tuning (2026-12-12, data in `robot_logs/`):** the grip check now flags only an arm stopped
  `BLOCKED_LAG_MM` = 3.5 mm SHORT of its COMMAND along the approach (sag goes the other way). The
  retry learns only the sideways miss. The approach above a grip / release shrinks (40 down to
  27 mm) where 40 is out of reach. A carry stays above stacks by a tipped block's low corner.
- **Layout (current):** tower A at (85, -140), tower B at (85, +140) (164 mm out; 102 mm from S1 / S3
  for the gripper body). Level 5: grip 16 deg, release 18 deg (settle 6.8 mm, aimed inward), approach
  tilt 30 deg (= `MAX_TILT_DEG`). (100, +/-125) collided (S1 only 81 mm away); (90..80, +/-135..145)
  were clean.
- **Saved plan:** `python3 challenge_tower_group_09.py --dry-run --save-plan` (on the Mac, ~10 s) writes
  `tower_plan.json`. Copy it to the Pi next to the script; a run loads it in 0.01 s if the layout
  signature matches, else it plans on the Pi (~1 min). Use `--replan` to force planning.
- **Grips:** vertical, from above, everywhere except level 5. Level 5 is tilted (grip 6 deg,
  approach 26 deg; release 8 deg, approach 28 deg), with the jaws closing across the radius, so a
  tilt change during the vertical approach keeps the finger clearance. Tipped releases aim inward
  by `settle_mm`.
- **Collision model (dry run):** link capsules, gripper body and fingers, the carried block, the
  table, the robot base, and the towers / slots as they stand at each step. Carries stay above
  nearby stacks (zone = body corner + block corner + 5 mm). Moves to and from neutral detour (an
  arc around the base or pulled in) when the direct joint move would hit a tall stack.
- **Sequence and spec** are unchanged: robot first, alternating, robot 3 + human 2 in each phase,
  timed human turns, IK only, home at the end.
- **Run detached:** `(echo | setsid nohup python3 -u challenge_tower_group_09.py --auto > tower_run.log 2>&1 &)`

## Challenge 2 tuning, 2026-12-16 (runs in `robot_logs/tower_*85x140*`)

- **Runs 1, 3, 4, 5:** completed all 10 steps. Grip-check retries: 0-3 per run, and every retry worked.
- **Height settle (commit 4930a83):** the descent keeps only the sideways part of the approach
  correction, then nudges straight up / down to the grip / release height before closing / opening.
- **L5 aim:** the tipped L5 release is aimed `TILT_EXTRA_INWARD_MM` = 4 mm further in (it hung off the
  far side).
- **Run 7, pinched grips:** every grip closed on just the top of the cube, and pinched blocks hanging
  low knocked placed blocks. The log shows the arm sagging about 4 mm low at each grip and the height
  settle lifting it about 3 mm, so a "centre" grip by the TCP model is physically too high. Earlier
  runs, where sag left the jaws 2-4 mm low, gripped well. Fixes:
  - `GRIP_DEPTH_MM` = 4: the jaw point sits 4 mm past the cube centre along the gripper, and every
    release is lowered to match, so the block lands where planned.
  - Slot blocks count as stacks for the carry height.
  - `STACK_CLEAR_MM` goes from 10 to 15. Carried cubes now pass 13-27 mm above every block.
- If grips still look high, raise `GRIP_DEPTH_MM` (2-3 mm at a time), then re-save the plan with
  `--dry-run --save-plan` and copy `tower_plan.json` to the Pi.

## Challenge 2, DIRECT version (2026-12-16): `Lab4/challenge_tower_direct_group_09.py`

The user's call, per the lab outline (1d / 2c: blocks may go "directly into the reconstruction area"):
each removed block goes straight onto the new tower, in 5 steps: R A5->B1, H A4->B2, R A3->B3,
H A2->B4, R A1->B5. The robot removes and places 3, the human 2, alternating, robot first.
- **Why:** with slots, the jaws closed tangentially at the towers and radially at the slots, so the
  wrist turned 90 deg every carry and a cube not square to the jaws was gripped (and placed) at an
  angle. Now the jaws ALWAYS close along world y and the gripper only tilts forward about that
  axis (`TILT_AXIS`). The wrist never turns (checked: 0.0 deg along every carry).
- **Layout:** tower A at (135, -45) and tower B at (135, +45), side by side in front, both square to the
  table. Top level: grip 10 deg, release 12 deg (settle 4.4 mm + 4 mm extra, aimed back in -x).
- **Detours:** at tower B the wrist is turned about 70-110 deg, so the body corner swung into tower A
  on the way to neutral. The detour list now tries straight up first, then around the base AWAY from
  the other tower.
- **Checks:** the dry run is clean (all paths, collisions); `tower_direct_plan.json` is saved; the
  sagging-arm simulation completes all 5 steps. It is on the Pi. The original slot version stays
  in `challenge_tower_group_09.py`.
- **Regenerate:** `make_direct_version.py` rebuilds the direct file from the slot version. It is
  already applied; the direct file has since been edited (DETOURS). Prefer editing the direct file.
- **Run detached:** `(echo | setsid nohup python3 -u challenge_tower_direct_group_09.py --auto > tower_direct_run.log 2>&1 &)`
