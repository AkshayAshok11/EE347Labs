# Lab 4: issues we ran into and how our approach changed

Notes for writing the report. Logs are in `Lab4/robot_logs/` unless a path is given. Quotes in italics are
our own messages to the AI assistant (Claude) during the lab. The lab requires an AI-use footnote in the
report: Claude helped write and debug the code, analyse the logs, and run the robot over SSH.

Final code:
- Challenge 1: `Lab4_ch1` (submit as `challenge_letter_group_09.py`) with `mecharm_INVK_advanced_group_09.py`.
- Challenge 2: `challenge_tower_direct_group_09.py`, `tower_direct_plan.json` and the same IK file.

---

## Challenge 1: build a letter

**Start: 10-block "H".** The plan assumed 30 mm cubes, a vertical gripper and IK from Lab 3. It did not
run at first because the Lab 3 IK file was not next to the script.

| Problem | Evidence | Change and why |
|---|---|---|
| Cubes are 1.5 in (38.1 mm), not 30 mm. The 10-block H no longer fit in reach. | The 30 mm layout put the first corner 201 mm out against a reach limit of 188 mm. | Switched to a 9-block H. |
| Grip too high | *"it barely picked it up, the gripper barely held on to the top of the block"* | The flange-to-jaw offset (TCP) went from 70 to 60 mm. |
| Blocks hit the robot base | *"the 5th block was placed on the base of the roboti"* | Moved the letter out, which needed tighter gaps. |
| Middle block would not fit | *"the 3rd block was too close to the base and the last middle block couldn't fit in the gap"* | Moved only the far-row middle blocks out. The H then worked. |
| We switched to a 12-block **"A"** (+10 bonus), but the gripper touched the base on the near row | *"the end effector is touching the base during placement"* | Dropped to 10 blocks, then went back to 12 with the far row **tilted** for reach. |
| Were the reach limits wrong? *"IRL there is more space"* | Hand survey: `Lab4/reach_survey.csv` (`Lab4/survey_reach.py`) | The model matched the arm within 0.7 mm. The extra reach only came from tilting. This confirmed the tilt approach. |
| Fingers 5-7 mm off; the IK model had no 10 mm elbow offset | `Lab4/pi_snapshot_2026-12-12/letter_log.csv`; fit to `lab2/data.csv` | Fixed the DH table (error went from 9.5 mm to 0.06 mm). Feedback now measures the **finger** position, not the flange. |
| *"weird movements while approaching"* | Long single `send_angles` moves: the firmware does not synchronise the joints | Every move near the blocks is streamed as small IK-solved Cartesian steps (vertical lines, an arc around the base). |
| Block 11 behaved differently from the rest | Its gripper yaw flipped 180 deg between pick and place | Each block is now placed with the yaw closest to its pick yaw. |
| Hover nudges oscillated from servo play | `letter_log_v8_run1.csv`, `terminal_v8_run1.txt` | Damped nudges that keep the best result, plus a second check 12 mm above the release. |
| *"the middle two blocks were being placed too close to the blocks in the far row"* | Their encoder readings were on target, so the cause was the pick-up offset | Shifted the middle blocks 3 mm (`GROUP_SHIFT_X`). |
| Crash on lift-off at the edge of reach | `letter_log_v10_crash_block1.csv` | The correction fades out on lift-off, and a fallback uses the planned path. |
| A bad grip carried block 11 tilted (12 mm off) | `letter_log_v10_blocks11_12.csv` | Learned: load cubes consistently on the pick square. |
| SSH dropped mid-run: *"picked up block 11 and then stopped midair"* | `terminal_v11_blocks1_10_ssh_dropped.txt` | Runs are started detached (`setsid nohup`). Added `--holding` to resume with a block still in the gripper. |

**End:** the full 12-block A, blocks 1-10 in `letter_log_v11_blocks1_10.csv` and blocks 11-12 (resumed) in
`letter_log_v12_blocks11_12_holding.csv`. Most releases were 1-3.5 mm from target.

---

## Challenge 2: coordinated tower

**Start: deconstruct to 3 slots, then rebuild, with side grips** (horizontal gripper, towers 225 mm out).
*"the first time it moved, the jaws didnt close at all ... (as if there were a sixth block) ... place that
block far to the right"*. The Pi then crashed (no logs; probably a power dip with the arm stretched out).
Feedback: *"the entire thing should be placing in the same workspace as challenge 1"*.

| Problem | Evidence | Change and why |
|---|---|---|
| A vertical gripper cannot reach the top block (171 mm) | IK reach map | Top-down grips, with a small tilt for the top level only. Towers at r = 120 mm, with a full collision model (arm links, gripper body, fingers, carried block, towers, slots). |
| The planner found real collisions (the carry dipping into tower A, the gripper body sweeping a full tower on the way to neutral) | dry-run output | Carries stay above nearby stacks; moves to and from neutral detour first. |
| *"tower 2 is still too close to the base"* | `tower_run_r120.log`; `tower_run_xy_steps1to5.log` at (75, +/-120) | Towers moved to (85, +/-140). Positions were searched with the collision check. |
| *"its saying a finger hit the cube when it didnt"* | `tower_run_xy_step5_resume.log`: normal sag (2-7 mm down) read as a hit; the retry also "learned" the height and went 10 mm low | Grip check now = arm stopped SHORT of its command (> 3.5 mm). The retry learns the sideways miss only. |
| Planning took about 1 min per run on the Pi | | The plan is computed on the laptop and saved to a JSON file; the Pi loads it in 0.01 s. |
| *"sometimes it just pinches the top of the block"*, then *"picking up the blocks at the very top"* after a height fix | `tower_run_85x140_run7_pinch.log`: the arm sagged about 4 mm and the new height check lifted it about 3 mm, so a "centre" grip was too high | Grip 4 mm deeper (`GRIP_DEPTH_MM`). Carries also stay 15 mm above slot blocks. Complete run: `tower_run_depth_run2.log`. |
| *"you pick the block up at an angle with the gripper at 0 degrees, then the gripper rotates 90 degrees"* | Jaws closed tangentially at the towers and radially at the slots | **Redesign (our call):** *"we can build the two towers without the intermediate step"*, which the lab outline allows (1d / 2c). |

**End: the direct version** (`challenge_tower_direct_group_09.py`). In 5 steps, every removed block goes
straight onto the new tower: R A5->B1, H A4->B2, R A3->B3, H A2->B4, R A1->B5. The towers stand side by
side at (135, +/-45), square to the table. The jaws always close along world y and only tilt forward
about that axis, so the wrist never turns (checked: 0.0 deg). A repeatable 3.8 mm drift on step 3 (three
runs: `tower_direct_run4.log`, `tower_direct_run5.log`, and `tower_direct_run2.log` at 3.4 mm) got a fixed
pre-shift; in `tower_direct_run6.log` step 3 gripped first try. **Demo run:** `tower_direct_run8.log` /
`tower_direct_log_run8.csv`, all 5 steps. Its one grip retry (step 5) recovered automatically, with no
human intervention. *"that run worked, it was the one we used for our demo!"*

---

## Lessons for the report
- Measure the hardware (cube size, gripper opening of 42 mm, about 2 mm clearance per side) before planning.
- Validate the model against real data: the missing elbow offset alone caused about 9.5 mm of error.
- Feedback has to measure what matters (the fingers, not the flange) and be robust to servo play and sag.
- Model collisions explicitly; the dry run caught every collision we would otherwise have hit on the arm.
- Simpler task logic (direct transfer, one jaw orientation) removed whole classes of errors.
