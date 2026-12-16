import pathlib, re
s = pathlib.Path("challenge_tower_group_09.py").read_text()
def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:80], s.count(old))
    s = s.replace(old, new)
def between(start, end, new):
    global s
    a = s.index(start)
    b = s.index(end, a + len(start))
    s = s[:a] + new + s[b:]

between('"""EE 347 Lab 4, Challenge 2', '\nimport argparse', '''"""EE 347 Lab 4, Challenge 2 (Group 9): Coordinated Tower Manipulation, DIRECT version.

Task (lab document, Challenge 2)
--------------------------------
Deconstruct a 5-block tower, alternating robot and team member ("second robot"), robot first; the
robot removes 3 blocks, the team member 2. Rebuild the 5-block tower at a different location, edges
aligned; the robot places 3 blocks, the team member 2. Inverse kinematics only, no drag-taught poses;
the robot moves on its own (team-member turns are timed waits with the arm at neutral); home at the end.

Direct transfer (the lab outline allows it: 1d "Blocks may be placed directly into the reconstruction
area in order", 2c "Place the block directly into the reconstruction area")
---------------------------------------------------------------------------------------------------
Every removed block goes straight onto the new tower, so deconstruction and reconstruction happen
together in 5 steps (no intermediate slots, no second pick):

    1. ROBOT  tower A L5 -> tower B L1        4. HUMAN  tower A L2 -> tower B L4
    2. HUMAN  tower A L4 -> tower B L2        5. ROBOT  tower A L1 -> tower B L5
    3. ROBOT  tower A L3 -> tower B L3

The robot removes 3 / places 3, the team member removes 2 / places 2, alternating, robot first.
Tower B ends up in reverse order, which the task does not restrict.

Layout: the two towers side by side in front of the robot (where the Challenge 1 letter and the
old slots were), both SQUARE TO THE TABLE (faces along world x / y):
    tower A (original) at TOWER_A_XY (robot's right),  tower B (rebuilt) at TOWER_B_XY (robot's left)

Grip
----
The jaws always close along world y (the towers' left / right faces) and the gripper only ever tilts
FORWARD (+x), about that same axis: tilting then turns the fingers within their own plane (finger
clearance kept), and the wrist never turns between the two towers, so a block is put down square the
way it was picked up. Vertical grips at levels 1-3; the top level (171 mm) is out of reach for a
vertical gripper, so it is gripped / released with the smallest forward tilt that reaches. A block
released tipped rocks flat forward by settle_mm(); its target is moved back by that much plus
TILT_EXTRA_INWARD_MM. Jaws close GRIP_DEPTH_MM past the cube centre (the pads sit higher than the TCP
model), with the height settled vertically before closing / opening.

Collisions and motion
---------------------
`--dry-run` checks every streamed point (and the moves to / from neutral) against the table, the robot
base and both towers at their height at that moment: arm links, gripper body and fingers, carried block.
Carries stay STACK_CLEAR_MM above the towers they pass. Small IK-solved Cartesian steps, feedback at
every approach point, grip check (blocked = stopped short of the command) with one retry.

Usage (needs mecharm_INVK_advanced_group_09.py in the same folder)
-----
    python3 challenge_tower_direct_group_09.py --dry-run --save-plan   # on a computer: plan + collisions
    python3 challenge_tower_direct_group_09.py --auto                  # demo: no input, timed human turns
    python3 challenge_tower_direct_group_09.py --step                  # practice: Enter after human turns
Run detached over SSH so a dropped connection cannot kill it:
    (echo | setsid nohup python3 -u challenge_tower_direct_group_09.py --auto > tower_direct_run.log 2>&1 &)
"""
''')
between('TOWER_A_XY = (85.0, -140.0)', 'STAGING = [', '''TOWER_A_XY = (135.0, -45.0)     # original tower centre (x, y mm), robot's right; square to the table
TOWER_B_XY = (135.0, 45.0)      # rebuilt tower centre, robot's left; 90 mm apart (gripper body room)
''')
sub('STAGING = [(175.0, -24.0), (175.0, 0.0), (175.0, 24.0)]   # S1, S2, S3 (73 mm apart: gripper body room)',
    'STAGING = []                    # not used: blocks go straight from tower A to tower B\nTILT_AXIS = np.array([0.0, -1.0, 0.0])   # tilting tips the jaws FORWARD (+x) about world y = the jaw axis')
sub('PLAN_FILE = "tower_plan.json"', 'PLAN_FILE = "tower_direct_plan.json"')
sub('LOG_FILE = "tower_log.csv"', 'LOG_FILE = "tower_direct_log.csv"')
between('SEQUENCE = [   # (actor, action, level, slot)', '\n\n\n', '''SEQUENCE = [   # (actor, level taken from tower A, level placed on tower B)
    ("robot", 5, 1), ("human", 4, 2), ("robot", 3, 3), ("human", 2, 4), ("robot", 1, 5),
]''')
sub('''        k = np.array([np.sin(azimuth), -np.cos(azimuth), 0.0])
        K = np.array''', '''        k = TILT_AXIS                                  # always about world y: jaws stay in their plane
        K = np.array''')
sub('''    """Gripper pointing down with yaw psi, tipped OUTWARD by tilt_deg about the horizontal axis across the radius."""''',
    '''    """Gripper pointing down with yaw psi, tipped FORWARD (+x) by tilt_deg about world y (the jaw axis)."""''')
between('def spot_open_dir(spot, xy):', 'def take_keys(', '''def spot_open_dir(spot, xy):
    """Jaws always close along world y (the towers' left / right faces)."""
    return np.pi / 2


''')
sub('''        rxy = np.asarray(xy) * (1.0 - (settle_mm(tilt) + TILT_EXTRA_INWARD_MM) / np.hypot(*xy))''',
    '''        rxy = np.asarray(xy) - (settle_mm(tilt) + TILT_EXTRA_INWARD_MM) * np.array([1.0, 0.0])  # rocks forward''')
between('def spot_xy(spot):', 'def robot_moves():', '''def spot_xy(spot):
    return np.array(TOWER_A_XY if spot == "A" else TOWER_B_XY)


''')
between('def robot_moves():', '\n\n\n', '''def robot_moves():
    """Plan every robot action: list of (step number, label, take keys, place keys)."""
    moves = []
    for n, (actor, a_level, b_level) in enumerate(SEQUENCE, start=1):
        if actor != "robot":
            continue
        label = f"tower A L{a_level} -> tower B L{b_level}"
        t = take_keys(f"s{n}_A{a_level}", "A", spot_xy("A"), a_level)
        p = place_keys(f"s{n}_B{b_level}", "B", spot_xy("B"), b_level, t["grip"]["psi"])
        moves.append((n, label, t, p))
    return moves''')
sub('''    """Obstacle block: (centre xyz, yaw); blocks sit square to the line from the base."""
    return np.array([xy[0], xy[1], level_z(level)]), float(np.arctan2(xy[1], xy[0]))''',
    '''    """Obstacle block: (centre xyz, yaw); blocks sit square to the table."""
    return np.array([xy[0], xy[1], level_z(level)]), 0.0''')
between('def world_before(step):', 'def stacks_for(world, target):', '''def world_before(step):
    """Blocks on the table just before step `step`: list of (name, box)."""
    tower_a, tower_b = set(range(1, LEVELS + 1)), set()
    for n, (actor, a_level, b_level) in enumerate(SEQUENCE, start=1):
        if n >= step:
            break
        tower_a.discard(a_level)
        tower_b.add(b_level)
    obs = [(f"tower A L{lv}", block_box(spot_xy("A"), lv)) for lv in sorted(tower_a)]
    obs += [(f"tower B L{lv}", block_box(spot_xy("B"), lv)) for lv in sorted(tower_b)]
    return obs


''')
sub('''                         key["psi"] + (a2 - az), 0.0)''', '''                         key["psi"], 0.0)''')
between('def human_turn(n, action, level, args):', 'def _key_to_json(k):', '''def human_turn(n, a_level, b_level, args):
    print(f"\\n=== Step {n}: TEAM MEMBER's turn: move the top block of tower A (L{a_level}) onto tower B "
          f"as its L{b_level}, edges aligned ===")
    if args.step:
        input("    Press Enter when done (practice mode). ")
    else:
        for left in range(int(round(args.human_delay)), 0, -1):
            print(f"    {left} s", flush=True)
            time.sleep(1)


''')
sub('''            for n, (actor, action, level, _) in enumerate(SEQUENCE, start=1):''',
    '''            for n, (actor, a_level, b_level) in enumerate(SEQUENCE, start=1):''')
sub('''                    human_turn(n, action, level, args)''', '''                    human_turn(n, a_level, b_level, args)''')
sub('''    parser.add_argument("--stop", type=int, default=10, help="stop after this step")''',
    '''    parser.add_argument("--stop", type=int, default=len(SEQUENCE), help="stop after this step")''')
sub('''    spots = {s: spot_xy(s) for s in ("A", "B", "S1", "S2", "S3")}''', '''    spots = {s: spot_xy(s) for s in ("A", "B")}''')
sub('''    print("\\nSequence: " + " | ".join(f"{n}:{a[0].upper()} {b} L{lv}" for n, (a, b, lv, _) in enumerate(SEQUENCE, 1)))''',
    '''    print("\\nSequence: " + " | ".join(f"{n}:{a[0].upper()} A{la}->B{lb}" for n, (a, la, lb) in enumerate(SEQUENCE, 1)))''')
sub('''"STACK_CLEAR_MM", "STEP_MM", "STEP_DEG", "SEQUENCE",''', '''"STACK_CLEAR_MM", "STEP_MM", "STEP_DEG", "SEQUENCE", "TILT_AXIS",''')
sub('''    blob = repr([globals()[k] for k in keys])''', '''    blob = repr([globals()[k].tolist() if isinstance(globals()[k], np.ndarray) else globals()[k] for k in keys])''')
pathlib.Path("challenge_tower_direct_group_09.py").write_text(s)
