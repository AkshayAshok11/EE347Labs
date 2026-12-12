"""Offline test of the letter script with a fake robot (no hardware needed).

    python3 sim_robot_test.py [path/to/Lab4_ch1] [log.csv]

Runs the whole --auto build against a simulated arm whose servos settle slightly off command
(SERVO_ERR), then reports: warnings, how far each block is released from its planned point,
and how straight the vertical moves are.
"""
import sys, types, time, builtins, io, contextlib, importlib.util, importlib.machinery, numpy as np
sys.dont_write_bytecode = True
HERE = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
SCRIPT = sys.argv[1] if len(sys.argv) > 1 else HERE + "/Lab4_ch1"
sys.path.insert(0, __import__("os").path.dirname(SCRIPT))
l = importlib.machinery.SourceFileLoader("ch1", SCRIPT)
m = importlib.util.module_from_spec(importlib.util.spec_from_loader("ch1", l)); l.exec_module(m)
SERVO_ERR = np.array([0.0, 0.6, -0.4, 0.0, 0.5, 0.0])     # deg: the arm settles slightly off command
PLAY_DEG = 0.4                                            # deg: servo play, lands past the target
_play = np.zeros(6)
sent, events = [], []
class Fake:
    def __init__(s, *a): s.q = np.zeros(6)
    def power_on(s): pass
    def send_angles(s, q, speed):
        q = np.array(q, float); d = q - s.q
        _play[:] = np.where(np.abs(d) > 0.05, PLAY_DEG * np.sign(d), _play)
        s.q = q; sent.append((s.q.copy(), speed))
    def get_angles(s): return list(s.q + (SERVO_ERR + _play) * (np.linalg.norm(s.q) > 1e-6))
    def get_coords(s):
        p = m.transf_to_pose(m.forward_kinematics(np.radians(self_q())))
        return [*p[:3], *np.degrees(p[3:])]
    def is_moving(s): return 0
    def set_gripper_state(s, flag, *a): events.append((flag, m.jaw_point(np.radians(s.q + SERVO_ERR + _play)), len(sent)))
fake = Fake()
def self_q(): return fake.q + SERVO_ERR + _play
sys.modules["pymycobot"] = types.SimpleNamespace(MechArm270=lambda *a: fake, PI_PORT="x", PI_BAUD=1)
time.sleep = lambda *_: None
builtins.input = lambda *a: ""
m.LOG_FILE = sys.argv[2] if len(sys.argv) > 2 else "sim_log.csv"
sys.argv = ["x", "--auto", "--feed-delay", "0"]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    m.main()
t = out.getvalue()
print(t.strip().splitlines()[-1])
print("warnings:", t.count("WARNING"), "| checks printed:", t.count("jaws off by"), "| reverted to best:", t.count("going back"))
cells, _ = m.build_layout()
opens = [e for e in events if e[0] == 0][1:]          # first open is the initial one
errs = []
for e, (i, c) in zip(opens, enumerate(cells, 1)):
    k = m.key_poses(i, c, [0, 0], [0, 0])["place"]
    errs.append(np.linalg.norm(e[1] - k["jaw"]))
print(f"jaw position at release vs planned release point: worst {max(errs):.2f} mm over {len(errs)} blocks")
print("first hover error (from the injected servo error):", [ln.strip() for ln in t.splitlines() if "jaws off by" in ln][:2])
# straightness of streamed descents: jaw xy spread among consecutive sends at the same xy target
dev = 0.0
jaws = [m.jaw_point(np.radians(q)) for q, _ in sent]
for a, b in zip(jaws, jaws[1:]):
    if abs(a[2] - b[2]) > 1 and np.linalg.norm(a[:2] - b[:2]) < 3:   # vertical step
        dev = max(dev, np.linalg.norm(a[:2] - b[:2]))
print(f"sideways wobble between consecutive points of the vertical moves: max {dev:.2f} mm")
print("commands sent:", len(sent))
