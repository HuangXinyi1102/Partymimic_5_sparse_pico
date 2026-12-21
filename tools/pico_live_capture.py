"""Local G1 MuJoCo only. Run from PartyMimic root. No robot interfaces.
R restarts the live session, P runs an offline demo. Capture begins on a valid pose.
Each npz chunk contains per-tick input, pre-step state, target and post-step state.
"""

import numpy as np, mujoco as mj
from scipy.spatial.transform import Rotation

np.set_printoptions(precision=6, suppress=True)
m = mj.MjModel.from_binary_path("deploy/sonic_cycle/backpack.mjb")
z = np.load("deploy/sonic_cycle/inputs.npz")
qa, va, order, feet, q = (
    z["qpos"],
    z["qvel"],
    z["controls"],
    z["links"][-2:],
    z["default"],
)
ix = np.argsort(order)
K = m.actuator_gainprm[ix, 0]
D = -m.actuator_biasprm[ix, 2]
W = sum(m.body_mass) * 9.81
fg = [
    i
    for i in range(m.ngeom)
    if m.geom_bodyid[i] in feet and m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE
]


def ends(d):
    return np.stack(
        [
            d.geom_xpos[i]
            + sign * m.geom_size[i, 1] * d.geom_xmat[i].reshape(3, 3)[:, 2]
            - [0, 0, m.geom_size[i, 0]]
            for i in fg
            for sign in (-1, 1)
        ]
    )


def pose(angle=0):
    d = mj.MjData(m)
    d.qpos[qa] = q
    d.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    d.ctrl[:] = q[order]
    mj.mj_forward(m, d)
    d.qpos[2] -= ends(d)[:, 2].min()
    mj.mj_forward(m, d)
    return d


d = pose()
angle = np.arctan2(d.xmat[feet[0], 2], d.xmat[feet[0], 0])
from pathlib import Path
import re

src = Path("deploy/sonic_init_only/policy_parameters.hpp").read_text()


def array(name):
    return [
        line.split("//")[0].strip().rstrip(",")
        for line in src.split(" " + name + " = {")[1]
        .split("};")[0]
        .strip()
        .splitlines()
    ]


assert np.allclose(q, list(map(float, array("default_angles"))))
arms = {
    k: float(v) for k, v in re.findall(r"const double ARMATURE_(\w+) = ([\d.]+);", src)
}


def gains(name):
    return np.array(
        [
            (2 if "*" in x else 1)
            * arms[x.split("_", 1)[1]]
            * ((20 * np.pi) ** 2 if name == "kps" else 80 * np.pi)
            for x in array(name)
        ]
    )


ks, ds = gains("kps"), gains("kds")


def setpd(k, b):
    m.actuator_gainprm[:, 0] = k[order]
    m.actuator_biasprm[:, 1] = -k[order]
    m.actuator_biasprm[:, 2] = -b[order]


setpd(ks, ds)


def adjust(a, k=1, h=1, w=1, r=None, g=1):
    f = np.ones(29)
    f[[4, 10]] = a
    f[[5, 11]] = r if r else 1
    f[[3, 9]] = k
    f[[0, 6]] = h
    f[14] = w
    b = np.sqrt(f)
    b[f != 1] *= g
    setpd(ks * f, ds * b)


def tilt(d):
    return np.degrees(2 * np.arcsin(min(1, np.linalg.norm(d.qpos[4:6]))))


import csv
from collections import deque

with open("logs/pico_compare/joints_1797670735779825173.csv") as f:
    reader = csv.DictReader(f)
    first = [next(reader) for _ in range(29)]
q0 = np.radians([float(x["start_deg"]) for x in first])
default = q.copy()
scale = z["scale"]
dt = m.opt.timestep
torso = int(z["torso"])
names = [x["joint"] for x in first]


def gains2(p):
    adjust(*p)
    return m.actuator_gainprm[ix, 0].copy(), -m.actuator_biasprm[ix, 2].copy()


import onnxruntime as ort

policy = Path("deploy/g1_sparse5_backpack_200ms")
opt = ort.SessionOptions()
opt.intra_op_num_threads = 1
opt.inter_op_num_threads = 1
net = ort.InferenceSession(
    str(policy / "g1_sparse5.onnx"), opt, providers=["CPUExecutionProvider"]
)
neutral = np.tile(np.load(policy / "pico/fixture.npz")["neutral"].ravel(), 11).astype(
    "f"
)


def demo_inputs():
    return np.concatenate(
        [
            np.load(p)["ref_kp"]
            for p in sorted(Path("logs/pico_compare").glob("steady*/raw/backpack*.npz"))
        ]
    )


def mix(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


import sys, time, queue, threading, mujoco.viewer as viewer

sys.path.insert(0, str(policy / "pico"))
from manual_ro import Buttons
from window_np import PicoWindow, JOINTS

p = (8.5, 3.5, 1.25, 3, 1, 1)
base = neutral.reshape(11, 6, 7)
keys = queue.SimpleQueue()
WRIST_RADIUS = 0.38
shoulder_ids = [
    m.body(f"robot/{side}_shoulder_pitch_link").id for side in ("left", "right")
]
assert np.all(m.body_parentid[shoulder_ids] == z["links"][1])
shoulder_offsets = m.body_pos[shoulder_ids]


def limit_wrists(reference):
    """Project wrist positions from each reference torso, preserving orientations."""
    frames = reference.copy().reshape(-1, 6, 7)
    trunk = frames[:, 1]
    rotation = Rotation.from_quat(trunk[:, [4, 5, 6, 3]]).as_matrix()
    shoulders = trunk[:, None, :3] + np.einsum(
        "nij,kj->nki", rotation, shoulder_offsets
    )
    wrists = frames[:, 2:4, :3]
    delta = wrists - shoulders
    distance = np.linalg.norm(delta, axis=-1)
    far = distance > WRIST_RADIUS
    wrists[far] = shoulders[far] + delta[far] * (WRIST_RADIUS / distance[far, None])
    return frames.ravel()


class Reset(Exception):
    pass


class Capture:
    def __init__(self, root):
        self.root = root
        self.pending = []
        self.count = 0

    def add(self, **row):
        self.pending.append({k: np.array(v, copy=True) for k, v in row.items()})
        self.count += 1
        if len(self.pending) >= 50:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{self.count - len(self.pending):08d}.npz"
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez(
                out,
                **{
                    key: np.stack([r[key] for r in self.pending])
                    for key in self.pending[0]
                },
            )
        tmp.replace(path)
        self.pending.clear()
        if self.count <= 50 or self.count % 500 == 0:
            print("Saved", self.count, path)


# Local MuJoCo fallback, not a SONIC pose-stream timeout.
LONG_LOSS_S = 1.0


class PicoReader:
    """Single SDK owner. Publish only complete packets; never queue stale poses."""

    def __init__(self, sdk):
        self.sdk = sdk
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.latest = (0, -1.0, np.full((24, 7), np.nan), False, 0.0, 0.0)

    def _poll(self):
        sdk = self.sdk
        if not sdk.is_body_data_available():
            return
        stamp = int(sdk.get_time_stamp_ns())
        if stamp <= 0 or stamp == self.latest[0]:
            return
        body = np.array(sdk.get_body_joints_pose(), dtype=float, copy=True)
        if (
            body.shape != (24, 7)
            or not np.isfinite(body).all()
            or np.linalg.norm(body[JOINTS, 3:], axis=1).min() <= 0.5
        ):
            return
        packet = (
            stamp,
            time.monotonic(),
            body,
            bool(sdk.get_A_button()),
            float(sdk.get_left_trigger()),
            float(sdk.get_right_trigger()),
        )
        with self.lock:
            self.latest = packet

    def _run(self):
        while not self.stop.is_set():
            try:
                self._poll()
            except Exception as exc:
                print("PICO read failed:", exc)
                self.stop.wait(0.1)
            self.stop.wait(0.001)

    def read(self):
        with self.lock:
            return (time.monotonic(), *self.latest)

    def close(self):
        self.stop.set()
        self.thread.join()


def display(d, label, force=0, anchor=None, info=""):
    global deadline, mode
    if not v.is_running():
        raise SystemExit
    if mode != label:
        print("PHASE", label, round(d.time, 2), round(tilt(d), 2), round(force, 1))
        mode = label
    while not keys.empty():
        key = keys.get()
        if key in (82, 80):
            raise Reset(key)
    with v.lock():
        sc = v.user_scn
        sc.ngeom = 0
        if force > 1 and anchor is not None:
            g = sc.geoms[0]
            sc.ngeom = 1
            mj.mjv_initGeom(
                g,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.ones(3) * 0.006,
                np.zeros(3),
                np.eye(3).ravel(),
                np.array([1, 0.5, 0.06, 1], np.float32),
            )
            mj.mjv_connector(
                g,
                mj.mjtGeom.mjGEOM_CAPSULE,
                0.006,
                d.xpos[torso] + 0.35 * d.xmat[torso].reshape(3, 3)[:, 2],
                anchor,
            )
        v.cam.lookat[:2] = d.qpos[:2]
    v.set_texts(
        [
            (
                None,
                None,
                "G1   /   SIMULATION ONLY     "
                + label
                + "\n"
                + info
                + "\nR  restart live     P  recorded demo",
                "",
            ),
            (
                None,
                mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                f"Hoist {force:.0f} N     Tilt {tilt(d):.1f} deg     Height {d.qpos[2]:.3f} m",
                "",
            ),
        ]
    )
    v.sync()
    deadline = max(deadline + 0.02, time.monotonic() - 0.02)
    time.sleep(max(0, deadline - time.monotonic()))


def session(d, demo, capture, read):
    if demo:
        record = demo_inputs()
    global deadline, mode
    deadline = time.monotonic()
    mode = ""
    sk, sd = gains2(p)
    mj.mj_resetData(m, d)
    temp = pose()
    d.qpos[:] = temp.qpos
    d.ctrl[:] = temp.ctrl
    d.qpos[qa] = q0
    d.qpos[3:7] = [0.99973, 0.0058, 0.023, 0]
    d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
    mj.mj_forward(m, d)
    d.qpos[2] += lift - ends(d)[:, 2].min()
    mj.mj_forward(m, d)

    def hook():
        return d.xpos[torso] + 0.35 * d.xmat[torso].reshape(3, 3)[:, 2]

    anchor = hook() + [0, 0, 1]
    end = 5 + lower
    peak = 0
    post = 0
    speed = 0
    gap = 0
    mx = 0
    vel = np.zeros(6)
    for i in range(round((end + stand) / dt)):
        t = i * dt
        if i % 10 == 0:
            curr = d.qpos[qa]
            tar = curr + (q - curr) * min(1, (i // round(0.02 / dt) + 1) / 150)
            d.ctrl[:] = tar[order]
            gap = max(gap, max(abs(tar - curr)))

        u = min(1, max(0, (t - 5) / lower))
        a = lift + 0.23
        pt = hook()
        vec = anchor - pt
        length = np.linalg.norm(vec)
        ax = vec / length
        ext = length - (1 - W / 3500 + a * u * u * (3 - 2 * u))
        if ext > 0:
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, torso, vel, 0)
            v = vel[3:] + np.cross(vel[:3], pt - d.xipos[torso])
            force = max(0, 3500 * ext - 250 * (ax @ v + a * 6 * u * (1 - u) / lower))
        else:
            force = 0
        if t >= end:
            peak = max(peak, force)
            post = max(post, tilt(d))
        d.xfrc_applied[torso, :3] = ax * force
        d.xfrc_applied[torso, 3:] = (
            np.cross(pt - d.xipos[torso], ax * force) if force else 0
        )
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        if i % 10 == 9:
            display(
                d,
                "INIT"
                if t < 3
                else "HANG"
                if t < 5
                else "LOWERING"
                if t < 11
                else "STANDING",
                force,
                anchor,
                "Recorded demo" if demo else "Live mode",
            )
        speed = max(speed, max(abs(d.qvel[va])))
        mx = max(mx, tilt(d))

    print("GROUND", force, tilt(d), d.qpos[2])
    d.xfrc_applied[:] = 0
    history = deque(maxlen=10)
    action = np.zeros(29)
    buttons = Buttons()
    window = PicoWindow(base[0], 10, 0.02)
    olda = False
    last_stamp = 0
    previous_hold = False
    fresh = -1
    ref = None
    frac = 0
    peak = np.zeros(2)
    lastinfo = 0
    prevready = False
    lastref = neutral
    prev_logged = False
    cal = np.full((24, 7), np.nan)
    i = -20
    while True:
        t = i * 0.02
        now = time.monotonic()
        status = ""
        if demo:
            active = 0 <= i < 450
            r = neutral
            if 150 <= i < 400:
                frame = record[i - 150].reshape(11, 6, 7).copy()
                frame[:, :, 3:] *= np.where(
                    (frame[:, :, 3:] * base[:, :, 3:]).sum(2) < 0, -1, 1
                )[:, :, None]
                frame = base + min(mix((t - 3) / 0.7), mix((8 - t) / 0.7)) * (
                    frame - base
                )
                frame[:, :, 3:] /= np.linalg.norm(
                    frame[:, :, 3:], axis=2, keepdims=True
                )
                r = frame.ravel().astype("f")
            status = "RECORDED PICO   /   automatic switch"
        else:
            try:
                now, stamp, received, posein, a, l, h = read()
            except StopIteration:
                return
            changed = stamp > 0 and stamp != last_stamp
            rollback = changed and stamp < last_stamp
            if changed:
                if rollback or (last_stamp and stamp - last_stamp > 100_000_000):
                    window.samples.clear()
                    ref = None
                last_stamp = stamp
                fresh = received
            good = fresh >= 0 and 0 <= now - fresh < 0.1
            cal_event = False
            sample = dict(
                timestamp_ns=stamp,
                timestamp_monotonic=received,
                body_poses_np=posein,
            )
            if good and a and not olda and frac == 0 and max(l, h) < 0.2:
                window = PicoWindow(base[0], 10, 0.02)
                ref = None
                if window.calibrate(sample):
                    off = base[0, :, :3] - base[0, 0, :3] - window.rest
                    cal_event = True
                    cal = posein.copy()
                    print("A offsets cm", off[2:4] * 100)
            olda = a
            if not good:
                ref = None
                window.samples.clear()
            elif changed and window.calibrated:
                ref = window.update(sample)
            ready = ref is not None and good
            # Losing the window does not mean the operator requested exit.
            # Keep inference running on the last complete window during refill.
            if now - fresh >= LONG_LOSS_S or rollback:
                buttons.update(now, l, h, False)
            elif changed and good:
                buttons.update(now, l, h, ready or buttons.active)
            active = buttons.active
            holding = active and not ready
            if holding != previous_hold:
                print(
                    "Reference",
                    "HOLD" if holding else "TRACK" if active else "EXIT",
                    "age ms",
                    round((now - fresh) * 1000, 1),
                )
                previous_hold = holding
            if ready:
                lastref = ref
            r = lastref
            status = (
                "HOLD  /  waiting for fresh 200 ms window"
                if holding
                else "PICO offline  /  Full Body + Send"
                if not good
                else "Press A to calibrate"
                if not window.calibrated
                else "Buffering 200 ms"
                if not ready
                else "Both triggers: toggle   /   release after press"
            )
            if good != prevready:
                print("PICO connected", good)
                prevready = good
        unrestricted = r
        r = limit_wrists(unrestricted)
        frac = round(min(1, frac + 0.01) if active else max(0, frac - 0.01), 3)
        w = mix(frac)
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, d.qpos[3:7])
        history.append(
            (
                np.r_[d.qpos[qa] - q, d.qvel[va], d.qvel[3:6], -mat[6:], action],
                np.r_[d.qpos[3:7], r[3:7]],
            )
        )
        if frac > 0 and len(history) == 10:
            aa, bb = zip(*history)
            action = net.run(
                None,
                dict(
                    proprio=np.concatenate(aa).astype("f"),
                    root_quat_hist=np.concatenate(bb).astype("f"),
                    ref_kp=r,
                ),
            )[0]
        raw_action = (
            action.copy() if frac > 0 and len(history) == 10 else np.full(29, np.nan)
        )
        k = sk * (1 - w) + K * w
        b = sd * (1 - w) + D * w
        target = q + w * K / k * scale * action
        action = (target - q) / scale
        setpd(k, b)
        d.ctrl[:] = target[order]
        err = np.abs(np.degrees((target - d.qpos[qa])[[18, 25]]))
        peak = np.maximum(peak, err)
        logging = not demo and (good or (fresh >= 0 and now - fresh < 1) or frac > 0)
        if logging:
            before = d.qpos.copy()
            velocity = d.qvel.copy()
        mj.mj_step(m, d, nstep=10)
        if logging:
            capture.add(
                t=now,
                wall_ns=time.time_ns(),
                sim_t=d.time,
                pose=posein,
                changed=changed,
                sdk_stamp_ns=stamp,
                received=received,
                holding=holding,
                good=good,
                age=now - fresh,
                buttons=[a, l, h],
                cal_event=cal_event,
                cal=cal,
                ready=ready,
                active=active,
                weight=w,
                ref_before_limit=unrestricted
                if ready or frac > 0
                else np.full(462, np.nan, dtype="f"),
                ref_kp=r if ready or frac > 0 else np.full(462, np.nan, dtype="f"),
                qpos=before,
                qvel=velocity,
                action=raw_action,
                target=target,
                actual=before[qa],
                elbow_error_deg=err,
                after=d.qpos,
                tilt=tilt(d),
                torque=d.qfrc_actuator[va],
            )
            if (not good and prev_logged) or cal_event:
                capture.flush()
        elif capture.pending:
            capture.flush()
        prev_logged = logging and good
        if not demo:
            status += f"    REC {capture.count}   /   38 cm"
        label = (
            "STAND"
            if frac == 0
            else "PARTYMIMIC"
            if frac == 1
            else "ENTER"
            if active
            else "EXIT"
        )
        display(
            d,
            label,
            info=status
            + f"\nPolicy {w * 100:.0f}%    Elbow error L/R: {err[0]:.1f} / {err[1]:.1f} deg",
        )
        if tilt(d) > 40 or d.qpos[2] < 0.48:
            capture.flush()
            print("FALL", peak)
            while True:
                display(d, "FALL  /  R to restart")
        if demo and i >= 799:
            print("DEMO COMPLETE", peak, tilt(d), d.qpos[2])
            demo = False
            peak[:] = 0
        i += 1


dt = 0.002
m.opt.timestep = dt
lower = 6
lift = 0.12
stand = 6
early = False


def self_test():
    import tempfile

    np.testing.assert_array_equal(limit_wrists(neutral), neutral)
    probe = base.copy()
    probe[:, 2:4, :3] += 1.0
    limited = limit_wrists(probe.ravel()).reshape(base.shape)
    np.testing.assert_array_equal(limited[:, :, 3:], probe[:, :, 3:])
    np.testing.assert_array_equal(limited[:, [0, 1, 4, 5]], base[:, [0, 1, 4, 5]])
    distances = np.linalg.norm(
        limited[:, 2:4, :3] - (base[:, 1:2, :3] + shoulder_offsets), axis=-1
    )
    np.testing.assert_allclose(distances, WRIST_RADIUS, atol=1e-6)

    global display
    display = lambda *args, **kwargs: None
    src = np.load(
        sorted(Path("logs/pico_compare").glob("steady*/raw/backpack*.npz"))[0]
    )
    cal = src["cal"][0]

    class FakeSDK:
        stamp = 1

        def is_body_data_available(self):
            return True

        def get_time_stamp_ns(self):
            return self.stamp

        def get_body_joints_pose(self):
            return cal

        def get_A_button(self):
            return False

        def get_left_trigger(self):
            return 0.0

        def get_right_trigger(self):
            return 0.0

    sdk = FakeSDK()
    reader = PicoReader(sdk)
    reader.thread.start()
    try:
        for stamp in (1, 2):
            sdk.stamp = stamp
            deadline = time.monotonic() + 1
            while reader.read()[1] != stamp and time.monotonic() < deadline:
                time.sleep(0.001)
            packet = reader.read()
            assert packet[1] == stamp
            time.sleep(0.01)
            assert reader.read()[2] == packet[2]
    finally:
        reader.close()

    def frames():
        zero = time.monotonic()
        for i in range(700):
            now = zero + i * 0.02
            body = cal.copy()
            if 165 <= i < 215:
                body[21, 1] += 0.015
            if i >= 600:
                body = src["pose"][i - 600]
            pressed = i in (45, 46, 47, 245, 246, 247, 370, 371)
            if not (155 <= i < 165 or 485 <= i < 550):
                packet = (
                    (i + 1) * 20_000_000,
                    now,
                    body,
                    i == 8,
                    float(pressed),
                    float(pressed),
                )
            yield (now, *packet)

    with tempfile.TemporaryDirectory() as tmp:
        rec = Capture(Path(tmp))
        it = frames()
        session(mj.MjData(m), False, rec, lambda: next(it))
        rec.flush()
        chunks = [dict(np.load(path)) for path in sorted(rec.root.glob("*.npz"))]
        a = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
        assert len(a["pose"]) == 700
        np.testing.assert_array_equal(a["pose"][600:], src["pose"])
        assert not a["ready"][0] and a["cal_event"][8] and a["ready"][40]
        assert (
            a["weight"][160] == 1
            and a["weight"][350] == 0
            and a["ready"][565]
            and a["ready"][599]
        )
        assert (
            np.isfinite(a["action"][160]).all() and np.isfinite(a["ref_kp"][640]).all()
        )
        assert a["holding"][162:175].all() and a["ready"][180]
        assert (a["weight"][145:245] == 1).all()
        assert (a["ref_kp"][155:175] == a["ref_kp"][154]).all()
        assert np.isfinite(a["action"][155:175]).all()
        assert not np.array_equal(a["ref_kp"][190], a["ref_kp"][154])
        assert a["active"][530] and not a["active"][540:].any()
        assert np.count_nonzero(np.diff(a["active"])) == 4
        print(
            "PASS: raw, A, buffer, enter, exit, loss, recovery, saved recorded frames",
            rec.count,
        )


def main():
    global v
    import xrobotoolkit_sdk as x

    d = mj.MjData(m)
    x.init()
    reader = PicoReader(x)
    reader.thread.start()
    try:
        with viewer.launch_passive(
            m, d, key_callback=keys.put, show_left_ui=False, show_right_ui=False
        ) as v:
            v.cam.azimuth = 125
            v.cam.elevation = -9
            v.cam.distance = 2.65
            v.cam.lookat[:] = [0, 0, 0.85]
            demo = False
            while v.is_running():
                capture = Capture(
                    Path("logs/pico_compare/live_local") / str(time.time_ns())
                )
                print("Capture directory", capture.root.resolve())
                try:
                    session(d, demo, capture, reader.read)
                except Reset as e:
                    demo = e.args[0] == 80
                finally:
                    capture.flush()
    finally:
        reader.close()
        x.close()


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()
