"""Replay a single manual_ro recording in independent, fixed-rate MuJoCo trials.

No PICO receiver or robot I/O. Inputs are the actual 11-pose windows consumed
by TensorRT. Never synthesize extra motion across pauses or after the last row.
"""
import argparse
from collections import deque
import csv
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULT_ROOT = Path("logs/pico_compare/session_902")
CKPT = "logs/g1_sparse5_backpack_200ms/last.pt"
DT = .02
ELBOW = 25
FIELDS = ("trial", "index", "t_s", "raw_elapsed_s", "load_N", "z_m", "tilt_deg",
          "raw_elbow_gap_deg", "sim_elbow_gap_deg", "elbow_deg", "max_joint_gap_deg",
          "max_joint", "speed_rad_s", "head_cm", "left_wrist_cm", "right_wrist_cm",
          "left_ankle_cm", "right_ankle_cm", "five_point_mean_cm", "ankle_gap_deg",
          "ankle_step_deg", "ankle_deg", "target_step_deg", "blend")


class Handover:
    """Simulation only. Zero action is exactly the SONIC hold target.

    LiveG1 stores the applied action in its feedback history, including while
    ramping. The reference window and the network itself are unchanged.
    """
    def __init__(self, policy):
        self.policy = policy
        self.weight = 1.

    def __call__(self, *args):
        return self.policy(*args) * self.weight


def load_session(root, recording=None):
    paths = (sorted((root / "raw").glob("backpack_*_*.npz")) if recording is None else
             sorted(recording.parent.glob(recording.name + "_*.npz")))
    if len({p.stem.rsplit("_", 1)[0] for p in paths}) != 1:
        raise ValueError("Expected exactly one recording session")
    blocks = []
    for path in paths:
        with np.load(path) as data:
            blocks.append(dict(data))
    a = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    n = len(a["index"])
    np.testing.assert_array_equal(a["index"], np.arange(n))
    if any(len(x) != n or not np.isfinite(x).all() for x in a.values()):
        raise ValueError("Incomplete or nonfinite recording")
    delta = np.diff(a["stamp"])
    if np.any(delta <= 0):
        raise ValueError("Inference times must be increasing")
    # The read-only runner pads all ten history entries at each new activation.
    history = a["proprio"].reshape(n, 10, 93)
    starts = np.flatnonzero((history == history[:, :1]).all(axis=(1, 2)))
    if len(starts) == 0 or starts[0] != 0 or not set(np.flatnonzero(delta > 100_000_000)+1) <= set(starts):
        raise ValueError("Ambiguous segment boundaries")
    return a, np.split(np.arange(n), starts[1:])


def local_points(body):
    yaw = Rotation.from_quat(body[0, [4, 5, 6, 3]]).as_euler("ZYX")[0]
    return Rotation.from_euler("z", -yaw).apply(body[1:, :3] - body[0, :3])


def compare_backend(s, data):
    import torch
    # Recompute every recorded inference separately before running feedback.
    inputs = [torch.as_tensor(data[key], dtype=torch.float32)
              for key in ("proprio", "root_quat_hist", "ref_kp")]
    with torch.inference_mode():
        action = torch.stack([s.policy(*row) for row in zip(*inputs)]).numpy()
    error = np.abs(action - data["action"])
    print("PyTorch vs recorded TensorRT | max action difference", error.max(),
          "| max target difference (deg)", np.degrees(error * s.scale).max(), flush=True)
    np.testing.assert_allclose(action, data["action"], rtol=1e-4, atol=1e-4)


def local_sim(data):
    import torch
    from play_live import DECIMATION, LiveG1, deploy
    from sonic_init_sim import step
    torch.set_num_threads(1)
    s = LiveG1(CKPT, None, sim_robot=deploy.get_robot("g1mj_backpack"))
    assert s.policy.W == 10
    s.names = list(deploy.SPEC.joint_names)
    s.decimation, s.init_step = DECIMATION, step
    compare_backend(s, data)
    s.policy = Handover(s.policy)
    s.track = lambda x: s.step(0, torch.as_tensor(x, dtype=torch.float32))
    return s


class OrinSim:
    """Only for the existing isolated sonic_cycle_sim folder on Orin."""
    def __init__(self):
        import ctypes as c
        import trt_local as trt
        self.trt = trt
        self.model = mj.MjModel.from_binary_path("backpack.mjb")
        self.data = mj.MjData(self.model)
        with np.load("inputs.npz") as z:
            for key in ("qpos", "qvel", "default", "scale", "controls", "links"):
                setattr(self, key, z[key])
            self.torso, self.decimation = int(z["torso"]), int(z["decimation"])
        joints = {q: self.model.joint(i).name.split("/")[-1]
                  for i, q in enumerate(self.model.jnt_qposadr)}
        self.names = [joints[q] for q in self.qpos]
        self.init_step = c.CDLL("./mock.so").step
        self.init_step.argtypes = [c.c_int, np.ctypeslib.ndpointer(np.float64),
                                   np.ctypeslib.ndpointer(np.float64)]
        self.history = deque(maxlen=10)
        self.elapsed = []
        self.policy = Handover(lambda: self.trt.run(0).copy())
        for i, expected in enumerate(self.trt.data["action"]):
            np.testing.assert_allclose(self.trt.run(i), expected, rtol=1e-4, atol=1e-4)

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.action = np.zeros(29)
        self.history.clear()

    def track(self, window):
        start = time.perf_counter_ns()
        d = self.data
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, d.qpos[3:7])
        obs = np.concatenate((d.qpos[self.qpos]-self.default, d.qvel[self.qvel],
                              d.qvel[3:6], -rotation[6:], self.action))
        self.history.append((obs, np.r_[d.qpos[3:7], window[3:7]]))
        while len(self.history) < self.history.maxlen:
            self.history.append(self.history[0])
        for key, values in zip(("proprio", "root_quat_hist"), zip(*self.history)):
            self.trt.data[key][0] = np.concatenate(values)
        self.trt.data["ref_kp"][0] = window
        self.action = self.policy()
        if not np.isfinite(self.action).all():
            raise RuntimeError("Nonfinite policy output")
        d.ctrl[:] = (self.default + self.scale*self.action)[self.controls]
        mj.mj_step(self.model, d, nstep=self.decimation)
        d.xfrc_applied.fill(0)
        self.elapsed.append((time.perf_counter_ns()-start)/1e6)


def starting_state(s, data, first):
    s.reset()
    m, d = s.model, s.data
    p = data["proprio"][first, -93:]
    d.qpos[s.qpos], d.qvel[s.qvel], d.qvel[3:6] = s.default + p[:29], p[29:58], p[58:61]
    d.qpos[3:7] = data["root_quat_hist"][first, -8:-4]
    d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
    mj.mj_forward(m, d)
    feet = [i for i in range(m.ngeom) if m.geom_bodyid[i] in s.links[-2:]
            and m.geom_type[i] == mj.mjtGeom.mjGEOM_CAPSULE]
    d.qpos[2] -= min(d.geom_xpos[i, 2] - m.geom_size[i, 0] -
                     abs(d.geom_xmat[i, 8]) * m.geom_size[i, 1] for i in feet)
    mj.mj_forward(m, d)


def run_trial(s, data, indices, number, gains, blend_ms):
    m, d = s.model, s.data
    starting_state(s, data, indices[0])
    weight = m.body_mass.sum() * 9.81

    def attach():
        return d.xpos[s.torso] + d.xmat[s.torso].reshape(3, 3)[:, 2] * .35

    prev = attach()
    anchor = prev + [0, 0, 1]
    cmd = np.zeros((3, 29))
    if s.init_step(0, d.qpos[s.qpos], cmd) != 0:
        raise RuntimeError("SONIC initialization reset failed")
    ankle = s.names.index("right_ankle_pitch_joint")
    rows, traj, loads = [], [], []
    for i in range(-200, len(indices)):
        # Same idealized overhead support as the earlier SONIC cycle. Release
        # between 0.5 and 1.5 s after takeover, if the recording lasts that long.
        t = i * DT
        point = attach()
        line = anchor - point
        length = np.linalg.norm(line)
        direction = line / length
        u = np.clip((t-.5), 0, 1)
        share = 1 - u*u*(3-2*u)
        load = share * max(0., .5*weight + 3500*(length-1) -
                           250*np.dot(direction, (point-prev)/DT))
        prev = point
        force = load * direction
        d.xfrc_applied[s.torso] = np.r_[force, np.cross(point-d.xipos[s.torso], force)]
        q = d.qpos[s.qpos].copy()
        if i < 0:
            if i < -50:
                result = s.init_step(1, q, cmd)
                if i == -51:
                    assert result == 2
                    np.testing.assert_allclose(cmd[0], s.default, atol=1e-6)
            target, kp, kd = cmd[:, s.controls]
            m.actuator_gainprm[:, 0] = kp
            m.actuator_biasprm[:, 1] = -kp
            m.actuator_biasprm[:, 2] = -kd
            d.ctrl[:] = target
            mj.mj_step(m, d, nstep=s.decimation)
            d.xfrc_applied.fill(0)
        else:
            if i == 0:
                m.actuator_gainprm[:], m.actuator_biasprm[:] = gains
            u = min(1., (i+1)*20/blend_ms) if blend_ms else 1.
            s.policy.weight = u*u*(3-2*u)
            prior_target = d.ctrl.copy()
            j = indices[i]
            window = data["ref_kp"][j]
            s.track(window)
        mj.mj_forward(m, d)
        tilt = np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2), -1, 1)))
        if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
            raise RuntimeError(f"trial {number} diverged at {t:.2f} s")
        if i >= 0:
            reference = window.reshape(11, 6, 7)[0]
            body = np.c_[d.xpos[s.links], d.xquat[s.links]]
            errors = np.linalg.norm(local_points(body)-local_points(reference), axis=1)*100
            gap = np.abs(np.degrees(s.default + s.scale*s.action - q))
            raw = abs(np.degrees(s.scale[ELBOW]*data["action"][j, ELBOW] -
                                 data["proprio"][j, -93+ELBOW]))
            rows.append((number, j, t, (data["stamp"][j]-data["stamp"][indices[0]])/1e9,
                         load, d.qpos[2], tilt, raw, gap[ELBOW], np.degrees(d.qpos[s.qpos[ELBOW]]),
                         gap.max(), s.names[gap.argmax()],
                         abs(d.qvel[s.qvel]).max(), *errors, errors.mean(), gap[ankle],
                         np.degrees(abs(d.qpos[s.qpos[ankle]] - q[ankle])),
                         np.degrees(d.qpos[s.qpos[ankle]]),
                         np.degrees(np.abs(d.ctrl-prior_target).max()), s.policy.weight))
        traj.append(d.qpos.copy())
        loads.append(load)
        if tilt > 60 or d.qpos[2] < .45:
            print(f"Fall criterion reached | trial {number}, {t=}")
            break
    return rows, dict(traj=traj, load=loads, anchor=anchor,
                      refs=data["ref_kp"][indices].reshape(-1, 11, 6, 7)[:, 0])


def run(root, blends, orin=False, recording=None):
    data, trials = load_session(root, recording)
    s = OrinSim() if orin else local_sim(data)
    assert np.isclose(s.model.opt.timestep * s.decimation, DT)
    assert s.names[ELBOW] == "right_elbow_joint"
    gains = s.model.actuator_gainprm.copy(), s.model.actuator_biasprm.copy()
    print("Simulation only | kg", s.model.body_mass.sum(), "| frames", list(map(len, trials)))
    for blend in blends:
        if blend < 0 or blend % 20:
            raise ValueError("Expected nonnegative multiples of 20 ms")
        dest = root / f"blend_{blend}ms" if blend else root
        dest.mkdir(parents=True, exist_ok=True)
        print("Transition (ms)", blend)
        write_trials(dest, s, data, trials, gains, blend)
        if orin:
            print("TensorRT + observation + physics ms p50 p95 max", np.percentile(s.elapsed, [50, 95, 100]))
            s.elapsed.clear()


def write_trials(root, s, data, trials, gains, blend):
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for number, ids in enumerate(trials, 1):
            rows, track = run_trial(s, data, ids, number, gains, blend)
            writer.writerows(rows)
            np.savez_compressed(root / f"trial_{number}.npz", **track)
            if not rows:
                raise RuntimeError(f"trial {number} failed during initialization")
            print(number, len(rows), "/", len(ids), "frames | min height", min(r[5] for r in rows))
            for k in (6, 7, 8, 10, 12, 15, 18, 19, 20, 22):
                v = np.array([r[k] for r in rows])
                print(FIELDS[k], "first/mean/p95/max", np.round([v[0], v.mean(), np.percentile(v,95), v.max()], 3))
            print("largest gap", max(rows, key=lambda r: r[10])[11], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, nargs="?", default=DEFAULT_ROOT)
    parser.add_argument("--blend-ms", nargs="+", type=int, default=[0, 200, 400])
    parser.add_argument("--orin", action="store_true", help="Use the TensorRT engine in sonic_cycle_sim")
    parser.add_argument("--recording", type=Path, help="Full path prefix ending in the recording ID")
    args = parser.parse_args()
    run(args.session, args.blend_ms, args.orin, args.recording)
