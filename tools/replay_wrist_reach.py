"""Orin MuJoCo experiment only. Keep all original inputs except distant wrist goals.

Use the same action blend in both trials. Report errors against the original
PICO goals too, since projection changes the tracking problem.
"""
import argparse
import csv
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path.cwd()))
from replay_backpack_session import OrinSim, load_session, local_points, run_trial, FIELDS


def arm_geometry(sim):
    model = sim.model
    assert model.body(sim.links[1]).name == "robot/torso_link"
    offsets, reach = [], []
    for k, side in enumerate(("left", "right")):
        shoulder = model.body("robot/"+side+"_shoulder_pitch_link").id
        assert model.body_parentid[shoulder] == sim.links[1]
        offsets.append(model.body_pos[shoulder])
        link = sim.links[2+k]
        lengths = []
        while link != shoulder:
            if not link:
                raise ValueError("Shoulder not on wrist chain")
            lengths.append(np.linalg.norm(model.body_pos[link]))
            link = model.body_parentid[link]
        reach.append(sum(lengths))
    return np.array(offsets), np.array(reach)


def project(windows, offsets, radius, soft=.02):
    """C1 radial compression relative to each reference shoulder. SI units."""
    result = windows.copy()
    frames = result.reshape(-1, 6, 7)
    torso = frames[:, 1]
    rot = Rotation.from_quat(torso[:, [4, 5, 6, 3]])
    for k, offset in enumerate(offsets):
        shoulder = torso[:, :3]+rot.apply(offset)
        wrist = frames[:, 2+k, :3]
        delta = wrist-shoulder
        dist = np.linalg.norm(delta, axis=1)
        start = radius-soft
        changed = dist > start
        new_dist = start+soft*np.tanh((dist[changed]-start)/soft)
        wrist[changed] = shoulder[changed] + delta[changed]*(new_dist/dist[changed])[:, None]
        assert np.max(np.linalg.norm(wrist-shoulder, axis=1)) <= radius+1e-6
    mask = np.ones((6, 7), dtype=bool)
    mask[2:4, :3] = False
    np.testing.assert_array_equal(frames[:, mask], windows.reshape(-1, 6, 7)[:, mask])
    return result


def evaluate(sim, paths, q, src, dst, side):
    i = ("left", "right").index(side)
    joint = sim.model.joint("robot/"+side+"_elbow_joint")
    angle = np.degrees(q[:, joint.qposadr[0]])
    bounds = np.degrees(joint.range)
    wrist = 2+i
    observed = np.empty((len(q), 3))
    for j, state in enumerate(q):
        sim.data.qpos[:] = state
        mj.mj_forward(sim.model, sim.data)
        body = np.c_[sim.data.xpos[sim.links], sim.data.xquat[sim.links]]
        observed[j] = local_points(body)[wrist-1]
    original = np.array([local_points(b)[wrist-1] for b in src])
    objective = np.array([local_points(b)[wrist-1] for b in dst])
    err = np.linalg.norm(observed-original, axis=1)*100
    correction = np.linalg.norm(objective-original, axis=1)*100
    paths[side+"_angle"] = angle
    paths[side+"_original_cm"] = err
    paths[side+"_shift_cm"] = correction
    print(side, "elbow min/max, count outside limits, max shift cm, original error cm mean/p95/max",
          np.round([angle.min(), angle.max(), ((angle < bounds[0]) | (angle > bounds[1])).sum(),
                    correction.max(), err.mean(), np.percentile(err, 95), err.max()], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--radius", type=float, default=.38)
    args = parser.parse_args()
    data, trials = load_session(args.recording.parent, args.recording)
    s = OrinSim()
    gains = s.model.actuator_gainprm.copy(), s.model.actuator_biasprm.copy()
    offsets, maximum = arm_geometry(s)
    print("G1 shoulder offsets, chain lengths (m)", offsets, maximum)
    if not .30 <= args.radius <= maximum.min():
        raise ValueError("Unexpected projection radius")
    filtered = project(data["ref_kp"], offsets, args.radius)
    out = args.root / f"reach_{round(args.radius*1000)}mm"
    out.mkdir(exist_ok=True, parents=True)
    with (out/"metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for trial, ids in enumerate(trials, 1):
            rows, track = run_trial(s, dict(data, ref_kp=filtered), ids, trial, gains, 400)
            w.writerows(rows)
            if len(rows) != len(ids):
                raise RuntimeError(f"simulation terminated early, trial {trial}, step {len(rows)}")
            base = np.load(args.root / "blend_400ms" / f"trial_{trial}.npz")
            np.testing.assert_array_equal(base["refs"], data["ref_kp"][ids].reshape(-1,11,6,7)[:,0])
            print("Trial", trial, "frames", len(rows), "max tilt, joint speed, largest target gap",
                  np.round([max(r[k] for r in rows) for k in (6,12,10)], 2))
            for name, variant in (("original", base), ("projected", track)):
                print(name, flush=True)
                measurements = {}
                for side in ("left", "right"):
                    evaluate(s, measurements, np.asarray(variant["traj"])[200:], base["refs"], variant["refs"], side)
                np.savez(out / f"{name}_{trial}.npz", **measurements)
            np.savez_compressed(out/f"trial_{trial}.npz", **track)


if __name__ == "__main__":
    main()
