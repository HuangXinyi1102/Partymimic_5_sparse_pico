"""Offline ablation for a paired PICO recording on the Orin MuJoCo simulator.

Run from sonic_cycle_sim. No SDK or hardware I/O. The counterfactual neutral
pose places the right wrist at the left wrist's height. All other recorded
features, including every wrist orientation, remain untouched.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path.cwd()))
from replay_backpack_session import OrinSim, load_session, write_trials


def adjusted_windows(data, neutral):
    cal = data["cal"][0]
    if not np.array_equal(data["cal"], np.broadcast_to(cal, data["cal"].shape)):
        raise ValueError("Expected one A calibration")
    scale = (neutral[0, 2]-neutral[4:, 2].mean()) / (cal[0, 1]-cal[[7, 8], 1].mean())
    dh = cal[21, 1]-cal[20, 1]
    shift = scale*dh
    out = data["ref_kp"].copy()
    frames = out.reshape(-1, 6, 7)
    pelvis = Rotation.from_quat(frames[:, 0, [4, 5, 6, 3]])
    neutral_rot = Rotation.from_quat(neutral[0, [4, 5, 6, 3]])
    # Matches PicoWindow.update: the calibrated rest offset rotates with pelvis.
    frames[:, 3, :3] += (pelvis * neutral_rot.inv()).apply([0., 0., shift])
    mask = np.ones((6, 7), dtype=bool)
    mask[3, :3] = False
    np.testing.assert_array_equal(frames[:, mask], data["ref_kp"].reshape(-1, 6, 7)[:, mask])
    print("Calibration R-L wrist height (cm)", 100*dh, "reference change (cm)", 100*shift)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    data, trials = load_session(args.recording.parent, args.recording)
    with np.load(args.recording.parent/"fixture.npz") as fixture:
        adjusted = adjusted_windows(data, fixture["neutral"])
    sim = OrinSim()
    gains = sim.model.actuator_gainprm.copy(), sim.model.actuator_biasprm.copy()
    for ms in (0, 400):
        dest = args.destination / (f"blend_{ms}ms" if ms else "")
        dest.mkdir(exist_ok=True, parents=True)
        print("Simulation only, handover ms", ms)
        write_trials(dest, sim, dict(data, ref_kp=adjusted), trials, gains, ms)


if __name__ == "__main__":
    main()
