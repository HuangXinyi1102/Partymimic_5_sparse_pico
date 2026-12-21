"""Adapt SONIC PicoReader samples to the PartyMimic Sparse5 deployment input."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch

# SONIC's full-body SMPL order. Use wrists, not its VR3PT hand tips (22/23).
JOINTS = [0, 9, 20, 21, 7, 8]
# Same basis change as _compute_rel_transform in pico_manager_thread_server.py.
BASIS = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
MAX_GAP = 0.1


@contextmanager
def pico_reader():
    sonic = Path(__file__).resolve().parents[2] / "GR00T-WholeBodyControl"
    sys.path.insert(0, str(sonic))
    from gear_sonic.utils.teleop.input_readers import PicoReader, xrt
    if xrt is None:
        raise RuntimeError("XRoboToolkit SDK unavailable. Activate the partymimic Conda environment.")
    reader = PicoReader()
    xrt.init()
    try:
        reader.start()
        yield reader
    finally:
        reader.stop()
        xrt.close()


class PicoWindow:
    def __init__(self, neutral, future_steps, dt):
        self.neutral = neutral
        self.offsets = np.arange(-future_steps, 1) * dt
        self.samples = deque()
        self.calibrated = False

    def calibrate(self, sample):
        pose = self.decode(sample)
        if pose is None:
            print("等待有效的 PICO 全身数据，再按 C。", flush=True)
            return False
        pos, rot = pose
        lateral = pos[4] - pos[5]
        height = pos[0, 2] - pos[4:, 2].mean()
        if height < 0.35 or np.linalg.norm(lateral[:2]) < 0.08:
            print("请直立，双脚平行分开，再按 C。", flush=True)
            return False
        # Use the ankle line for heading. Match each link's rest orientation separately.
        yaw = np.pi / 2 - np.arctan2(lateral[1], lateral[0])
        self.align = Rotation.from_euler("z", yaw)
        self.scale = (self.neutral[0, 2] - self.neutral[4:, 2].mean()) / height
        self.origin = pos[0].copy()
        self.rest = self.align.apply(pos - self.origin) * self.scale
        self.rot0 = self.align * rot
        self.robot0 = Rotation.from_quat(self.neutral[:, [4, 5, 6, 3]])
        self.samples.clear()
        self.calibrated = True
        print(f"标定完成，比例 {self.scale:.3f}，正在缓存参考帧。", flush=True)
        return True

    @staticmethod
    def decode(sample):
        if sample is None or time.monotonic() - sample["timestamp_monotonic"] > MAX_GAP:
            return None
        body = np.asarray(sample["body_poses_np"])
        if body.shape != (24, 7):
            return None
        pose = body[JOINTS]
        if not np.isfinite(pose).all() or np.any(np.linalg.norm(pose[:, 3:], axis=1) < 0.5):
            return None
        rot = Rotation.from_quat(pose[:, 3:]).as_matrix()
        return pose[:, :3] @ BASIS.T, Rotation.from_matrix(BASIS @ rot @ BASIS.T)

    def update(self, sample):
        if not self.calibrated:
            return None
        pose = self.decode(sample)
        stamp = sample["timestamp_ns"] * 1e-9 if pose is not None else None
        if stamp is None or (self.samples and not 0 <= stamp - self.samples[-1][0] <= MAX_GAP):
            self.calibrated = False
            self.samples.clear()
            print("追踪中断，仿真已暂停。恢复后站好按 C 重新标定。", flush=True)
            return None
        if not self.samples or stamp > self.samples[-1][0]:
            pos, rot = pose
            delta = self.align * rot * self.rot0.inv()
            # Carry rest-pose offsets with the pelvis when the operator turns.
            xyz = self.align.apply(pos - self.origin) * self.scale + self.neutral[0, :3]
            xyz += delta[0].apply(self.neutral[:, :3] - self.neutral[0, :3] - self.rest)
            quat = (delta * self.robot0).as_quat()[:, [3, 0, 1, 2]]
            self.samples.append((stamp, np.column_stack((xyz, quat))))
        targets = stamp + self.offsets
        while len(self.samples) > 1 and self.samples[1][0] <= targets[0]:
            self.samples.popleft()
        if self.samples[0][0] > targets[0]:
            return None
        times, frames = zip(*self.samples)
        times, frames = np.asarray(times), np.stack(frames)
        i = np.searchsorted(times, targets).clip(1, len(times) - 1)
        weight = ((targets - times[i - 1]) / (times[i] - times[i - 1]))[:, None, None]
        a, b = frames[i - 1], frames[i]
        # Quaternion signs can flip between packets. Interpolate on the short arc.
        flip = (a[..., 3:] * b[..., 3:]).sum(-1) < 0
        b[..., 3:][flip] *= -1
        window = a + weight * (b - a)
        window[..., 3:] /= np.linalg.norm(window[..., 3:], axis=-1, keepdims=True)
        return torch.from_numpy(window.astype(np.float32).ravel())
