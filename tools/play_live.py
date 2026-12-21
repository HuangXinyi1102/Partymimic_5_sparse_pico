"""Live G1 Sparse5 control in native MuJoCo. Run from the repository root."""
import argparse
from contextlib import nullcontext
from collections import deque
from queue import SimpleQueue
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

import export_deploy_onnx as deploy
from partymimic.env import DECIMATION, Scene, make_scene_cfg, make_sim
from partymimic.motion import CONTROL_DT, MotionLib, load_npz, sparse5_bodies
from pico_sparse5 import PicoWindow, pico_reader


class LiveG1:
    def __init__(self, checkpoint, clip, *, sim_robot=None):
        policy, args = deploy.load(checkpoint)
        robot = deploy.SPEC
        if robot.name not in ("g1mj", "g1mj_backpack") or args["interface"] != "sparse5" or args.get("grip"):
            raise ValueError("Expected a G1MJ Sparse5 checkpoint without grip")
        plant = robot if sim_robot is None else sim_robot
        if list(plant.joint_names) != list(robot.joint_names):
            raise ValueError("Simulation and policy joint order differ")
        self.model = Scene(make_scene_cfg(plant, 1), device="cpu").compile()
        make_sim(plant).mujoco.apply(self.model)
        self.data = mujoco.MjData(self.model)
        self.torso = self.model.body("robot/torso_link").id
        joints = [self.model.joint("robot/" + name).id for name in robot.joint_names]
        self.qpos = self.model.jnt_qposadr[joints]
        self.qvel = self.model.jnt_dofadr[joints]
        self.controls = [joints.index(j) for j in self.model.actuator_trnid[:, 0]]
        self.default = np.asarray(robot.default_joint_pos_list())
        self.scale = np.asarray(robot.action_scale_list())
        kin = deploy.Kinematics(robot, "cpu")
        kp = sparse5_bodies(robot.tracked_bodies)
        self.links = [self.model.body("robot/" + robot.tracked_bodies[i]).id for i in kp]
        self.motion = None
        if clip:
            self.motion = MotionLib([clip], kin, "cpu", load_npz)
            self.motion.set_interface("sparse5", robot.tracked_bodies, "none")
        self.policy = deploy.DeploySparse5(
            policy, args["hist"], args["goal_frames"], len(joints),
            kin, kp, robot.default_joint_pos_list()
        ).eval()
        self.history = deque(maxlen=args["hist"])
        self.reset()

    def reset(self):
        d, motion = self.data, self.motion
        mujoco.mj_resetData(self.model, d)
        self.frame = 0
        self.history.clear()
        self.action = np.zeros_like(self.default)
        if motion is None:
            d.qpos[2] = 0.78
            d.qpos[self.qpos] = self.default
            mujoco.mj_forward(self.model, d)
            return
        d.qpos[:3] = motion.root_p[0]
        d.qpos[3:7] = deploy.mat_to_quat(motion.root_R[:1])[0]
        d.qpos[self.qpos] = motion.q[0]
        d.qvel[:3] = motion.root_v[0]
        d.qvel[3:6] = motion.root_w_local[0]
        d.qvel[self.qvel] = motion.qd[0]
        mujoco.mj_forward(self.model, d)

    @torch.inference_mode()
    def step(self, push, reference=None):
        d = self.data
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, d.qpos[3:7])
        obs = np.concatenate((d.qpos[self.qpos] - self.default, d.qvel[self.qvel],
                              d.qvel[3:6], -rotation[6:], self.action))
        if reference is None:
            reference = deploy.kp_window(self.motion, self.frame, self.policy.W)
        roots = np.concatenate((d.qpos[3:7], reference[3:7].numpy()))
        self.history.append((obs, roots))
        while len(self.history) < self.history.maxlen:
            self.history.append(self.history[0])
        proprio, quats = zip(*self.history)
        self.action = self.policy(torch.tensor(np.concatenate(proprio), dtype=torch.float32),
                                  torch.tensor(np.concatenate(quats), dtype=torch.float32),
                                  reference).numpy()
        d.ctrl[:] = (self.default + self.scale * self.action)[self.controls]
        d.xfrc_applied[self.torso, :3] += push
        mujoco.mj_step(self.model, d, nstep=DECIMATION)
        d.xfrc_applied.fill(0)
        if self.motion is not None:
            self.frame = min(self.frame + 1, self.motion.num_frames - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default="logs/g1_sparse5/last.pt")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--motion", default="data/motions/g1_mix/squat_001__A360.npz")
    source.add_argument("--pico", action="store_true", help="Use SONIC PicoReader. C calibrates, R stops.")
    parser.add_argument("--force", type=float, default=60, help="Torso push in newtons for 0.2 s")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sim = LiveG1(args.ckpt, None if args.pico else args.motion)
    if args.pico:
        neutral = np.column_stack((sim.data.xpos[sim.links], sim.data.xquat[sim.links]))
        window = PicoWindow(neutral, sim.policy.W, CONTROL_DT)
        print("PICO：面向前方，双脚平行分开，双臂模仿窗口姿势。C 标定并开始，R 暂停重置。", flush=True)
    keys = SimpleQueue()
    directions = {265: (1, 0, 0), 264: (-1, 0, 0), 263: (0, 1, 0), 262: (0, -1, 0)}
    push = np.zeros(3)
    remaining = 0
    existing_threads = set(threading.enumerate())
    with (pico_reader() if args.pico else nullcontext()) as reader, \
         mujoco.viewer.launch_passive(sim.model, sim.data, key_callback=keys.put,
                                      show_left_ui=False, show_right_ui=False) as view:
        viewer_threads = set(threading.enumerate()) - existing_threads
        view.cam.distance = 2.7
        view.cam.azimuth = 135
        view.cam.elevation = -12
        deadline = time.monotonic()
        while view.is_running():
            with view.lock():
                while not keys.empty():
                    key = keys.get()
                    if key == ord("R"):
                        sim.reset()
                        remaining = 0
                        if args.pico:
                            window.calibrated = False
                    elif args.pico and key == ord("C"):
                        if window.calibrate(reader.get_latest()):
                            sim.reset()
                            remaining = 0
                    elif key in directions:
                        push[:] = np.asarray(directions[key]) * args.force
                        remaining = round(0.2 / CONTROL_DT)
                        print(f"t={sim.data.time:.2f}s   push={push} N   0.2 s", flush=True)
                sim.data.xfrc_applied.fill(0)
                mujoco.mjv_applyPerturbForce(sim.model, sim.data, view.perturb)
                reference = window.update(reader.get_latest()) if args.pico else None
                if not args.pico or reference is not None:
                    sim.step(push if remaining else 0, reference)
                remaining = max(0, remaining - 1)
                view.cam.lookat[:] = [*sim.data.qpos[:2], 0.68]
            view.sync()
            deadline = max(deadline + CONTROL_DT, time.monotonic())
            time.sleep(max(0, deadline - time.monotonic()))
    # Let the passive viewer release its OpenGL context before Python exits.
    for thread in viewer_threads:
        if thread.daemon:
            thread.join(timeout=2)


if __name__ == "__main__":
    main()
