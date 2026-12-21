"""Read-only PICO/G1 diagnostics. No publisher. Use only coherent operator frames."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from manual_ro import Buttons

TIMEOUT = 100_000_000
RELEASE = 80_000_000


class Session:
    """Latch an interrupted run until a new, deliberate two-trigger gesture."""

    def __init__(self, receiver):
        self.rx = receiver
        self.buttons = Buttons()
        self.clocks = None
        self.cal = self.pose = self.ref = None
        self.prev_a = True
        self.released = None
        self.reason = ""
        self.gap = False
        self.events = []
        self.episode = self.stops = 0
        self.triggers = (0., 0.)

    @property
    def active(self):
        return self.buttons.active

    @property
    def status(self):
        if self.cal is None:
            return "等待有效全身数据和 A 键标定"
        if self.active:
            return "推理中"
        if self.reason:
            return "已暂停 · " + self.reason
        return "待机"

    @property
    def hint(self):
        if self.gap or self.clocks is None:
            return "等待同帧姿态和按键"
        if self.cal is None:
            return "直立并按右手 A"
        if self.ref is None:
            return "正在缓存 200 ms"
        return "双扳机退出" if self.active else ("双扳机进入" if self.buttons.armed else "请先松开双扳机")

    def stop(self, reason):
        if self.active:
            self.reason = reason
            self.stops += 1
            self.events.append("停止推理 · " + reason + "，恢复后须重新按双扳机")
        if not self.gap:
            self.events.append("输入中断 · " + reason)
        self.gap = True
        self.rx.reset()
        self.ref = self.released = None
        self.buttons = Buttons()
        self.prev_a = True

    def poll(self, packet, now):
        self.events.clear()
        if self.clocks and now-self.clocks[1] >= TIMEOUT and not self.gap:
            self.stop("100 ms 未收到新采样")
        if packet is None:
            return
        try:
            frame, ctrl = packet["frame"], packet["controls"]
            clocks = tuple(frame[k] for k in ("sequence", "received_monotonic_ns",
                                              "measurement_timestamp_ns", "timestamp_ns"))
            if not all(type(v) is int and v > 0 for v in clocks):
                raise ValueError
            seq, received, measured, stamp = clocks
            if not 0 <= now-received < TIMEOUT:
                self.stop("过期或异常时间戳")
                return
            if self.clocks is not None:
                if clocks == self.clocks:
                    return
                if any(v <= old for v, old in zip(clocks, self.clocks)):
                    self.stop("采样时钟或序号异常")
                    return
            pose = np.asarray(frame["body"], dtype=float)
            a = ctrl["buttons"][0]
            left, right = map(float, ctrl["analogs"][:2])
            if (type(a) is not bool or not (0 <= left <= 1 and 0 <= right <= 1)
                    or pose.shape != (24, 7) or not np.isfinite(pose).all()
                    or np.any(abs(pose[:, :3]) > 100)
                    or np.any(abs(np.linalg.norm(pose[:, 3:], axis=1) - 1) > .15)):
                raise ValueError
        except (KeyError, ValueError, TypeError, IndexError, OverflowError):
            self.stop("姿态或手柄数据异常")
            return
        if self.gap and self.clocks is not None:
            self.events.append(f"新采样恢复 · 两次接收间隔 {(received-self.clocks[1])/1e6:.1f} ms")
        self.gap = False
        self.clocks, self.pose, self.triggers = clocks, pose, (left, right)
        if a and not self.prev_a and not self.active and max(left, right) < .2:
            self.rx.recalibrate()
            self.cal = self.ref = self.released = None
            self.buttons = Buttons()
            self.reason = ""
            if self.rx.window.calibrate(dict(timestamp_monotonic=received/1e9, body_poses_np=pose)):
                self.cal = pose.copy()
                self.events.append("右手 A 标定成功")
            else:
                self.events.append("标定失败，请直立并重新按右手 A")
        self.prev_a = a
        if self.cal is None:
            return
        self.ref = self.rx.feed(frame, now)
        if self.ref is None:
            if self.active:
                self.stop("参考窗口无效")
            return
        # Arm only after a stable release on fresh samples. Do not delay an
        # already armed press or use repeated polls to prove a release.
        if max(left, right) < .2:
            self.buttons.first = None
            if self.released is None:
                self.released = received
            if received-self.released < RELEASE:
                self.buttons.armed = False
                return
        else:
            self.released = None
        was_active = self.active
        self.buttons.update(received/1e9, left, right, True)
        if self.active != was_active:
            self.reason = ""
            if self.active:
                self.episode += 1
                self.events.append(f"双扳机进入 · 第 {self.episode} 段")
            else:
                self.events.append("双扳机主动退出")


def main():
    import xrobotoolkit_sdk as sdk
    from shadow import Receiver, fixture, here, infer, trt
    from read_only import State

    infer(fixture["refs"][0])
    session = str(time.time_ns())
    state = Session(Receiver())
    samples = []
    keys = ("index", "stamp", "pose", "cal", "proprio", "root_quat_hist",
            "ref_kp", "action", "ms", "episode", "clocks", "triggers")

    def flush():
        if samples:
            path = here / f"backpack_{session}_{samples[0][0]:06d}.npz"
            np.savez(path, **dict(zip(keys, map(np.stack, zip(*samples)))))
            samples.clear()

    def compute(index, now, pose, cal, ref, episode, clocks, triggers, first):
        if first:
            robot.reset()
        tic = time.monotonic_ns()
        joint, err = robot.step(ref)
        elapsed = (time.monotonic_ns()-tic)/1e6
        samples.append((index, now, pose, cal, trt.data["proprio"][0].copy(),
                        trt.data["root_quat_hist"][0].copy(), ref, robot.action.copy(),
                        elapsed, episode, clocks, triggers))
        if len(samples) >= 100:
            flush()
        if first or index % 50 == 0:
            print(f"只读计算 {index} | 最大目标差 {joint} {np.degrees(err):.1f}° | {elapsed:.2f} ms")

    print("同帧只读测试 | 不发电机指令 | 右手 A 标定 | 双扳机切换 | Ctrl+C 结束")
    get_frame = sdk.get_operator_frame
    sdk.init()
    robot = None
    try:
        robot = State()
        count = last_episode = due = warm = report = 0
        status = ""
        job = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            while True:
                if job is not None and job.done():
                    job.result()
                    job = None
                packet = get_frame()
                now = time.monotonic_ns()
                state.poll(packet, now)
                for event in state.events:
                    print(now, event, "| 序号", state.clocks[0] if state.clocks else "-", "| 推理帧", count)
                    if event == "右手 A 标定成功":
                        np.save(here / f"cal_{session}.npy", state.cal)
                if job is None:
                    if state.active and now >= due:
                        first = state.episode != last_episode
                        job = pool.submit(compute, count, now, state.pose, state.cal, state.ref,
                                          state.episode, state.clocks, state.triggers, first)
                        last_episode = state.episode
                        count += 1
                        due = now+20_000_000 if first or now-due >= 20_000_000 else due+20_000_000
                        warm = now+1_000_000_000
                    elif not state.active and now >= warm:
                        job = pool.submit(infer, fixture["refs"][0])
                        warm = now+1_000_000_000
                if status != state.status or now >= report:
                    status = state.status
                    print(f"{status} | {state.hint} | 累计推理 {count} | 异常暂停 {state.stops}")
                    if packet is None and state.clocks is None and sdk.get_body_frame() is not None:
                        print("收到全身姿态，尚无同帧手柄信息，未启用推理")
                    report = now + 2_000_000_000
                time.sleep(.003)
    finally:
        try:
            flush()
        finally:
            if robot is not None:
                robot.close()
            sdk.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
