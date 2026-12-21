"""Read-only PICO/G1 diagnostics. No publisher. Use only coherent operator frames."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from manual_ro import Buttons
from window_np import TIMEOUT_NS as TIMEOUT

RELEASE = 80_000_000


class NeutralHold:
    """Read-only calibration aid. Never synthesize a pose or adjust wrist targets."""
    def __init__(self, now):
        self.end = now + 8_000_000_000
        self.start = None
        self.hint = "松开 A 和双扳机，双手自然下垂"

    def ready(self, now, pose, released):
        # PICO uses y-up. Compare both wrists relative to the tracked pelvis.
        wrists = pose[[20, 21], :3] - pose[0, :3]
        quat = pose[[20, 21], 3:]
        quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        dy = abs(wrists[0, 1] - wrists[1, 1])
        if not released or dy > .04 or np.any((wrists[:, 1] < -.22) | (wrists[:, 1] > .04)):
            self.start = None
            self.hint = (f"请双手自然下垂，左右腕高度差 {100*dy:.1f} cm" if released
                         else "松开 A 和双扳机，双手自然下垂")
            return False
        if (self.start is None or np.max(np.linalg.norm(wrists-self.pos, axis=1)) > .025
                or np.min(np.abs(np.sum(quat*self.quat, axis=1))) < np.cos(np.deg2rad(6))):
            self.start, self.pos, self.quat = now, wrists, quat
        self.hint = "双手保持不动 0.5 秒"
        return now - self.start >= 500_000_000


class Session:
    """Latch an interrupted run until a new, deliberate two-trigger gesture."""

    def __init__(self, receiver, steady=False):
        self.rx = receiver
        self.steady = steady
        self.pending = None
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
        if self.pending is not None:
            return "等待双手放稳"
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
        if self.pending is not None:
            return self.pending.hint
        if self.cal is None:
            return "直立并按右手 A"
        if self.ref is None:
            return "正在缓存 200 ms"
        return "双扳机退出" if self.active else ("双扳机进入" if self.buttons.armed else "请先松开双扳机")

    def stop(self, reason):
        if self.pending is not None:
            self.pending = None
            self.events.append("采样中断，取消标定，请重新按 A")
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
        if packet is None:
            if self.clocks and now-self.clocks[1] >= TIMEOUT and not self.gap:
                self.stop("100 ms 未收到新采样")
            return
        try:
            frame, ctrl = packet["frame"], packet["controls"]
            clocks = tuple(frame[k] for k in ("sequence", "received_monotonic_ns",
                                              "measurement_timestamp_ns", "timestamp_ns"))
            if not all(type(v) is int and v > 0 for v in clocks):
                raise ValueError
            seq, received, measured, stamp = clocks
            if now-received >= TIMEOUT:
                self.stop("100 ms 未收到新采样" if clocks == self.clocks else "采样已过期")
                return
            if received > now:
                self.stop("异常时间戳")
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
        # The SDK can receive a fresh frame just before we poll. Judge a
        # validated successor by its arrival gap, not by the time we read it.
        if self.clocks is not None and not self.gap:
            interval = received-self.clocks[1]
            if interval >= TIMEOUT:
                self.stop(f"100 ms 未收到新采样，接收间隔 {interval/1e6:.3f} ms")
            elif now-self.clocks[1] >= TIMEOUT:
                self.events.append(f"新帧按时到达 · 接收间隔 {interval/1e6:.3f} ms"
                                   f" · 检查时距上一帧 {(now-self.clocks[1])/1e6:.3f} ms")
        if self.gap and self.clocks is not None:
            self.events.append(f"新采样恢复 · 两次接收间隔 {(received-self.clocks[1])/1e6:.1f} ms")
        self.gap = False
        self.clocks, self.pose, self.triggers = clocks, pose, (left, right)
        request = a and not self.prev_a and not self.active and max(left, right) < .2
        self.prev_a = a
        if request:
            self.rx.recalibrate()
            self.cal = self.ref = self.released = None
            self.buttons = Buttons()
            self.reason = ""
            if self.steady:
                self.pending = NeutralHold(received)
                self.events.append("已收到 A，请松开按键并自然垂手，保持半秒")
        if self.pending is not None:
            if received >= self.pending.end:
                self.pending = None
                self.events.append("未等到稳定姿态，标定取消，请重新按 A")
                return
            if not self.pending.ready(received, pose, not a and max(left, right) < .2):
                return
            self.pending = None
            request = True
        if request:
            if self.rx.window.calibrate(dict(timestamp_monotonic=received/1e9, body_poses_np=pose)):
                self.cal = pose.copy()
                self.events.append("右手 A 标定成功")
                self.events.append(f"标定时右腕相对左腕高度 {(pose[21,1]-pose[20,1])*100:+.1f} cm")
            else:
                self.events.append("标定失败，请直立并重新按右手 A")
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


def main(steady=False):
    import xrobotoolkit_sdk as sdk
    from shadow import Receiver, fixture, here, infer, trt
    from read_only import State

    infer(fixture["refs"][0])
    session = str(time.time_ns())
    state = Session(Receiver(), steady=steady)
    event_file = here / f"events_{session}.log"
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
    if steady:
        print("稳定标定 | 按下再松开 A，双手自然下垂并保持半秒 | 8 秒超时")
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
                if state.events:
                    with event_file.open("a", encoding="utf8") as log:
                        for event in state.events:
                            seq = state.clocks[0] if state.clocks else "-"
                            line = f"{now} {event} | 序号 {seq} | 推理帧 {count}"
                            print(line)
                            print(line, file=log)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steady", action="store_true")
    try:
        main(steady=parser.parse_args().steady)
    except KeyboardInterrupt:
        pass
