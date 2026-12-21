"""Offline regression tests for paired_ro. No SDK initialization or robot processes."""
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import paired_ro
import shadow

from paired_ro import Session, TIMEOUT
from shadow import Receiver, fixture, infer

MS = 1_000_000


def make_packet(seq, t, body, left=0., right=0., a=False):
    frame = dict(sequence=seq, timestamp_ns=t+10, received_monotonic_ns=t,
                 measurement_timestamp_ns=t+1, body=body.tolist())
    controls = dict(buttons=[a, False, False, False, False], analogs=[left, right, 0., 0.])
    return dict(frame=frame, controls=controls)


def test_arrival_order():
    """One fresh packet was in the SDK before the 100 ms polling deadline."""
    assert TIMEOUT == 100_000_000
    body = fixture["frames"][0]

    def running():
        s = Session(Receiver())
        base = time.monotonic_ns()
        for seq in range(1, 21):
            t = base + seq*20*MS
            trigger = float(seq == 20)
            packet = make_packet(seq, t, body, trigger, trigger, seq == 2)
            s.poll(packet, t)
        assert s.active and s.ref is not None
        return s, t, packet

    for interval in (99_500_000, TIMEOUT-1):
        s, t, old = running()
        resets = s.rx.resets
        s.poll(old, t+97*MS)
        received = t+interval
        fresh = make_packet(21, received, body)
        s.poll(fresh, t+100_036_136)
        assert s.active and s.stops == 0 and not s.gap and s.episode == 1
        assert s.rx.resets == resets and s.rx.last == (21, received)
        assert s.ref is not None and np.isfinite(s.ref).all()
        s.poll(fresh, received+TIMEOUT-1)
        assert s.active
        s.poll(fresh, received+TIMEOUT)
        assert not s.active and s.stops == 1 and s.ref is None

    for interval in (TIMEOUT, TIMEOUT+1, 121*MS):
        s, t, _ = running()
        fresh = make_packet(21, t+interval, body, 1., 1.)
        s.poll(fresh, t+interval+1)
        assert not s.active and s.stops == 1 and s.ref is None
        assert s.rx.last == (21, t+interval) and len(s.rx.window.samples) == 1
        for i in range(1, 17):
            now = t+interval+i*20*MS
            s.poll(make_packet(21+i, now, body, 1., 1.), now)
        assert s.ref is not None and not s.active and s.stops == 1

    for kind in ("absent", "stale", "future", "rollback", "bad_pose"):
        s, t, _ = running()
        now = t+101*MS
        received = {"stale": now-TIMEOUT, "future": now+1}.get(kind, t+99*MS)
        p = make_packet(21, received, body)
        if kind == "rollback":
            p["frame"]["measurement_timestamp_ns"] = t
        if kind == "bad_pose":
            p["frame"]["body"][0][0] = float("nan")
        s.poll(None if kind == "absent" else p, now)
        assert not s.active and s.stops == 1 and s.ref is None and not s.rx.window.samples
    print("PASS: 99.5 ms arrival at 100.036136 ms poll, 100 ms boundary, stale and invalid frames")


def test_session():
    s = Session(Receiver())
    now = time.monotonic_ns()
    seq = 0
    body = fixture["frames"][0]

    def send(l=0., r=0., a=False, delta=20):
        nonlocal now, seq
        now += delta*MS
        seq += 1
        p = make_packet(seq, now, body, l, r, a)
        s.poll(p, now)
        return p

    send(a=True)
    assert s.cal is None
    send()
    send(a=True)
    assert s.cal is not None
    for _ in range(9):
        send()
        assert s.ref is None
    send()
    assert s.ref is not None
    for _ in range(5):
        send()
    send(1., 0.)
    send(1., 1.)
    assert s.active
    for _ in range(15):
        send(1., 1.)
    send()
    send(1., 1.)
    assert s.active and s.episode == 1  # no rearm after 20 ms bounce
    for _ in range(7):
        send()
    send(1., 1.)
    assert not s.active and not s.reason and s.stops == 0
    for _ in range(6):
        send()
    p = send(1., 1.)
    assert s.active
    # Repeated reads cannot refresh the input clock.
    s.poll(p, now+TIMEOUT-1)
    assert s.active
    s.poll(None, now+TIMEOUT)
    assert not s.active and s.ref is None and s.reason and s.stops == 1
    label = s.status
    s.poll(p, now+TIMEOUT+MS)
    assert s.stops == 1
    send(1., 1., delta=160)
    for _ in range(9):
        send(1., 1.)
        assert s.ref is None
    for _ in range(20):
        send(1., 1.)
        assert not s.active and s.status == label
    assert s.ref is not None
    for _ in range(6):
        send()
    send(1., 1.)
    assert s.active and s.episode == 3 and s.stops == 1
    # A new frame arriving on the first poll after a long stall must also stop.
    send(1., 1., delta=121)
    assert not s.active and s.stops == 2 and s.ref is None
    for _ in range(17):
        send()
    send(1., 0.)
    for _ in range(12):
        send(1., 0.)
    send(1., 1.)
    assert not s.active
    for _ in range(6):
        send()
    p = send(1., 1.)
    assert s.active
    old = list(s.clocks)
    p["frame"]["sequence"] -= 1
    s.poll(p, now+1)
    assert not s.active and s.stops == 3 and s.ref is None
    assert list(s.clocks) == old
    for _ in range(17):
        send()
    send(1., 1.)
    send(float("nan"), 0.)
    assert not s.active and s.stops == 4
    print("PASS: held triggers, bounce, release, explicit exit, timeout, refill, rollback, bad controls")


def test_reference():
    s = Session(Receiver())
    start = time.monotonic_ns()
    frames = fixture["frames"]
    s.poll(make_packet(1, start, frames[0]), start)
    refs = []
    for i, body in enumerate(frames):
        t = start + (i+1)*20*MS
        p = make_packet(i+2, t, body, a=(i == 0))
        s.poll(p, t)
        s.poll(p, t+MS)
        if s.ref is not None:
            refs.append(s.ref.copy())
    np.testing.assert_allclose(refs, fixture["refs"], atol=1e-5, rtol=1e-5)
    actions = np.stack([infer(r) for r in refs])
    np.testing.assert_allclose(actions, fixture["actions"], atol=1e-4, rtol=1e-4)
    print("PASS: 141 reference windows and TensorRT actions")


def test_steady():
    s = Session(Receiver(), steady=True)
    now = time.monotonic_ns()
    seq = 0
    rest = fixture["frames"][0].copy()
    raised = rest.copy()
    raised[21, 1] += .085

    def send(pose, a=False, trigger=0.):
        nonlocal now, seq
        now += 20*MS
        seq += 1
        s.poll(make_packet(seq, now, pose, trigger, trigger, a), now)

    send(rest)
    send(raised, a=True)
    for _ in range(35):
        send(raised)
    assert s.cal is None and s.pending is not None
    for _ in range(25):
        send(rest)
    assert s.cal is None
    send(rest, trigger=1.)
    for _ in range(25):
        send(rest)
    assert s.cal is None
    send(rest)
    np.testing.assert_array_equal(s.cal, rest)
    assert s.pending is None and s.ref is None and not s.active
    for _ in range(17):
        send(rest)
    send(rest, trigger=1.)
    assert s.active
    for _ in range(6):
        send(rest)
    send(rest, trigger=1.)
    assert not s.active
    send(rest, a=True)
    send(rest)
    now += TIMEOUT
    s.poll(None, now)
    for _ in range(32):
        send(rest)
    assert s.cal is None and s.pending is None
    send(raised, a=True)
    for _ in range(401):
        send(raised)
    assert s.cal is None and s.pending is None
    print("PASS: steady calibration, raised hand, fresh release, timeout and cancellation")


def test_runner():
    """Exercise the actual main loop with a synthetic clocked source and no DDS."""
    import read_only

    class RecordedState:
        def __init__(self):
            self.action = np.zeros(29)

        def reset(self):
            pass

        def step(self, ref):
            self.action = infer(ref)
            return "mock", 0.

        def close(self):
            pass

    class Source:
        def init(self):
            self.start = time.monotonic_ns()
            self.frame = None
            self.last = -1

        def get_operator_frame(self):
            t = time.monotonic_ns()
            k = (t-self.start)//(10*MS)
            if k >= 245:
                raise KeyboardInterrupt
            if 90 <= k < 110:
                return self.frame
            if k != self.last:
                trigger = float(55 <= k < 70 or 110 <= k < 160 or 185 <= k < 205 or 225 <= k < 240)
                self.frame = make_packet(k+1, t, fixture["frames"][0], trigger, trigger, 10 <= k < 20)
                self.last = k
            return self.frame

        def get_body_frame(self):
            return None

        def close(self):
            pass

    with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"xrobotoolkit_sdk": Source()}), \
            patch.object(read_only, "State", RecordedState), patch.object(shadow, "here", Path(tmp)):
        try:
            paired_ro.main()
        except KeyboardInterrupt:
            pass
        files = sorted(Path(tmp).glob("backpack_*.npz"))
        assert files
        events = next(Path(tmp).glob("events_*.log")).read_text(encoding="utf8")
        assert "100 ms 未收到新采样" in events and "双扳机主动退出" in events
        records = [dict(np.load(f)) for f in files]
        seq = np.concatenate([r["clocks"][:, 0] for r in records])
        episode = np.concatenate([r["episode"] for r in records])
        np.testing.assert_array_equal(np.unique(episode), [1, 2])
        assert all((56 <= k <= 90) if e == 1 else (186 <= k <= 225) for k, e in zip(seq, episode))
        print("PASS: threaded inference, no automatic restart, capture and clean shutdown", len(seq))


if __name__ == "__main__":
    test_arrival_order()
    test_session()
    test_steady()
    test_reference()
    test_runner()
