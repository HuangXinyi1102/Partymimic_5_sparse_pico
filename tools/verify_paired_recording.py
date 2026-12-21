"""Run from the backpack's pico directory over stdin, with TensorRT but no PICO or DDS."""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from paired_ro import Session
from shadow import trt, here, Receiver, infer
from test_paired_ro import make_packet


def check():
    paths = sorted(here.glob("backpack_1797663465290407502_*.npz"))
    blocks = [dict(np.load(f)) for f in paths]
    data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    np.testing.assert_array_equal(data["index"], np.arange(902))
    errors = []
    for i in data["index"]:
        for key in ["proprio", "root_quat_hist"]:
            trt.data[key][0] = data[key][i]
        errors.append(np.max(np.abs(infer(data["ref_kp"][i]) - data["action"][i])))
    print("Recorded input vs current TensorRT max abs difference", len(errors), max(errors))
    assert max(errors) < 1e-4

    # The old run lacks raw button samples and SDK clocks. Exercise the new
    # gate with scripted controls and clocks separately from backend equality.
    session = Session(Receiver())
    start = time.monotonic_ns()

    def send(k, body, a=False, trigger=0.):
        now = start + k*20_000_000
        session.poll(make_packet(k+1, now, body, trigger, trigger, a), now)

    for k in range(18):
        send(k, data["cal"][0], a=(k == 1))
    k = 18
    trials = np.split(data["index"], np.where(np.diff(data["stamp"]) > 100e6)[0]+1)
    for n, ids in enumerate(trials, 1):
        if n > 1:
            for _ in range(17):
                send(k, data["pose"][ids[0]])
                k += 1
        for i in ids:
            send(k, data["pose"][i], trigger=float(i == ids[0]))
            assert session.active and session.episode == n and np.isfinite(session.ref).all()
            k += 1
        if n == 1:
            send(k, data["pose"][ids[-1]], trigger=1.)
            k += 1
            assert not session.active and not session.reason
        else:
            k += 6
            session.poll(None, start+k*20_000_000)
            assert not session.active and session.reason
    print("Recorded poses + synthetic controls, samples/episodes/timeouts",
          len(data["pose"]), session.episode, session.stops)
    assert (session.episode, session.stops) == (4, 3)


if __name__ == "__main__":
    check()
