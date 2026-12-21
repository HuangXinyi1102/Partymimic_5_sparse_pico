"""Orin input-only test. Fixed recorded state, no robot I/O."""
import argparse
import signal
import os
from pathlib import Path
import time
import numpy as np
from window_np import PicoWindow, JOINTS, BASIS, TIMEOUT_NS
here = Path(__file__).resolve().parent
os.chdir(here.parent)
import trt_local as trt

fixture = dict(np.load(here/'fixture.npz'))
state = dict(np.load('g1_sparse5.check.npz'))
for key in ('proprio','root_quat_hist'):
    trt.data[key][0] = state[key]

def infer(ref):
    if ref.shape != (462,) or not np.isfinite(ref).all():
        raise ValueError('Invalid reference')
    trt.data['ref_kp'][0] = ref
    action = trt.run(0).copy()
    if not np.isfinite(action).all():
        raise ValueError('Invalid model output')
    return action

class Receiver:
    def __init__(self):
        self.window = PicoWindow(fixture['neutral'],10,.02)
        self.last = None
        self.resets = 0
        self.count = 0

    def reset(self):
        if self.last is not None:
            self.resets += 1
        self.last = None
        self.window.samples.clear()

    def recalibrate(self):
        """Only an explicit operator request may discard the session calibration."""
        self.reset()
        self.window = PicoWindow(fixture['neutral'],10,.02)

    def feed(self, packet, now):
        if packet is None:
            if self.last and now-self.last[1] >= TIMEOUT_NS:
                self.reset()
            return
        seq = int(packet['sequence'])
        stamp = int(packet['received_monotonic_ns'])
        if stamp<=0 or not 0<=now-stamp<TIMEOUT_NS:
            self.reset()
            return
        if self.last:
            prev, t = self.last
            if seq==prev:
                if now-t >= TIMEOUT_NS:
                    self.reset()
                return
            if seq<prev or stamp<=t:
                self.reset()
                return
            # A new valid arrival starts a new window only after a real gap.
            if stamp-t >= TIMEOUT_NS:
                self.reset()
        body = np.asarray(packet['body'],dtype=float)
        if body.size!=168 or not np.isfinite(body).all():
            self.reset()
            return
        if np.any(np.linalg.norm(body.reshape(24,7)[JOINTS,3:],axis=1)<.5):
            self.reset()
            return
        sample = dict(timestamp_ns=stamp,timestamp_monotonic=time.monotonic(),
                      body_poses_np=body.reshape(24,7))
        if not self.window.calibrated and not self.window.calibrate(sample):
            return
        self.last = seq,stamp
        self.count += 1
        return self.window.update(sample)

def test():
    rx=Receiver()
    refs=[]; actions=[]; indices=[]; durations=[]
    for i,b in enumerate(fixture['frames']):
        t=1_000_000_000+i*20_000_000
        p=dict(sequence=i,received_monotonic_ns=t,body=b)
        start=time.perf_counter()
        r=rx.feed(p,t)
        if r is not None:
            refs.append(r); indices.append(i); actions.append(infer(r))
            durations.append((time.perf_counter()-start)*1000)
        assert rx.feed(p,t) is None
    np.testing.assert_array_equal(indices,fixture['indices'])
    np.testing.assert_allclose(refs,fixture['refs'],atol=1e-5,rtol=1e-5)
    np.testing.assert_allclose(actions,fixture['actions'],atol=1e-4,rtol=1e-4)
    original=rx.window.scale
    origin=rx.window.origin.copy()
    assert rx.feed(None,t+110_000_000) is None
    assert rx.window.calibrated and not rx.window.samples
    assert rx.feed(p,t+110_000_000) is None
    squat=fixture['frames'][0].copy()
    squat[0,1]-=.2
    for k in range(11):
        stamp=t+500_000_000+k*20_000_000
        q=dict(sequence=k,received_monotonic_ns=stamp,body=squat)
        r=rx.feed(q,stamp)
        assert (r is None)==(k<10)
        assert rx.window.scale==original
        np.testing.assert_array_equal(rx.window.origin,origin)
    assert np.isfinite(infer(r)).all()
    assert rx.feed(dict(q,sequence=1),stamp) is None
    assert rx.window.calibrated and not rx.window.samples
    rx.recalibrate()
    assert not rx.window.calibrated
    assert rx.feed(q,stamp) is None and rx.window.calibrated
    assert abs(rx.window.scale-original)>.1
    print('PASS: timeout, stale input, squat reconnect, 200 ms refill, sequence rollback, manual calibration')
    print('frames,first,ref_max,action_max,ms p50/p95/max:',len(refs),indices[0],
          np.max(abs(refs-fixture['refs'])),np.max(abs(actions-fixture['actions'])),
          np.percentile(durations,[50,95,100]))

def live(seconds):
    import xrobotoolkit_sdk as sdk
    rx=Receiver()
    requested=False
    def request_calibration(signum, frame):
        nonlocal requested
        requested=True
    signal.signal(signal.SIGUSR1,request_calibration)
    print('Manual calibration: stand upright, then run kill -USR1',os.getpid())
    sdk.init()
    try:
        start=time.monotonic()
        due=start
        report=start+5
        runs=packets=changes=valid=0
        prev=None
        ranges=[]
        while time.monotonic()-start<seconds:
            if requested:
                requested=False
                rx.recalibrate()
                print('Manual calibration requested, waiting for fresh pose')
            packet=sdk.get_body_frame()
            if packet is not None:
                packets+=1
            # Poll pose directly. Timestamp only changed poses on this host.
            b=np.array(sdk.get_body_joints_pose(),dtype=float,copy=True)
            ns=time.monotonic_ns()
            r=None
            if b.shape==(24,7) and np.isfinite(b).all() and not np.array_equal(b,prev):
                prev=b
                changes+=1
                pos=b[JOINTS,:3]@BASIS.T
                height=pos[0,2]-pos[4:,2].mean()
                width=np.linalg.norm(pos[4,:2]-pos[5,:2])
                qmin=np.linalg.norm(b[JOINTS,3:],axis=1).min()
                ranges.append((height,width,qmin))
                if qmin>=.5 and (rx.window.calibrated or (height>=.35 and width>=.08)):
                    valid+=1
                    r=rx.feed(dict(sequence=changes,received_monotonic_ns=ns,body=b),ns)
                else:
                    rx.feed(None,ns)
            else:
                rx.feed(None,ns)
            now=time.monotonic()
            if r is not None and now>=due:
                infer(r)
                runs+=1
                due=max(due+.02,now)
            if now>=report:
                print('hits changes valid inputs resets outputs',packets,changes,valid,rx.count,rx.resets,runs)
                if ranges:
                    print('height width qmin median',np.median(ranges,axis=0))
                    ranges.clear()
                report+=5
            time.sleep(.002)
        print('total',packets,rx.count,rx.resets,runs)
    finally:
        sdk.close()

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--live-seconds',type=int,default=0)
    args=cli.parse_args()
    for _ in range(20):
        infer(fixture['refs'][0])
    if args.live_seconds:
        live(args.live_seconds)
    else:
        test()
