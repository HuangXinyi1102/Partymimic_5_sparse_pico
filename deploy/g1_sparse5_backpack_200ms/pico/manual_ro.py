"""PICO and TensorRT dry run only. No DDS, actuator, or robot state interfaces."""
import time
import sys
import math
from concurrent.futures import ThreadPoolExecutor

class Buttons:
    def __init__(self):
        self.active=False
        self.armed=False
        self.first=None

    def update(self,now,l,r,ready):
        if not ready or not all(math.isfinite(x) and 0<=x<=1 for x in (l,r)):
            self.__init__()
        elif max(l,r)<.2:
            self.armed=True
            self.first=None
        elif self.armed:
            if self.first is None and max(l,r)>=.8:
                self.first=now
            if self.first is not None:
                if now-self.first>.2:
                    self.armed=False
                elif min(l,r)>=.8:
                    self.active=not self.active
                    self.armed=False
        return self.active

def test():
    b=Buttons()
    for t,l,r,ready,expected in [
        (0,1,1,1,0),(.1,0,0,1,0),(.2,1,0,1,0),(.5,1,1,1,0),
        (.6,0,0,1,0),(.7,1,0,1,0),(.8,1,1,1,1),(1,1,1,1,1),
        (2,0,0,1,1),(3,1,1,1,0),(4,0,0,1,0),(5,1,1,1,1),
        (6,1,1,0,0),(7,1,1,1,0)]:
        assert b.update(t,l,r,ready)==expected
    print('PASS: release, timing, toggle, hold, dropout, reconnect')

def main():
    import xrobotoolkit_sdk as x
    import numpy as np
    from shadow import Receiver,infer,fixture,JOINTS,BASIS
    infer(fixture['refs'][0])
    rx=Receiver()
    b=Buttons()
    last=None
    seq=count=0
    ref=None
    state=''
    next_run=report=0
    print('离线测试 | G1 实时只读状态 | 无电机输出 | Ctrl+C 结束')
    from read_only import State
    x.init()
    robot=State()
    from shadow import trt,here
    prev_a=True
    calibrated=False
    fresh=prevfresh=0
    samples=[]
    def flush():
        if samples:
            np.savez(here/f"backpack_{session}_{samples[0][0]:06d}.npz",
                     **dict(zip(("index","stamp","pose","cal","proprio","root_quat_hist","ref_kp","action","ms"),
                                map(np.stack,zip(*samples)))))
            samples.clear()
    session=str(time.time_ns())
    start_pose=None
    print("等待右手 A 键标定")
    pool=ThreadPoolExecutor(max_workers=1)
    job=None
    first_pending=True
    next_warm=0
    last_active=False
    def compute(ref,pose,cal,stamp,idx,first):

        if first:
            robot.reset()
        tic=time.monotonic_ns()
        joint,err=robot.step(ref)
        ms=(time.monotonic_ns()-tic)/1e6
        samples.append((idx,stamp,pose,cal,trt.data['proprio'][0].copy(),
                        trt.data['root_quat_hist'][0].copy(),ref,robot.action.copy(),ms))
        if len(samples)>=100: flush()
        if first or idx%50==0:
            print("backpack_200ms",idx,joint,round(err,3),"ms",round(ms,2))
        return ms
    try:
        while True:
            if job is not None and job.done():
                ms=job.result()
                if isinstance(ms,float) and ms>20:
                    print('overrun_ms',round(ms,2))
                job=None
            pose=np.array(x.get_body_joints_pose(),dtype=float,copy=True)
            ns=time.monotonic_ns()
            t=ns/1e9
            left,right=x.get_left_trigger(),x.get_right_trigger()
            a=bool(x.get_A_button())
            valid=(pose.shape==(24,7) and np.isfinite(pose).all() and
                   np.min(np.linalg.norm(pose[JOINTS,3:],axis=1))>=.5)
            changed=valid and not np.array_equal(last,pose)
            if changed:
                fresh=ns
                last=pose
                seq+=1
            if a and not prev_a and not b.active and max(left,right)<.2:
                if valid and ns-fresh<100_000_000:
                    rx.recalibrate()
                    ref=None
                    calibrated=rx.window.calibrate(dict(timestamp_monotonic=t,body_poses_np=pose))
                    if calibrated:
                        start_pose=pose.copy()
                        np.save(here/f'cal_{session}.npy',pose)
                        print('A 标定成功',seq)
                else:
                    print('A ignored: stale pose')
            prev_a=a
            if not calibrated:
                if t>=report:
                    print('等待 A | 姿态变化',seq,'有效',valid,'A',a)
                    report=t+2
                time.sleep(.003)
                continue
            resets=rx.resets
            if changed:
                ref=rx.feed(dict(sequence=seq,received_monotonic_ns=ns,body=pose),ns)
            else:
                rx.feed(None,ns)
            if resets!=rx.resets:
                print('reset',ns,'gap_ms',(ns-prevfresh)/1e6,'valid',valid)
            if changed: prevfresh=ns
            if rx.last is None:
                ref=None
            active=b.update(t,left,right,ref is not None)
            status='等待有效全身姿态和缓存' if ref is None else ('推理中' if active else '待机')
            if active!=last_active:
                last_active=active
                first_pending=True
            if job is None:
                if active and t>=next_run:
                    job=pool.submit(compute,ref.copy(),pose.copy(),start_pose.copy(),ns,count,first_pending)
                    first_pending=False
                    count+=1
                    next_run=max(t,t+.02 if next_run<t-.02 else next_run+.02)
                    next_warm=t+1
                elif not active and t>=next_warm:
                    job=pool.submit(infer,fixture['refs'][0])
                    next_warm=t+1
            if status!=state or t>=report:
                print(f'{status} | 左 {left:.2f} 右 {right:.2f} | 累计推理 {count} | 断流重置 {rx.resets}')
                state=status
                report=t+2
            time.sleep(.003)
    finally:
        pool.shutdown(wait=True)
        flush()
        if job is not None: job.result()
        robot.close()
        x.close()

if __name__=='__main__':
    if sys.argv[1:]==['--test']:
        test()
    else:
        try:
            main()
        except KeyboardInterrupt:
            pass
