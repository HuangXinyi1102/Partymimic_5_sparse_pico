"""PICO and TensorRT dry run only. No DDS, actuator, or robot state interfaces."""
import time
import sys
import math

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
    try:
        while True:
            pose=np.array(x.get_body_joints_pose(),dtype=float,copy=True)
            now=time.monotonic_ns()
            t=now/1e9
            if pose.shape==(24,7) and np.isfinite(pose).all() and not np.array_equal(last,pose):
                last=pose
                seq+=1
                pos=pose[JOINTS,:3]@BASIS.T
                if np.min(np.linalg.norm(pose[JOINTS,3:],axis=1))<.5 or (not rx.window.calibrated and
                    (pos[0,2]-pos[4:,2].mean()<.35 or np.linalg.norm(pos[4,:2]-pos[5,:2])<.08)):
                    rx.reset()
                    ref=None
                else:
                    ref=rx.feed(dict(sequence=seq,received_monotonic_ns=now,body=pose),now)
            else:
                rx.feed(None,now)
            if rx.last is None:
                ref=None
            left,right=x.get_left_trigger(),x.get_right_trigger()
            active=b.update(t,left,right,ref is not None)
            status='等待有效全身姿态和缓存' if ref is None else ('推理中' if active else '待机')
            if not active:
                robot.reset()
            if active and t>=next_run:
                joint,err=robot.step(ref)
                if count%50==0: print("目标与实测最大偏差(rad)",joint,round(err,3))
                count+=1
                next_run=t+.02
            if status!=state or t>=report:
                print(f'{status} | 左 {left:.2f} 右 {right:.2f} | 累计推理 {count} | 断流重置 {rx.resets}')
                state=status
                report=t+2
            time.sleep(.003)
    finally:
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
