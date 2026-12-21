"""Read-only shadow inference. Does not create any robot publisher."""
import subprocess, threading, time
from collections import deque
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from shadow import trt, infer, fixture, here

class State:
    def __init__(self):
        cfg=yaml.safe_load((here.parent/'g1_sparse5.yaml').read_text())
        self.names=cfg['joint_names_simulation']
        self.default=np.array([cfg['default_joint_pos'][k] for k in self.names])
        self.scale=np.array([cfg['action_scale'][k] for k in self.names])
        self.history=deque(maxlen=10)
        self.latest=None
        self.reset()
        self.proc=subprocess.Popen([str(here/'g1_read_state'),'eno1','--stream'],stdout=subprocess.PIPE)
        threading.Thread(target=self.read,daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            row=np.fromstring(line,sep=' ')
            if row.size==66 and np.isfinite(row).all():
                self.latest=row

    def reset(self):
        self.history.clear()
        self.action=np.zeros(29)

    def close(self):
        self.proc.terminate()
        self.proc.wait()

    def step(self,ref):
        row=self.latest
        if row is None or not 0<=time.monotonic_ns()-row[0]<40_000_000:
            self.reset()
            raise RuntimeError('G1 state unavailable or stale')
        q,dq,quat,gyro=np.split(row[1:],[29,58,62])
        gravity=-Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()[2]
        self.history.append((np.r_[q-self.default,dq,gyro,gravity,self.action],np.r_[quat,ref[3:7]]))
        while len(self.history)<10:
            self.history.append(self.history[0])
        for key,v in zip(('proprio','root_quat_hist'),zip(*self.history)):
            trt.data[key][0]=np.concatenate(v)
        self.action=infer(ref)
        delta=abs(self.default+self.scale*self.action-q)
        return self.names[delta.argmax()],float(delta.max())

if __name__=='__main__':
    ref=fixture['refs'][0].copy()
    ref[:]=np.tile(fixture['neutral'].ravel(),11)
    for _ in range(15): infer(ref)
    s=State()
    try:
        for _ in range(300):
            if s.latest is not None:break
            time.sleep(.01)
        start=time.monotonic()
        errors=[]
        for i in range(250):
            r=s.step(ref)
            if i==0:print('first',r)
            errors.append(r)
            time.sleep(max(0,start+.02*(i+1)-time.monotonic()))
        print('frames',len(errors),'elapsed',time.monotonic()-start,'peak',max(errors,key=lambda r:r[1]),'last',errors[-1])
    finally:
        s.close()
