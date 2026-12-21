"""SIMULATION ONLY. All state and actuation are local MuJoCo arrays."""
from pathlib import Path
from collections import deque
import ctypes as c,csv,time
import numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as R
from buttons import Buttons
import trt_local as trt
out=Path('results')
out.mkdir(exist_ok=True)
step=c.CDLL('./mock.so').step
step.argtypes=[c.c_int,np.ctypeslib.ndpointer(np.float64),np.ctypeslib.ndpointer(np.float64)]
z=dict(np.load('inputs.npz'))
refs=z['ref'];snaps=[z];DECIMATION=int(z['decimation'])
m=mj.MjModel.from_binary_path('backpack.mjb')
d=mj.MjData(m)
gains=m.actuator_gainprm[:,0].copy(),m.actuator_biasprm[:,2].copy()
print('SIMULATION ONLY | SONIC + TensorRT | MuJoCo',mj.__version__,'mass',m.body_mass.sum())
assert abs(m.body_mass.sum()-34.731142)<.001
expected=trt.data['action']
actual=np.stack([trt.run(i).copy() for i in range(len(expected))])
np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)
print('80 samples max error',abs(actual-expected).max())
class Sim:
    def __init__(self):
        for k in ('qpos','qvel','default','scale','controls','links'):setattr(self,k,z[k])
        self.torso=int(z['torso'])
        self.history=deque(maxlen=10)
        self.elapsed=[]
    def reset(self):
        mj.mj_resetData(m,d)
        self.history.clear()
        self.action=np.zeros(29)
    def step(self,push,r):
        start=time.perf_counter()
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,d.qpos[3:7])
        obs=np.concatenate((d.qpos[self.qpos]-self.default,d.qvel[self.qvel],d.qvel[3:6],-rot[6:],self.action))
        self.history.append((obs,np.r_[d.qpos[3:7],r[3:7]]))
        while len(self.history)<10:self.history.append(self.history[0])
        for key,seq in zip(('proprio','root_quat_hist'),zip(*self.history)):
            trt.data[key][0]=np.concatenate(seq)
        trt.data['ref_kp'][0]=r
        self.action=trt.run(0).copy()
        assert np.isfinite(self.action).all()
        d.ctrl[:]=(self.default+self.scale*self.action)[self.controls]
        mj.mj_step(m,d,nstep=DECIMATION)
        d.xfrc_applied.fill(0)
        self.elapsed.append(1000*(time.perf_counter()-start))
s=Sim()
def smooth(u):
    u=np.clip(u,0,1)
    return u*u*(3-2*u)
def run():
    s.reset()
    row=snaps[0];p=row['proprio'][:93]
    d.qpos[s.qpos]=s.default+p[:29];d.qvel[s.qvel]=p[29:58];d.qvel[3:6]=p[58:61]
    d.qpos[3:7]=row['root_quat_hist'][:4];d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    mj.mj_forward(m,d)
    feet=[i for i in range(m.ngeom) if m.geom_bodyid[i] in s.links[-2:] and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
    d.qpos[2]-=min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
    mj.mj_forward(m,d)
    def attach():return d.xpos[s.torso]+d.xmat[s.torso].reshape(3,3)[:,2]*.35
    prev=attach();anchor=prev+[0,0,1]
    weight=m.body_mass.sum()*9.81
    cmd=np.zeros((3,29));assert step(0,d.qpos[s.qpos],cmd)==0
    b=Buttons();stable=0;stage='INIT';traj=[];rows=[];events=[];exit_at=None
    for i in range(2550):
        t=i/50;pt=attach();v=anchor-pt;length=np.linalg.norm(v);direction=v/length
        share=1-smooth((t-4.5)/1.)+smooth((t-45)/1.2)
        load=share*max(0,.5*weight+3500*(length-1)-250*np.dot(direction,(pt-prev)*50))
        prev=pt;force=load*direction
        d.xfrc_applied[s.torso]=np.r_[force,np.cross(pt-d.xipos[s.torso],force)]
        q=d.qpos[s.qpos].copy()
        stable=stable+1 if load>.25*weight and abs(d.qpos[2]-.76)<.08 and max(abs(d.qvel[s.qvel]))<1 else 0
        if i<150:
            init=step(1,q,cmd)
            if i==149:
                assert init==2
                np.testing.assert_allclose(cmd[0],s.default,atol=1e-6)
                hold=cmd.copy()
        if i==150:stage='WAIT'
        left=any(start<=i<start+15 for start in (198,2348))
        right=any(start<=i<start+15 for start in (200,2350))
        old=b.active
        active=b.update(t,float(left),float(right),stage in ('WAIT','TRACK'))
        if old!=active:
            if active:
                assert stage=='WAIT'
                stage='TRACK'
                m.actuator_gainprm[:,0]=gains[0]
                m.actuator_biasprm[:,1]=-gains[0]
                m.actuator_biasprm[:,2]=gains[1]
            elif stable>=10:
                stage='RETURN';exit_at=i;last=d.ctrl.copy()
            else:
                b.active=True
                print('Exit rejected',t,load,stable)
            events.append((stage,t,round(load,2),stable))
        if exit_at is not None and i>=exit_at+50:stage='HOLD'
        if i==2500 and stage=='HOLD':
            step(2,q,cmd);stage='DAMP'
        if i>2500 and exit_at is not None:stage='DAMP'
        k=max(0,i-200)
        if stage=='TRACK':
            s.step(0,refs[k:k+11].astype(np.float32).ravel())
            target=s.default+s.scale*s.action
        else:
            if stage in ('WAIT','RETURN','HOLD'):cmd[:]=hold
            target,kp,kd=cmd[:,s.controls]
            m.actuator_gainprm[:,0]=kp;m.actuator_biasprm[:,1]=-kp;m.actuator_biasprm[:,2]=-kd
            if stage=='RETURN':target=last+(target-last)*smooth((i-exit_at+1)/50)
            d.ctrl[:]=target
            target=target[np.argsort(s.controls)]
            mj.mj_step(m,d,nstep=DECIMATION);d.xfrc_applied.fill(0)
        mj.mj_forward(m,d)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
        def local(body):
            yaw=R.from_quat(body[0,[4,5,6,3]]).as_euler('ZYX')[0]
            return R.from_euler('z',-yaw).apply(body[1:,:3]-body[0,:3])
        error=np.linalg.norm(local(np.c_[d.xpos[s.links],d.xquat[s.links]])-local(refs[k]),axis=1)*100
        rows.append([t,stage,int(left),int(right),load,d.qpos[2],tilt,np.degrees(d.qpos[s.qpos[25]]),
                     abs(np.degrees(target[25]-q[25])) if stage!='DAMP' else np.nan,
                     max(abs(d.qvel[s.qvel])),error[2],error.mean(),stable])
        traj.append(d.qpos.copy())
        if tilt>60 or d.qpos[2]<.45 or not np.isfinite(d.qpos).all():break
    with (out/'cycle.csv').open('w') as f:
        w=csv.writer(f);w.writerow('t,phase,L,R,load_N,z,tilt,elbow,elbow_gap,peak_speed,wrist_cm,mean5_cm,stable_steps'.split(','));w.writerows(rows)
    np.savez(out/'cycle.npz',traj=traj,refs=refs,anchor=anchor)
    print(events)
    for i in (149,199,200,2250,2350,2399,2499,2549):
        if i<len(rows):print(str(rows[i][1]),np.round([rows[i][0],*rows[i][4:]],3))
    assert len(rows)==2550 and stage=='DAMP' and [x[0] for x in events]==['TRACK','RETURN']
if __name__=='__main__':run()
print('policy + physics ms median p95 max', np.percentile(s.elapsed,[50,95,100]))
