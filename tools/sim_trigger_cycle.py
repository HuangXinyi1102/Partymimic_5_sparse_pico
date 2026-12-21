"""Simulation only. No robot interfaces. Run from repository root."""
import sys,os,csv
from pathlib import Path
os.environ.setdefault('MUJOCO_GL','egl')
import numpy as np, torch, mujoco as mj
from scipy.spatial.transform import Rotation
from play_live import LiveG1, DECIMATION
sys.path.insert(0,str(Path('deploy/g1_sparse5/pico').resolve()))
from buttons import Buttons
out=Path('logs/g1_sparse5')
torch.set_num_threads(1)
s=LiveG1(str(out/'last.pt'),None)
m,d=s.model,s.data
saved=np.load('deploy/g1_sparse5/pico/ro_compare.npz')
p=saved['proprio'][:93]
clip=np.load('data/motions/g1_mix/squat_001__A360.npz')
pos=clip['body_pos_w'][:,0].astype(float)
rot=Rotation.from_quat(clip['body_quat_w'][:,0][:,[1,2,3,0]])
yaw=Rotation.from_euler('z',-rot[0].as_euler('ZYX')[0])
pos=yaw.apply(pos-pos[0])+[0,0,.78]
rot=(yaw*rot).as_quat()[:,[3,0,1,2]]
joints=clip['joint_pos']
def smooth(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
# Enter motion over 1s, play first two squats, return to rest.
def reference(i):
    k=np.clip(i-350,0,249)
    w=smooth((i-300)/50)*smooth((650-i)/50)
    d.qpos[:3]=(1-w)*np.array([0,0,.78])+w*pos[k]
    quat=rot[k]*np.sign(rot[k,0])
    d.qpos[3:7]=w*quat+(1-w)*np.array([1,0,0,0])
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qpos[s.qpos]=s.default+w*(joints[k]-s.default)
    mj.mj_forward(m,d)
    return np.c_[d.xpos[s.links],d.xquat[s.links]],d.qpos.copy()
refs,ghost=map(np.stack,zip(*(reference(i) for i in range(910))))
s.reset()
d.qpos[s.qpos]=s.default+p[:29]
d.qpos[3:7]=saved['root_quat_hist'][:4]
d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
d.qvel[s.qvel]=p[29:58];d.qvel[3:6]=p[58:61]
mj.mj_forward(m,d)
feet=[i for i in range(m.ngeom) if m.geom_bodyid[i] in s.links[-2:] and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
d.qpos[2]-=min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
mj.mj_forward(m,d)
def attach():
    return d.xpos[s.torso]+d.xmat[s.torso].reshape(3,3)[:,2]*.35
prev=attach();anchor=prev+[0,0,1]
weight=m.body_mass.sum()*9.81
btn=Buttons();rows=[];traj=[];state='INIT';exit_at=None;stable=0
early='--early-exit' in sys.argv
presses=(200,550,770) if early else (200,770)
for i in range(900):
    t=i/50
    point=attach();line=anchor-point;length=np.linalg.norm(line);direction=line/length
    share=1-smooth((i-225)/50)+smooth((i-680)/60)
    load=share*max(0,.5*weight+3500*(length-1)-250*np.dot(direction,(point-prev)*50)
    )
    prev=point
    force=load*direction
    d.xfrc_applied[s.torso]=np.r_[force,np.cross(point-d.xipos[s.torso],force)]
    left=any(k<=i<k+20 for k in presses)
    right=any(k+2<=i<k+20 for k in presses)
    stable=stable+1 if load>.25*weight and abs(d.qpos[2]-.76)<.08 and np.max(abs(d.qvel[s.qvel]))<1 else 0
    if i==150:state='READY'
    old=btn.active
    active=btn.update(t,float(left),float(right),i>=150)
    if old!=active:
        print('toggle',t,load,stable,d.qpos[:3])
        if active:state='POLICY'
        elif stable>=10:
            state='RETURN';exit_at=i;last=d.ctrl.copy()
        else:
            btn.active=True
            print('exit rejected')
    if state=='POLICY':
        r=torch.tensor(refs[i:i+11].reshape(-1),dtype=torch.float32)
        s.step(0,r)
    else:
        target=s.default[s.controls]
        if state=='INIT':
            q=d.qpos[s.qpos][s.controls]
            target=q+(target-q)*((i+1)/150)
        if state=='RETURN':
            target=last+(target-last)*smooth((i-exit_at+1)/50)
            if i-exit_at>=49:state='HOLD'
        d.ctrl[:]=target
        mj.mj_step(m,d,nstep=DECIMATION)
        d.xfrc_applied.fill(0)
    mj.mj_forward(m,d)
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
    err=np.linalg.norm((d.xpos[s.links]-d.xpos[s.links[0]])-(refs[i,:,0:3]-refs[i,0,:3]),axis=1)[1:].mean()
    rows.append([t,state,int(left),int(right),load,d.qpos[2],refs[i,0,2],tilt,err,abs(d.qvel[s.qvel]).max()])
    traj.append(d.qpos.copy())
    if i%50==0:print(i,state,np.round(rows[-1][4:],3))
    if tilt>60 or d.qpos[2]<.22:break
with open(out/('cycle_early.csv' if early else 'cycle.csv'),'w') as f:
    w=csv.writer(f);w.writerow('time,state,L,R,load_N,z,ref_z,tilt_deg,relative_error_m,speed'.split(','));w.writerows(rows)
np.savez(out/('cycle_early.npz' if early else 'cycle.npz'),traj=traj,ghost=ghost[:len(rows)],anchor=anchor)
print('end',len(rows),state,stable)
