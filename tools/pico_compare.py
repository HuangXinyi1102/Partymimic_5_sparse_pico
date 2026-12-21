"""Pure simulation: align four policies on the same G1 + pack and captured hand motion."""
from pathlib import Path
import numpy as np,torch,mujoco as mj
from scipy.spatial.transform import Rotation,Slerp
from play_live import LiveG1,deploy,DECIMATION
root=Path('logs/pico_compare')
torch.set_num_threads(1)
files=sorted((root/'raw').glob('capture_1797659203699462322_*.npz'),key=lambda f:int(f.stem.split('_')[-1]))
assert len(files)==80
snaps=[dict(np.load(f)) for f in files]
indices=np.arange(80)*25
grid=(indices[:,None]+np.arange(11)).ravel()
values=np.stack([a['ref_kp'] for a in snaps]).reshape(-1,6,7)
ticks=np.arange(grid[-1]+1)
ref=np.zeros((len(ticks),6,7))
for j in range(6):
    for c in range(3):ref[:,j,c]=np.interp(ticks,grid,values[:,j,c])
    ref[:,j,3:]=Slerp(grid,Rotation.from_quat(values[:,j][:,[4,5,6,3]]))(ticks).as_quat()[:,[3,0,1,2]]
ref[grid]=values
plant=deploy.get_robot('g1mj_backpack')
def run(name):
    s=LiveG1('logs/'+name+'/last.pt',None,sim_robot=plant)
    d,m=s.data,s.model
    p=snaps[0]['proprio'][:93]
    d.qpos[s.qpos]=s.default+p[:29]
    d.qpos[3:7]=snaps[0]['root_quat_hist'][:4]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qvel[s.qvel]=p[29:58];d.qvel[3:6]=p[58:61]
    mj.mj_forward(m,d)
    feet=[i for i in range(m.ngeom) if m.geom_bodyid[i] in s.links[-2:] and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
    d.qpos[2]-=min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
    mj.mj_forward(m,d)
    def point():return d.xpos[s.torso]+d.xmat[s.torso].reshape(3,3)[:,2]*.35
    prev=point();anchor=prev+[0,0,1]
    traj=[];rows=[]
    print(name,m.body_mass.sum(),s.policy.W,flush=True)
    for i in range(-150,1976):
        t=i/50
        at=point();line=anchor-at;length=np.linalg.norm(line);u=line/length
        load=np.clip(1.5-t,0,1)*max(0,.5*m.body_mass.sum()*9.81+3500*(length-1)-250*np.dot(u,(at-prev)*50))
        prev=at
        d.xfrc_applied[s.torso]=np.r_[load*u,np.cross(at-d.xipos[s.torso],load*u)]
        q=d.qpos[s.qpos].copy()
        if i<0:
            target=q+(s.default-q)*((i+151)/150)
            d.ctrl[:]=target[s.controls]
            mj.mj_step(m,d,nstep=DECIMATION);d.xfrc_applied.fill(0)
        else:
            r=ref[i:i+s.policy.W+1]
            s.step(0,torch.tensor(r.ravel(),dtype=torch.float32))
            target=s.default+s.scale*s.action
        mj.mj_forward(m,d)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
        def local(b):
            x,y=b[:,0],b[:,1]
            w,a,c,e=b[0,3:]
            yaw=np.arctan2(2*(w*e+a*c),1-2*(c*c+e*e))
            return Rotation.from_euler('z',-yaw).apply(b[1:,:3]-b[0,:3])
        err=np.linalg.norm(local(np.c_[d.xpos[s.links],d.xquat[s.links]])-local(ref[max(i,0)]),axis=1)*100
        rows.append([t,tilt,d.qpos[2],np.degrees(abs(target[25]-q[25])),np.degrees(d.qpos[s.qpos[25]]),abs(d.qvel[s.qvel]).max(),*err])
        traj.append(d.qpos.copy())
        if tilt>60 or d.qpos[2]<.45 or not np.isfinite(d.qpos).all():break
    np.savez(root/(name+'.npz'),traj=traj,metrics=rows,ref=ref,grid=grid)
    v=np.array(rows)[150:]
    if len(v):print('t/first elbow/peak elbow/tilt/max speed/mean right wrist cm',v[-1,0],v[0,3],v[:,3].max(),v[:,1].max(),v[:,5].max(),v[:,8].mean(),flush=True)
    else:print('failed during init',rows[-1])
if __name__=='__main__':
    for suffix in ('','_backpack_200ms','_backpack_20ms','_20ms'):run('g1_sparse5'+suffix)
