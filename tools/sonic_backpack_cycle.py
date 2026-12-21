"""Local-only SONIC initialization, PartyMimic feedback, supported return and damping."""
from pathlib import Path
import sys,csv
import numpy as np, torch, mujoco as mj
from scipy.spatial.transform import Rotation as R, Slerp
from pico_compare import LiveG1, DECIMATION, plant, snaps, ref, root
from sonic_init_sim import step
sys.path.insert(0,str(Path('deploy/g1_sparse5/pico').resolve()))
from buttons import Buttons

out=root/'sonic_backpack'
out.mkdir(exist_ok=True)
s=LiveG1('logs/g1_sparse5_backpack_200ms/last.pt',None,sim_robot=plant)
m,d=s.model,s.data
assert s.policy.W==10 and np.isclose(m.opt.timestep*DECIMATION,.02)
gains=m.actuator_gainprm[:,0].copy(),m.actuator_biasprm[:,2].copy()
neutral=np.c_[d.xpos[s.links],d.xquat[s.links]]
# Missing end of capture: synthesize a return to the calibrated stance.
tail=np.repeat(neutral[None],600,axis=0)
u=np.linspace(0,1,51)[1:];u=u*u*(3-2*u)
tail[:50,:,:3]=ref[-1,:,:3]+u[:,None,None]*(neutral[:,:3]-ref[-1,:,:3])
for j in range(6):
    rot=R.from_quat(np.stack((ref[-1,j],neutral[j]))[:,[4,5,6,3]])
    tail[:50,j,3:]=Slerp([0,1],rot)(u).as_quat()[:,[3,0,1,2]]
refs=np.concatenate([ref,tail])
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
            s.step(0,torch.tensor(refs[k:k+11].ravel(),dtype=torch.float32))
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
