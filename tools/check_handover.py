"""Local MuJoCo only. Compare the measured start with a three-second pose ramp."""
import csv
from pathlib import Path
import numpy as np
import mujoco as mj
import torch
from play_live import LiveG1, CONTROL_DT, DECIMATION, deploy

torch.set_num_threads(1)
sim=LiveG1('logs/g1_sparse5/last.pt',None)
m,d=sim.model,sim.data
saved=np.load('deploy/g1_sparse5/pico/ro_compare.npz')
p=saved['proprio'][-93:]
ref=torch.tensor(saved['ref_kp'])
feet=[i for i in range(m.ngeom) if m.geom_bodyid[i] in sim.links[-2:] and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
def clearance():
    return min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
def attach():
    return d.xpos[sim.torso]+d.xmat[sim.torso].reshape(3,3)[:,2]*.35
def trial(mode,ramp,hold,offset=0,policy_steps=300):
    sim.reset()
    d.qpos[sim.qpos]=sim.default+p[:29]
    d.qpos[3:7]=saved['root_quat_hist'][-8:-4]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    d.qvel[sim.qvel]=p[29:58]
    d.qvel[3:6]=p[58:61]
    mj.mj_forward(m,d)
    d.qpos[2]+=(.06 if mode=='air' else 0)-clearance()
    mj.mj_forward(m,d)
    anchor=attach()+[offset,0,1.]
    weight=m.body_mass.sum()*9.81
    preload={'floor':0,'partial':.5,'air':1}[mode]*weight
    previous=attach()
    n=150 if ramp else 0
    records=[]
    first=None
    for k in range(-n,policy_steps):
        t=k*CONTROL_DT
        point=attach()
        line=anchor-point
        length=np.linalg.norm(line)
        direction=line/length
        tension=max(0,preload+3500*(length-1)-250*np.dot(direction,(point-previous)/CONTROL_DT))
        previous=point
        force=direction*tension*np.clip(1-(t-hold)/1.,0,1) if mode!='floor' else np.zeros(3)
        d.xfrc_applied[sim.torso]=np.r_[force,np.cross(point-d.xipos[sim.torso],force)]
        q=d.qpos[sim.qpos].copy()
        gap=clearance()
        if k<0:
            # SONIC InitControl recomputes the blend from measured positions.
            target=q+(sim.default-q)*((k+n+1)/n)
            d.ctrl[:]=target[sim.controls]
            mj.mj_step(m,d,nstep=DECIMATION)
            d.xfrc_applied.fill(0)
        else:
            sim.step(0,ref)
            target=sim.default+sim.scale*sim.action
        delta=np.degrees(abs(target-q))
        if k==0:
            first=(np.degrees(q[25]),delta[25],delta.max(),deploy.SPEC.joint_names[delta.argmax()],gap)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
        records.append([mode,ramp,hold,offset,t,d.qpos[2],tilt,gap,np.linalg.norm(force),delta[25],delta.max(),np.degrees(d.qpos[sim.qpos[25]]),abs(d.qvel[sim.qvel]).max()])
        if d.qpos[2]<.45 or tilt>60 or not np.isfinite(d.qpos).all():break
    print(mode,ramp,hold,offset,'first',None if first is None else [round(float(v),3) if not isinstance(v,str) else v for v in first],
          'end,z,tilt',np.round(records[-1][4:7],3),'peak tilt,max joint speed(rad/s)',round(max(r[6] for r in records),2),round(max(r[-1] for r in records),2),flush=True)
    return records
if __name__ == "__main__":
    out=Path('logs/g1_sparse5/handover.csv')
    with out.open('w') as f:
        wr=csv.writer(f)
        wr.writerow('support,ramp,hold_s,anchor_offset_m,t_s,z_m,tilt_deg,foot_gap_before_m,support_N,elbow_error_deg,max_error_deg,elbow_after_deg,max_joint_speed_rad_s'.split(','))
        for mode in ('floor','partial','air'):
            for ramp in (False,True):
                wr.writerows(trial(mode,ramp,.5))
        for offset in (-.05,.05):
            for mode in ('partial','air'):
                wr.writerows(trial(mode,True,.5,offset))
