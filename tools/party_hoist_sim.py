"""Offline G1 backpack: free floating base, tensile cable, terrain contact, ONNX feedback."""
from pathlib import Path
import csv
from collections import deque
import numpy as np
import mujoco as mj
import onnxruntime as ort
import yaml

ROOT=Path(__file__).resolve().parents[1]
base=ROOT/'deploy/sonic_cycle'
policy=ROOT/'deploy/g1_sparse5_backpack_200ms'
out=ROOT/'logs/pico_compare/party_hoist'
out.mkdir(parents=True,exist_ok=True)
m=mj.MjModel.from_binary_path(str(base/'backpack.mjb'))
z=dict(np.load(base/'inputs.npz'))
qa,va,order,torso=z['qpos'],z['qvel'],z['controls'],int(z['torso'])
default,scale=z['default'],z['scale']
dt=m.opt.timestep
W=m.body_mass.sum()*9.81
assert np.isclose(dt,.005) and np.isclose(W,34.731142*9.81)
cfg=yaml.safe_load((policy/'g1_sparse5.yaml').read_text())
names=cfg['joint_names_simulation']
for key,a in [('default_joint_pos',default),('action_scale',scale),('joint_kp',m.actuator_gainprm[np.argsort(order),0]),('joint_kd',-m.actuator_biasprm[np.argsort(order),2])]:
    np.testing.assert_allclose([cfg[key][n] for n in names],a,rtol=1e-5)
assert np.array_equal(m.jnt_qposadr[m.actuator_trnid[:,0]],qa[order])
assert [m.joint(m.actuator_trnid[i,0]).name.split('/')[-1] for i in np.argsort(order)]==names
with (out.parent/'joints_1797670735779825173.csv').open() as f:
    reader=csv.DictReader(f)
    first=[next(reader) for _ in range(29)]
assert [x['joint'] for x in first]==names
q0=np.radians([float(x['start_deg']) for x in first])
neutral=np.load(policy/'pico/fixture.npz')['neutral'].reshape(6,7)
ref=np.tile(neutral.ravel(),11).astype(np.float32)
opts=ort.SessionOptions()
opts.intra_op_num_threads=1
opts.inter_op_num_threads=1
net=ort.InferenceSession(str(policy/'g1_sparse5.onnx'),opts,providers=['CPUExecutionProvider'])
cases=dict(np.load(policy/'cases.npz'))
errors=[np.max(np.abs(net.run(None,{k:v[i] for k,v in cases.items() if k!='action'})[0]-a)) for i,a in enumerate(cases['action'])]
assert max(errors)<1e-4,max(errors)
print('ONNX cases',len(errors),'peak error',max(errors),'weight',W,flush=True)
feet=z['links'][-2:]
footgeom=[i for i in range(m.ngeom) if m.geom_bodyid[i] in feet and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
def clearance(d):
    return min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in footgeom)
def hook(d):
    return d.xpos[torso]+d.xmat[torso].reshape(3,3)[:,2]*.35
def forces(d):
    f=np.zeros(3)
    for j,c in enumerate(d.contact):
        if 0 not in c.geom or c.efc_address<0:continue
        b=m.geom_bodyid[c.geom[1] if c.geom[0]==0 else c.geom[0]]
        a=np.empty(6)
        mj.mj_contactForce(m,d,j,a)
        f[0 if b==feet[0] else 1 if b==feet[1] else 2]+=(a[:3]@c.frame.reshape(3,3))[2]*(1 if c.geom[0]==0 else -1)
    return f
def trial(label,init=0,air=2.,lower=6.,lift=.12,stand=10.,fixed=False,blend=0.,gate=None,extra=.23):
    d=mj.MjData(m)
    d.qpos[qa]=q0
    d.qpos[3:7]=[.99973,.0058,.023,0]
    d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    mj.mj_forward(m,d)
    d.qpos[2]+=lift-clearance(d)
    mj.mj_forward(m,d)
    anchor=hook(d)+[0,0,1.]
    history=deque(maxlen=10)
    action=np.zeros(29)
    start_lower=init+air
    end=start_lower+lower
    duration=end+stand
    rows=[]; traj=[]
    switched=False
    ready=0
    if gate is not None:
        assert gate in ('standing','touch','half','loaded') and not fixed and not blend
    for i in range(round(duration*50)):
        t=i*.02
        stage='INIT' if t<init else 'AIR' if t<start_lower else 'LOWER' if t<end else 'GROUND'
        q=d.qpos[qa].copy()
        if gate is not None and not switched and rows and t>=start_lower:
            prev=rows[-1]
            both=min(prev[3:5])>5 and prev[5]<1
            if gate=='standing':
                ok=both and prev[13]<1. and abs(sum(prev[3:5])-W)<.05*W and prev[7]<10 and prev[12]<.5
            else:
                ok=both and sum(prev[3:5])>=W*dict(touch=0.,half=.5,loaded=.8)[gate]
            ready=ready+1 if ok else 0
            if ready>=(50 if gate=='standing' else 5):
                switched=True
                print('switch',label,t,'rope,feet,tilt',np.round([prev[2],sum(prev[3:5]),prev[7]],2),flush=True)
        if gate is not None and t>=init: stage='PARTY' if switched else 'POSITION'
        if stage=='INIT' or fixed or (gate is not None and not switched):
            target=q+(default-q)*min(1,(i+1)/150)
        else:
            mat=np.empty(9);mj.mju_quat2Mat(mat,d.qpos[3:7])
            history.append((np.r_[q-default,d.qvel[va],d.qvel[3:6],-mat[6:],action],np.r_[d.qpos[3:7],ref[3:7]]))
            while len(history)<10: history.append(history[0])
            a,b=zip(*history)
            action=net.run(None,dict(proprio=np.concatenate(a).astype('f'),root_quat_hist=np.concatenate(b).astype('f'),ref_kp=ref))[0]
            target=default+scale*action
            if blend:
                u=np.clip((t-init+.02)/blend,0,1)
                target=default+u*u*(3-2*u)*(target-default)
        assert np.isfinite(target).all()
        if (gate is None and i==round(50*init)) or (gate and switched and rows[-1][1]!="PARTY"):
            j=np.argmax(abs(target-q))
            print(label,"handoff",names[j],np.round(np.degrees([q[j],target[j],abs(target[j]-q[j])]),2),flush=True)
        d.ctrl[:]=target[order]
        samples=[]; peak_speed=np.zeros(29)
        for sub in range(4):
            u=np.clip((t+dt*sub-start_lower)/lower,0,1)
            payout=(lift+extra)*u*u*(3-2*u)
            rate=(lift+extra)*6*u*(1-u)/lower
            pt=hook(d); line=anchor-pt; length=np.linalg.norm(line); axis=line/length
            v=np.empty(6); mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,torso,v,0)
            vel=v[3:]+np.cross(v[:3],pt-d.xipos[torso])
            ext=length-(1-W/3500+payout)
            tension=max(0,3500*ext-250*(axis@vel+rate)) if ext>0 else 0
            force=tension*axis
            d.xfrc_applied[torso]=np.r_[force,np.cross(pt-d.xipos[torso],force)]
            mj.mj_step(m,d)
            peak_speed=np.maximum(peak_speed,abs(d.qvel[va]))
            samples.append([tension,*forces(d)])
            mj.mj_forward(m,d)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
        assert np.isfinite(d.qpos).all() and abs(d.time-(t+.02))<1e-5
        rows.append([t+.02,stage,*np.mean(samples,0),d.qpos[2],tilt,*d.qpos[:2],clearance(d),np.max(np.abs(target-q)),peak_speed.max(),np.max(np.array(samples)[:,0]),payout,names[peak_speed.argmax()],names[np.argmax(abs(target-q))]])
        traj.append(d.qpos.copy())
        if tilt>60 or d.qpos[2]<.45:break
    with (out/(label+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow('time,stage,rope_N,left_N,right_N,other_N,height,tilt,x,y,clearance,target_gap_rad,speed,peak_rope_N,payout,fastest,largest_gap'.split(','));w.writerows(rows)
    np.savez(out/(label+'.npz'),traj=traj,anchor=anchor)
    a=np.array([r[:1]+r[2:-2] for r in rows])
    ground=a[a[:,0]>end+1e-5]
    contact=a[a[:,2]+a[:,3]>5]
    print(label,'last/contact',round(a[-1,0],2),contact[0,0] if len(contact) else None,'peak tilt/gap/speed',np.round(a[:,[6,10,11]].max(0),3),'end z/tilt/xy',np.round(a[-1,5:9],3),flush=True)
    if len(ground):
        print('  final phase: peak load, avg L/R/other, min z, peak tilt, max XY displacement',np.round([max(ground[:,12]),*ground[:,2:5].mean(0),min(ground[:,5]),max(ground[:,6]),np.linalg.norm(ground[:,7:9]-ground[0,7:9],axis=1).max()],4),flush=True)
if __name__=='__main__':
    trial('direct')
    trial('init',3)
    trial('fixed',3,fixed=True)
    trial('blend',3,blend=1.)
    trial('lower_slow',3,lower=10.,lift=.15)
    trial('lower_short',3,lower=4.,lift=.08)
