"""Compile upstream InitControl against memory-only stubs. No DDS, no policy."""
from pathlib import Path
import subprocess,tempfile,ctypes as c,csv
import numpy as np
import mujoco as mj
from play_live import Scene,make_scene_cfg,make_sim,deploy

root=Path(__file__).resolve().parents[1]
src=root.parent/'GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref'
text=(src/'src/g1_deploy_onnx_ref.cpp').read_text()
def method(signature):
    start=text.index('    '+signature+' {')
    return text[start:text.index('\n    }',start)+6]
assert all(s in text for s in ['control_dt_(0.02)','duration_(3.0)','time_(0.0)'])
stub='''
#include <iostream>
#include <vector>
#include <memory>
#include <algorithm>
#include "policy_parameters.hpp"
constexpr int G1_NUM_MOTOR=29;
struct Motor {float pos;float q() const{return pos;}};
struct LowState_ {std::array<Motor,29> a;const auto& motor_state()const{return a;}};
struct MotorCommand {std::array<float,29> q_target,dq_target,kp,kd,tau_ff;};
struct {std::shared_ptr<LowState_> data;auto& GetDataWithTime(){return *this;}} low_state_buffer_;
struct {MotorCommand cmd;void SetData(MotorCommand m){cmd=m;}} motor_command_buffer_;
struct {void open(bool){} void close(bool){}} dex3_hands_;
enum class ProgramState{INIT,WAIT_FOR_CONTROL};
ProgramState program_state_=ProgramState::INIT;
double time_=0,control_dt_=.02,duration_=3;
''' + method('bool InitControl()')+method('void CreateDampingCommand()')+'''
extern "C" int step(int mode,double* q,double* out){
 if(mode==0){time_=0;program_state_=ProgramState::INIT;low_state_buffer_.data.reset();return InitControl()?1:0;}
 if(mode==2)CreateDampingCommand();
 else if(program_state_==ProgramState::INIT){
  auto s=std::make_shared<LowState_>();
  for(int i=0;i<29;i++)s->a[i].pos=q[i];
  low_state_buffer_.data=s; InitControl();
 }
 auto &m=motor_command_buffer_.cmd;
 for(int i=0;i<29;i++){out[i]=m.q_target[i];out[i+29]=m.kp[i];out[i+58]=m.kd[i];}
 return program_state_==ProgramState::INIT?1:2;
}
'''
with tempfile.TemporaryDirectory() as td:
    lib=Path(td)/'mock.so'
    subprocess.run(['g++','-std=c++17','-shared','-fPIC','-I'+str(src/'include'),'-x','c++','-','-o',str(lib)],input=stub,text=True,check=True)
    step=c.CDLL(str(lib)).step
    step.argtypes=[c.c_int,np.ctypeslib.ndpointer(np.float64),np.ctypeslib.ndpointer(np.float64)]
robot=deploy.get_robot('g1mj_backpack')
m=Scene(make_scene_cfg(robot,1),device='cpu').compile()
make_sim(robot).mujoco.apply(m)
ids=[m.joint('robot/'+k).id for k in robot.joint_names]
qa=m.jnt_qposadr[ids]; va=m.jnt_dofadr[ids]
order=[ids.index(j) for j in m.actuator_trnid[:,0]]
torso=m.body('robot/torso_link').id
feet=[i for i in range(m.ngeom) if 'ankle_roll' in m.body(m.geom_bodyid[i]).name and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
raw=np.load(root/'deploy/g1_sparse5/pico/ro_compare.npz')
p=raw['proprio'][:93];neutral=np.array(robot.default_joint_pos_list())
assert np.isclose(m.opt.timestep*4,.02)
def trial(kind):
    d=mj.MjData(m)
    d.qpos[qa]=neutral+p[:29];d.qvel[va]=p[29:58];d.qvel[3:6]=p[58:61]
    d.qpos[3:7]=raw['root_quat_hist'][:4];d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
    mj.mj_forward(m,d)
    d.qpos[2]+=(.06 if kind=='air' else 0)-min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
    mj.mj_forward(m,d)
    def point():return d.xpos[torso]+d.xmat[torso].reshape(3,3)[:,2]*.35
    prev=point();anchor=prev+[0,0,1]
    cmd=np.zeros((3,29))
    assert step(0,d.qpos[qa],cmd)==0
    rows=[]
    for i in range(400):
        state=step(2 if i>=350 else 1,d.qpos[qa],cmd)
        target,kp,kd=cmd[:,order]
        if i==149:
            assert state==2
            np.testing.assert_allclose(cmd[0],neutral,atol=1e-6)
            held=cmd.copy()
        if 150<=i<350:np.testing.assert_array_equal(cmd,held)
        if i>=350:assert np.all(kp==0) and np.all(kd==8)
        m.actuator_gainprm[:,0]=kp
        m.actuator_biasprm[:,1]=-kp
        m.actuator_biasprm[:,2]=-kd
        d.ctrl[:]=target
        pt=point();v=anchor-pt;length=np.linalg.norm(v);u=v/length
        preload=(1 if kind=='air' else .5)*m.body_mass.sum()*9.81
        load=max(0,preload+3500*(length-1)-250*np.dot(u,(pt-prev)*50)) if kind!='floor' else 0
        prev=pt
        d.xfrc_applied[torso]=np.r_[load*u,np.cross(pt-d.xipos[torso],load*u)]
        mj.mj_step(m,d,nstep=4);mj.mj_forward(m,d)
        tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1)))
        err=abs(np.degrees(d.qpos[qa]-neutral))
        rows.append([kind,(i+1)*.02,'INIT' if i<150 else 'WAIT' if i<350 else 'DAMP',load,d.qpos[2],tilt,err.max(),robot.joint_names[err.argmax()],np.degrees(d.qpos[qa[25]]),abs(d.qvel[va]).max()])
        if tilt>60 or d.qpos[2]<.45:break
    for j in sorted({149,349,len(rows)-1}):
        if j<len(rows): print(rows[j])
    return rows
if __name__=="__main__":
    out=root/'logs/pico_compare/sonic_init.csv'
    with out.open('w') as f:
        wr=csv.writer(f)
        wr.writerow('support,t,phase,load_N,z,tilt_deg,max_pose_error_deg,joint,right_elbow_deg,max_velocity'.split(','))
        for kind in ['partial','air','floor']:wr.writerows(trial(kind))
