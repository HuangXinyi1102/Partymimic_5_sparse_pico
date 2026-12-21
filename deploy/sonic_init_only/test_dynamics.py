"""Local-only test, no robot, using the same C++ targets as the on-site executable."""
import ctypes as c
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import mujoco as mj

here = Path(__file__).resolve().parent
base = here.parent / "sonic_cycle"
z = dict(np.load(base/"inputs.npz"))
m = mj.MjModel.from_binary_path(str(base/"backpack.mjb"))
qa, va, order, torso = z["qpos"], z["qvel"], z["controls"], int(z["torso"])
assert int(z["decimation"]) == 4 and np.isclose(m.opt.timestep, .005)
# Last observed fully stationary G1, used here as a simulation starting pose only.
start = np.array([-.0985924,.0369945,.0430549,.323653,-.133868,-.0601054,
                  -.135416,-.0121525,-.044287,.54233,-.333276,-.0887819,
                  .09681,-.0459378,-.00414196,.146843,.110435,-.216112,
                  1.44931,-.197416,-.095718,.105557,.142852,-.0521314,.105773,
                  1.43716,.11361,-.213008,-.140902])
stub = r"""
#include "init_only.hpp"
#include <algorithm>
using namespace init_only;
extern "C" int target(int i, double* q, double* dq, double* out) {
    Joints a, b;
    std::copy_n(q, joints, a.begin()); std::copy_n(dq, joints, b.begin());
    auto cmd=ramp(a,i);
    std::copy_n(cmd.q.begin(),joints,out);
    std::copy_n(cmd.kp.begin(),joints,out+joints);
    std::copy_n(cmd.kd.begin(),joints,out+2*joints);
    if (check_joints(a,b,i==0)) return 1;
    return i>=ticks || tracking(a,cmd) ? 0 : 2;
}
extern "C" void bounds(double* out) {
    std::copy_n(lo.begin(),joints,out); std::copy_n(hi.begin(),joints,out+joints);
}
"""
with tempfile.TemporaryDirectory() as td:
    lib=Path(td)/"ramp.so"
    subprocess.run(["g++","-std=c++17","-O2","-fPIC","-shared","-I",str(here),"-x","c++","-","-o",str(lib)],input=stub,text=True,check=True)
    target=c.CDLL(str(lib)).target
    arr=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    target.argtypes=[c.c_int,arr,arr,arr]
    bounds=c.CDLL(str(lib)).bounds
    bounds.argtypes=[arr]
    limits=np.empty((2,29));bounds(limits)
    np.testing.assert_allclose(limits,m.jnt_range[[int(np.where(m.jnt_qposadr==v)[0][0]) for v in qa]].T,atol=2e-6)
    src=here.parents[2]/"GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref"
    original=(src/"src/g1_deploy_onnx_ref.cpp").read_text()
    for name in ("bool InitControl()", "void CreateDampingCommand()"):
        i=original.index("    "+name+" {")
        assert original[i:original.index("\n    }",i)+6] in (base/"mock.cpp").read_text()
    assert (src/"include/policy_parameters.hpp").read_bytes() == (base/"policy_parameters.hpp").read_bytes() == (here/"policy_parameters.hpp").read_bytes()
    assert all(x in original for x in ("control_dt_(0.02)", "duration_(3.0)", "time_(0.0)"))
    assert np.array_equal(m.jnt_qposadr[m.actuator_trnid[:,0]],qa[order])
    subprocess.run(["g++","-std=c++17","-O2","-fPIC","-shared",str(base/"mock.cpp"),"-o",str(Path(td)/"sonic.so")],check=True)
    oracle=c.CDLL(str(Path(td)/"sonic.so")).step
    oracle.argtypes=[c.c_int,arr,arr]
    cmd=np.zeros((3,29))
    expected=np.empty_like(cmd)
    for fi in (0, 1, 2):
        q=start.copy(); dq=np.zeros(29)
        if fi==0: q[25]=np.nan
        if fi==1: dq[1]=2
        if fi==2: q[3]=2.8
        assert target(0,q,dq,cmd)!=0
    assert target(149,start,np.zeros(29),cmd)==2
    hold_end=150+30*50
    for lift in (.08, .15):
        d=mj.MjData(m)
        d.qpos[qa]=start
        d.qpos[3:7]=[.998139,.0230546,-.024803,-.0507114]
        d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
        d.qpos[2]=.78
        mj.mj_forward(m,d)
        feet=[i for i in range(m.ngeom) if m.geom_bodyid[i] in z["links"][-2:] and m.geom_type[i]==mj.mjtGeom.mjGEOM_CAPSULE]
        def clearance():
            return min(d.geom_xpos[i,2]-m.geom_size[i,0]-abs(d.geom_xmat[i,8])*m.geom_size[i,1] for i in feet)
        d.qpos[2]+=lift-clearance()
        mj.mj_forward(m,d)
        def point():
            return d.xpos[torso]+d.xmat[torso].reshape(3,3)[:,2]*.35
        prev=point();anchor=prev+[0.,0.,1.]
        assert oracle(0,start,cmd)==0
        speed=gap=tilt=ang_vel=0.
        lowest=lift
        for i in range(hold_end+50):
            q=d.qpos[qa].copy()
            status=target(min(i,149) if i<hold_end else 150,q,d.qvel[va].copy(),cmd)
            if i<hold_end:
                assert not status, (lift,i,status)
                assert oracle(1,q,expected)==(1 if i<149 else 2)
                if i==149: frozen=cmd.copy()
                if i>=150: np.testing.assert_array_equal(cmd,frozen)
                gap=max(gap,np.max(abs(cmd[0]-q)))
                speed=max(speed,np.max(abs(d.qvel[va])))
                tilt=max(tilt,np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1))))
            else:
                oracle(2,q,expected)
            np.testing.assert_allclose(cmd,expected,atol=2e-7,rtol=0)
            target_q,kp,kd=cmd[:,order]
            d.ctrl[:]=target_q
            m.actuator_gainprm[:,0]=kp
            m.actuator_biasprm[:,1]=-kp
            m.actuator_biasprm[:,2]=-kd
            for _ in range(4):
                pt=point();v=anchor-pt;length=np.linalg.norm(v);u=v/length
                tension=max(0,m.body_mass.sum()*9.81+3500*(length-1)-250*np.dot(u,(pt-prev)/.005))
                prev=pt
                force=tension*u
                d.xfrc_applied[torso]=np.r_[force,np.cross(pt-d.xipos[torso],force)]
                mj.mj_step(m,d)
                mj.mj_forward(m,d)
                lowest=min(lowest,clearance())
                assert np.isfinite(d.qpos).all() and lowest>0
                q=d.qpos[qa].copy()
                assert np.all((q>limits[0]+.01)&(q<limits[1]-.01)), (i,q)
                speed=max(speed,np.max(abs(d.qvel[va])))
                tilt=max(tilt,np.degrees(np.arccos(np.clip(1-2*np.sum(d.qpos[4:6]**2),-1,1))))
                ang_vel=max(ang_vel,np.max(abs(d.qvel[3:6])))
                if i<hold_end:
                    gap=max(gap,np.max(abs(cmd[0]-q)))
                assert speed<=4. and np.radians(tilt)<=.26 and ang_vel<=2. and gap<=.25, (i,speed,tilt,ang_vel,gap)
            if i==149: end_err=np.degrees(abs(d.qpos[qa]-z["default"])).max()
            if i==hold_end-1: hold_err=np.degrees(abs(d.qpos[qa]-z["default"])).max()
        assert end_err<np.degrees(.25)
        print("PASS init 150 + hold 1500 + damping 50 | lift, min clearance m, peak speed rad/s, max target error deg, tilt deg, init/hold error deg",
              np.round([lift,lowest,speed,np.degrees(gap),tilt,end_err,hold_err],4))
