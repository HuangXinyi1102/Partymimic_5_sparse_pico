"""No PICO or DDS. Replay poses through manual_ro with real TensorRT and a frozen robot."""
import time,sys,tempfile,types,pathlib,numpy as np
import manual_ro,shadow,read_only
a=np.load(sorted(shadow.here.glob('capture_1797658100636573315_*.npz'))[0])
class MockState(read_only.State):
    def __init__(self):
        from collections import deque
        self.history=deque(maxlen=10)
        self.names=list(range(29))
        import yaml
        cfg=yaml.safe_load((pathlib.Path('g1_sparse5.yaml')).read_text())
        self.names=cfg['joint_names_simulation']
        self.default=np.array([cfg['default_joint_pos'][k] for k in self.names])
        self.scale=np.array([cfg['action_scale'][k] for k in self.names])
        self.reset()
        self.times=[]
    def step(self,r):
        if not self.times and '--stall' in sys.argv:time.sleep(.12)
        p=a['proprio'][:93]
        self.latest=np.r_[time.monotonic_ns(),p[:29]+self.default,p[29:58],a['root_quat_hist'][:4],p[58:61]]
        t=time.perf_counter()
        result=super().step(r)
        self.times.append((time.perf_counter()-t)*1000)
        return result
    def close(self):
        print('frames,first,p95,max',len(self.times),self.times[0],np.percentile(self.times,95),max(self.times))
        assert len(self.times)>75
class Fake:
    def init(self): self.t=time.monotonic();self.poll=[]
    def age(self): return time.monotonic()-self.t
    def get_body_joints_pose(self):
        t=self.age()
        if t>6:raise KeyboardInterrupt()
        self.poll.append(t)
        b=a['cal' if t<.5 else 'pose'].copy()
        b[0,0]+=int(t*75)*1e-7
        return b
    def get_A_button(self):return .1<self.age()<.2
    def get_left_trigger(self):return float(3.5<self.age()<3.65 or 5.6<self.age()<5.8)
    get_right_trigger=get_left_trigger
    def close(self):
        print('poll max ms',1000*np.diff(self.poll).max())
        assert np.diff(self.poll).max()<.1
sys.modules['xrobotoolkit_sdk']=Fake()
read_only.State=MockState
with tempfile.TemporaryDirectory() as tmp:
    shadow.here=pathlib.Path(tmp)
    try:manual_ro.main()
    except KeyboardInterrupt:pass
