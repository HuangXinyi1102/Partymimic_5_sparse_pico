"""Generate deterministic, synthetic XR frames and desktop reference results."""
import time
import numpy as np
import onnxruntime as ort
from play_live import LiveG1, PicoWindow, CONTROL_DT
from pico_sparse5 import JOINTS, BASIS
from pathlib import Path
base = Path('deploy/g1_sparse5')
sim = LiveG1('logs/g1_sparse5/last.pt',None)
neutral = np.column_stack((sim.data.xpos[sim.links],sim.data.xquat[sim.links]))
window = PicoWindow(neutral,sim.policy.W,CONTROL_DT)
assert sim.policy.W == 10 and CONTROL_DT == .02
model = ort.InferenceSession(str(base/'g1_sparse5.onnx'),providers=['CPUExecutionProvider'])
state = np.load(base/'g1_sparse5.check.npz')
frames=[]; refs=[]; actions=[]; indices=[]
for i in range(151):
    b=np.zeros((24,7)); b[:,6]=1
    b[JOINTS,:3]=neutral[:,:3]@BASIS
    b[20,1]+=.35*np.sin(i*.04)
    b[21,2]+=.18*np.sin(i*.07)
    b[0,1]-=.12*(1-np.cos(i*.05))
    b[9,3:]=[0,np.sin(i*.003),0,np.cos(i*.003)]
    frames.append(b)
    s=dict(timestamp_ns=1000000000+i*20000000,timestamp_monotonic=time.monotonic(),body_poses_np=b)
    if not i: assert window.calibrate(s)
    r=window.update(s)
    if r is not None:
        indices.append(i); refs.append(r.numpy())
        actions.append(model.run(None,dict(proprio=state['proprio'],root_quat_hist=state['root_quat_hist'],ref_kp=r.numpy()))[0])
np.savez(base/'pico/fixture.npz',neutral=neutral,frames=frames,refs=refs,actions=actions,indices=indices)
print(len(refs),indices[0])
