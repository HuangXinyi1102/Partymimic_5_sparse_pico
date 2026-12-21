import numpy as np,onnxruntime as ort
from scipy.spatial.transform import Rotation as R
from pathlib import Path
s=ort.InferenceSession('../g1_sparse5.onnx',providers=['CPUExecutionProvider'])
base=np.load('ro_compare.npz')['ref_kp'].reshape(11,6,7)
for f in sorted(Path('.').glob('capture_1797658100636573315_*.npz')):
 a=np.load(f)
 r=a['ref_kp'].reshape(11,6,7)
 print(f, 'pos',np.round(r[0,:,:3]-base[0,:,:3],3),'rot',np.round((R.from_quat(r[0][:,[4,5,6,3]])*R.from_quat(base[0][:,[4,5,6,3]]).inv()).magnitude()*180/np.pi,2))
 def calc(ref,default=True):
    p=a['proprio'].copy().reshape(10,93)
    if default:p[:,:29]=0
    h=a['root_quat_hist'].copy().reshape(10,8);h[:,4:]=ref[0,0,3:]
    y=s.run(None,dict(proprio=p.ravel(),root_quat_hist=h.ravel(),ref_kp=ref.ravel()))[0]
    return round(float(np.rad2deg(.4385773*y[25]-p[-1,25])),2)
 print('actual,default,neutral',calc(r,False),calc(r),calc(base))
 for k in range(6):
    vals=[]
    for sl in (slice(3),slice(3,7),slice(None)):
        x=r.copy();x[:,k,sl]=base[:,k,sl];vals.append(calc(x))
    print(k,vals)
 for axis in range(3):
    x=r.copy();x[:,3,axis]=x[:,0,axis]+base[:,3,axis]-base[:,0,axis];print("relative axis",axis,calc(x))
 print('hold',calc(np.repeat(r[:1],11,0)))
