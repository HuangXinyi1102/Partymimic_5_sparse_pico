"""First-step dynamics only. Captures do not contain a continuous motion."""
import check_handover as h
import numpy as np,torch
for file in sorted(h.Path('deploy/g1_sparse5/pico').glob('capture_1797658100636573315_*.npz')):
    a=np.load(file)
    h.saved=a
    h.p=a['proprio'][:93]
    ref=a['ref_kp'].reshape(11,6,7)
    neutral=np.load(file.parent/'ro_compare.npz')['ref_kp'].reshape(ref.shape)
    for label in ['recorded','height_only','neutral']:
        x=ref.copy()
        if label=='height_only':
            x[:,3,2]=x[:,0,2]+neutral[:,3,2]-neutral[:,0,2]
        if label=='neutral': x=neutral
        h.ref=torch.tensor(x.ravel())
        print(file.name,label)
        # End after first policy step; never extrapolate a single window.
        h.trial('partial',True,.5,policy_steps=1)
