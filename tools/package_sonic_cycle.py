"""Package simulation-only inputs and upstream in-memory C++ harness for ARM."""
from pathlib import Path
import shutil, numpy as np
import sonic_backpack_cycle as cycle
import sonic_init_sim as init
base=Path('deploy/sonic_cycle')
base.mkdir(exist_ok=True)
s=cycle.s
cycle.mj.mj_saveModel(s.model,str(base/'backpack.mjb'))
np.savez(base/'inputs.npz',ref=cycle.refs,proprio=cycle.snaps[0]['proprio'],root_quat_hist=cycle.snaps[0]['root_quat_hist'],default=s.default,scale=s.scale,links=s.links,controls=s.controls,qpos=s.qpos,qvel=s.qvel,torso=s.torso,decimation=cycle.DECIMATION)
(base/'mock.cpp').write_text(init.stub)
shutil.copy(init.src/'include/policy_parameters.hpp',base)
buttons=Path('deploy/g1_sparse5/pico/buttons.py').read_text()
(base/'buttons.py').write_text('import math\n'+buttons[buttons.index('class Buttons'):buttons.index('def test')])
original=Path('tools/sonic_backpack_cycle.py').read_text()
loop=original[original.index('def smooth'):].replace('torch.tensor(refs[k:k+11].ravel(),dtype=torch.float32)','refs[k:k+11].astype(np.float32).ravel()')
(base/'cycle.py').write_text((base/'runtime.py.in').read_text()+loop)
