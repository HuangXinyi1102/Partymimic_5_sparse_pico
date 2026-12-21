import time,numpy as np
from shadow import trt as t,here
a=np.load(sorted(here.glob('capture_1797658100636573315_*.npz'))[0])
for k in ('proprio','ref_kp','root_quat_hist'):t.data[k][0]=a[k]
def sample():
    now=time.perf_counter
    start=now()
    for k,v in t.data.items():
        if k!='action':
            b=v[0]
            t.check(t.gpu.cudaMemcpyAsync(t.ptr[k],t.c.c_void_p(b.ctypes.data),b.nbytes,1,t.stream))
    upload=now()
    assert t.ctx.execute_async_v3(t.stream.value)
    queued=now()
    t.check(t.gpu.cudaMemcpyAsync(t.c.c_void_p(t.out.ctypes.data),t.ptr['action'],t.out.nbytes,2,t.stream))
    t.check(t.gpu.cudaStreamSynchronize(t.stream))
    end=now()
    np.testing.assert_allclose(t.out,a['action'],atol=1e-4,rtol=1e-4)
    return np.array([upload-start,queued-upload,end-queued,end-start])*1000
for delay in [0,.02,.1,.5,1,3,8,12,3,1,.5]:
    time.sleep(delay)
    print(delay,sample().round(2),sample().round(2),flush=True)
