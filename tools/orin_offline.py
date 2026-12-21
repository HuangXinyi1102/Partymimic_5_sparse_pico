import ctypes as c, time, numpy as np, tensorrt as trt
gpu=c.CDLL('libcudart.so.12')
def check(rc):
    if rc: raise RuntimeError(rc)
log=trt.Logger(trt.Logger.WARNING)
rt=trt.Runtime(log)
engine=rt.deserialize_cuda_engine(open('sparse5.engine','rb').read())
ctx=engine.create_execution_context()
data=dict(np.load('cases.npz'))
stream=c.c_void_p()
check(gpu.cudaStreamCreate(c.byref(stream)))
ptr={}
out=np.empty(29,np.float32)
for k,v in data.items():
    p=c.c_void_p()
    check(gpu.cudaMalloc(c.byref(p),v[0].nbytes))
    ptr[k]=p
    assert ctx.set_tensor_address(k,p.value)
def run(i):
    for k,v in data.items():
        if k!='action':
            a=v[i]
            check(gpu.cudaMemcpyAsync(ptr[k],c.c_void_p(a.ctypes.data),a.nbytes,1,stream))
    assert ctx.execute_async_v3(stream.value)
    check(gpu.cudaMemcpyAsync(c.c_void_p(out.ctypes.data),ptr['action'],out.nbytes,2,stream))
    check(gpu.cudaStreamSynchronize(stream))
    return out

# SSH stdio only. No robot SDK, DDS or actuator connections.
import sys
for _ in range(20):
    run(0)
sys.stdout.buffer.write(b'READY')
sys.stdout.buffer.flush()
while True:
    packet = sys.stdin.buffer.read(1472 * 4)
    if not packet:
        break
    obs = np.frombuffer(packet, dtype='<f4')
    if obs.size != 1472 or not np.isfinite(obs).all():
        raise ValueError("Invalid observation")
    for key, values in zip(('proprio','root_quat_hist','ref_kp'), np.split(obs,[930,1010])):
        data[key][0] = values
    start = time.perf_counter_ns()
    result = run(0)
    ms = (time.perf_counter_ns()-start)/1e6
    sys.stdout.buffer.write(result.tobytes()+np.float32(ms).tobytes())
    sys.stdout.buffer.flush()
