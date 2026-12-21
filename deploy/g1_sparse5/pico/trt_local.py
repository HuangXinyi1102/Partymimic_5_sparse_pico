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

