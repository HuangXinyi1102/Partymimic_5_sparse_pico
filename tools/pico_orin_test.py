"""Offline only: send observations over SSH, compare with local ONNX. No DDS."""
import argparse
import subprocess
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket')
    parser.add_argument('--pico',action='store_true')
    args = parser.parse_args()
    base = Path('deploy/g1_sparse5')
    session = ort.InferenceSession(str(base/'g1_sparse5.onnx'),providers=['CPUExecutionProvider'])
    cmd = ['ssh','-T','-o','StrictHostKeyChecking=yes']
    if args.socket:
        cmd += ['-S',args.socket]
    cmd += ['orin@192.168.112.159','cd ~/partymimic/sparse5_offline && /usr/bin/python3 orin_offline.py']
    times = []
    def compare(*inputs):
        values = [np.asarray(x,dtype='<f4') for x in inputs]
        packet = np.concatenate(values).tobytes()
        start = time.monotonic()
        proc.stdin.write(packet)
        proc.stdin.flush()
        result = np.frombuffer(proc.stdout.read(120),dtype='<f4')
        elapsed = (time.monotonic()-start)*1000
        expected = session.run(None,dict(zip(('proprio','root_quat_hist','ref_kp'),values)))[0]
        np.testing.assert_allclose(result[:29],expected,atol=1e-4,rtol=1e-4)
        times.append((elapsed,result[-1],np.max(abs(result[:29]-expected))))
        return result[:29]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        if proc.stdout.read(5)!=b'READY':
            raise RuntimeError('Orin not ready')
        if not args.pico:
            data = np.load(base/'g1_sparse5.check.npz')
            for _ in range(100):
                compare(*(data[k] for k in ('proprio','root_quat_hist','ref_kp')))
                time.sleep(.01)
        else:
            import torch
            from play_live import LiveG1, PicoWindow, pico_reader, CONTROL_DT
            torch.set_num_threads(1)
            sim = LiveG1('logs/g1_sparse5/last.pt',None)
            window = PicoWindow(np.column_stack((sim.data.xpos[sim.links],sim.data.xquat[sim.links])),sim.policy.W,CONTROL_DT)
            # Local physics uses local policy. Only one outstanding shadow request.
            from concurrent.futures import ThreadPoolExecutor
            policy = sim.policy
            pending = None
            class Shadow:
                def __call__(self,*inputs):
                    nonlocal pending
                    if pending is None or pending.done():
                        if pending is not None:
                            pending.result()
                        pending = pool.submit(compare,*inputs)
                    return policy(*inputs)
            sim.policy = Shadow()
            with ThreadPoolExecutor(max_workers=1) as pool, pico_reader() as reader:
                print('Waiting for PICO full body',flush=True)
                end = time.monotonic()+60
                count = longest = streak = gaps = 0
                deadline = time.monotonic()
                while time.monotonic()<end and count<500:
                    s=reader.get_latest()
                    if not window.calibrated and window.decode(s) is not None:
                        sim.reset()
                        window.calibrate(s)
                    ref=window.update(s)
                    if ref is not None:
                        sim.step(np.zeros(3),ref)
                        count+=1
                        streak+=1
                        longest=max(streak,longest)
                    elif streak:
                        gaps+=1
                        streak=0
                    deadline=max(deadline+CONTROL_DT,time.monotonic())
                    time.sleep(max(0,deadline-time.monotonic()))
                if pending is not None:
                    pending.result()
                print('local frames, longest run, breaks',count,longest,gaps)
    if not times:
        raise RuntimeError('No valid frames')
    print(len(times),'frames; rows p50,p95,max; columns roundtrip ms, inference ms, absolute error',np.percentile(times,[50,95,100],axis=0))
if __name__=='__main__':
    main()
