import os
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as mj, numpy as np, imageio_ffmpeg as ff, csv
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import play_live
from render import two_robot_xml,get_robot
root=Path('logs/g1_sparse5')
a=np.load(root/'cycle.npz');rows=list(csv.DictReader(open(root/'cycle.csv')))
m=mj.MjModel.from_xml_string(two_robot_xml(get_robot('g1mj'),True,.85))
m.vis.global_.offwidth=1280;m.vis.global_.offheight=720
m.vis.quality.shadowsize=1024;m.vis.quality.offsamples=2
m.vis.headlight.ambient[:]=.5
d=mj.MjData(m)
cam=mj.MjvCamera();cam.distance=3.15;cam.azimuth=135;cam.elevation=-9;cam.lookat[:]=[0,0,.74]
fonts=[ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',i) for i in [21,28]]
labels=dict(INIT='初始化',READY='等待双扳机',POLICY='策略接管',RETURN='退出过渡',HOLD='姿态保持')
w=ff.write_frames(str(root/'cycle.mp4'),(960,544),fps=25,codec='libx264',quality=8,macro_block_size=1);w.send(None)
print(m.nq,m.body('torso_link').id)
with mj.Renderer(m,544,960) as renderer:
 for i in range(0,len(rows),2):
    r=rows[i];t=float(r['time']);load=float(r['load_N'])
    d.qpos[:36]=a['traj'][i];d.qpos[36:]=a['ghost'][i]
    offset=np.array([.53,.53,0])
    d.qpos[:3]+=offset;d.qpos[36:39]-=offset
    mj.mj_forward(m,d);renderer.update_scene(d,camera=cam)
    sc=renderer.scene
    if load>1:
        g=sc.geoms[sc.ngeom];sc.ngeom+=1
        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([.97,.48,.06,1],np.float32))
        mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.006,d.body('torso_link').xpos+[0,0,.16],a['anchor']+offset)
    img=Image.fromarray(renderer.render());draw=ImageDraw.Draw(img)
    draw.rectangle((0,0,960,54),fill='#11283a')
    phase=labels[r['state']]
    if phase=='策略接管':
        phase='吊架恢复承重' if t>=13.6 else ('跟踪深蹲' if 7<=t<12 else phase)
    draw.text((20,9),f'{t:05.2f} s   {phase}',font=fonts[1],fill='white')
    draw.text((550,13),f'吊架拉力  {load:3.0f} N',font=fonts[0],fill='#ffcc80')
    for j,k in enumerate('LR'):
        draw.rounded_rectangle((790+j*77,9,855+j*77,45),7,fill='#00b486' if r[k]=='1' else '#385567')
        draw.text((815+j*77,13),k,font=fonts[0],fill='white')
    draw.rectangle((0,492,960,544),fill='#11283a')
    draw.text((160,502),'动作库参考',font=fonts[0],fill='#87c6ff')
    draw.text((585,502),'PartyMimic 动力学仿真',font=fonts[0],fill='white')
    draw.rectangle((0,539,int(960*(i+2)/len(rows)),543),fill='#39c9b1')
    if i in (50,400,780):img.resize((480,272)).save('/tmp/cyc%d.png'%i)
    w.send(np.asarray(img).tobytes())
w.close()
