"""Render the saved simulation, with measured trajectory and scripted input labels."""
import os,csv
os.environ.setdefault('MUJOCO_GL','egl')
from play_live import Scene,make_scene_cfg,deploy
import numpy as np,mujoco as mj,imageio_ffmpeg as ff
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
root=Path('logs/pico_compare/sonic_backpack')
a=dict(np.load(root/'cycle.npz'));rows=list(csv.DictReader(open(root/'cycle.csv')))
m=Scene(make_scene_cfg(deploy.get_robot('g1mj_backpack'),1),device='cpu').compile()
m.vis.headlight.ambient[:]=.58
m.vis.quality.offsamples=2
m.vis.quality.shadowsize=512
m.vis.global_.offwidth=720;m.vis.global_.offheight=576
d=mj.MjData(m)
cam=mj.MjvCamera();cam.distance=2.27;cam.azimuth=117;cam.elevation=-7;cam.lookat[:]=[0,0,.75]
font=lambda size:ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',size)
f,g,big=font(22),font(17),font(29)
labels={'INIT':'SONIC 姿态初始化','WAIT':'等待双扳机','TRACK':'PartyMimic 接管','RETURN':'退出策略 · 平滑过渡','HOLD':'保持默认姿态','DAMP':'程序退出 · 仅阻尼'}
w=ff.write_frames(str(root/'cycle.mp4'),(1024,576),fps=25,codec='libx264',quality=8,macro_block_size=1);w.send(None)
with mj.Renderer(m,576,672) as renderer:
 for i in range(0,len(rows),2):
    row=rows[i];t=i/50;phase=row['phase'];load=float(row['load_N'])
    d.qpos[:]=a['traj'][i]
    mj.mj_forward(m,d);renderer.update_scene(d,camera=cam)
    sc=renderer.scene
    def geom(kind,size,pos,color):
        o=sc.geoms[sc.ngeom];sc.ngeom+=1
        mj.mjv_initGeom(o,kind,np.full(3,size),pos,np.eye(3).ravel(),np.array(color,np.float32))
        return o
    if load>1:
        o=geom(mj.mjtGeom.mjGEOM_CAPSULE,.006,np.zeros(3),[1,.55,.1,1])
        mj.mjv_connector(o,mj.mjtGeom.mjGEOM_CAPSULE,.006,d.body('robot/torso_link').xpos+[0,0,.17],a['anchor'])
    if phase=='TRACK':
        r=a['refs'][i-200]
        yaw=Rotation.from_quat(d.qpos[[4,5,6,3]]).as_euler('ZYX')[0]-Rotation.from_quat(r[0,[4,5,6,3]]).as_euler('ZYX')[0]
        for k in (2,3):
            target=d.qpos[:3]+Rotation.from_euler('z',yaw).apply(r[k,:3]-r[0,:3])
            geom(mj.mjtGeom.mjGEOM_SPHERE,.024,target,[0,1,.85,.95])
    img=Image.new('RGB',(1024,576),'#102337');img.paste(Image.fromarray(renderer.render()),(0,0))
    draw=ImageDraw.Draw(img)
    def text(x,y,v,font=g,color='#f2f6ff'):draw.text((x,y),v,font=font,fill=color)
    text(18,14,'G1   /   MuJoCo     '+f'{t:05.2f} s',f)
    text(695,23,'BACKPACK    /    200 ms',f,'#69e3d3')
    title=labels[phase]
    if 5.5<=t<43.5:title='跟踪 PICO 动作'
    if 43.5<=t<45:title='回到中立参考姿态'
    if 45<=t<47:title='吊架重新承重'
    text(695,69,title,big)
    for j,key in enumerate(('L','R')):
        draw.rounded_rectangle((695+j*77,130,758+j*77,165),7,fill='#04a783' if row[key]=='1' else '#37516a')
        text(719+j*77,134,key,f)
    text(856,137,'模拟扳机')
    for j,(k,lab,unit) in enumerate([('load_N','吊架拉力','N'),('tilt','骨盆倾角','°'),('elbow','右肘实际角度','°'),('elbow_gap','右肘目标偏差','°'),('wrist_cm','右腕跟踪误差','cm')]):
        y=198+52*j
        text(695,y,lab,g,'#b2c5d9')
        value=float(row[k])
        text(878,y-3,'—' if np.isnan(value) or (k=='wrist_cm' and phase!='TRACK') else f'{value:5.2f} {unit}',f)
    text(695,481,'橙线  模拟吊架',g,'#ffbf70')
    text(695,510,'青点  双腕参考位置',g,'#69e3d3')
    text(695,539,'动作窗口之间使用插值',g,'#b2c5d9')
    draw.rectangle((0,571,int(1024*(i+2)/len(rows)),575),fill='#39c9b1')
    if i in (200,1260,2350,2510):img.save(root/f'frame{i}.png')
    w.send(np.asarray(img).tobytes())
w.close()
