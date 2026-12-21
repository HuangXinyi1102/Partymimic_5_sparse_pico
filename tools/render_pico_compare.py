import os
os.environ.setdefault('MUJOCO_GL','egl')
from play_live import Scene,make_scene_cfg,deploy
import numpy as np,mujoco as mj,imageio_ffmpeg as ff
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
root=Path('logs/pico_compare')
names=['g1_sparse5','g1_sparse5_20ms','g1_sparse5_backpack_200ms','g1_sparse5_backpack_20ms']
labels=['原版  200 ms','原版  20 ms','背包  200 ms','背包  20 ms']
a=[dict(np.load(root/(k+'.npz'))) for k in names]
m=Scene(make_scene_cfg(deploy.get_robot('g1mj_backpack'),1),device='cpu').compile()
m.vis.headlight.ambient[:]=.6
m.vis.quality.offsamples=2
m.vis.quality.shadowsize=512
d=mj.MjData(m)
cam=mj.MjvCamera();cam.distance=2.8;cam.azimuth=113;cam.elevation=-8;cam.lookat[:]=[0,0,.75]
font=lambda size:ImageFont.truetype('/usr/share/fonts/truetype/arphic/uming.ttc',size)
f,g=font(21),font(18)
w=ff.write_frames(str(root/'compare.mp4'),(1280,576),fps=25,codec='libx264',quality=8,macro_block_size=1);w.send(None)
with mj.Renderer(m,416,320) as renderer:
 for i in range(0,2126,2):
    img=Image.new('RGB',(1280,576),'#102437');draw=ImageDraw.Draw(img)
    t=(i-150)/50
    phase='模拟吊架初始化' if t<0 else ('接管与卸载' if t<1.5 else '人体动作跟踪')
    draw.text((20,10),f'G1   /   {phase}     {t:+06.2f} s',font=f,fill='white')
    draw.text((728,12),'青色圆点为右腕参考位置    |    记录窗口间隙已插值',font=g,fill='#8ee6de')
    for j,data in enumerate(a):
        x=j*320
        idx=min(i,len(data['traj'])-1)
        row=data['metrics'][idx]
        d.qpos[:]=data['traj'][idx]
        mj.mj_forward(m,d);renderer.update_scene(d,camera=cam)
        sc=renderer.scene
        if t>=0:
            from scipy.spatial.transform import Rotation
            r=data['ref'][max(0,idx-150)]
            yaw=Rotation.from_quat(d.qpos[[4,5,6,3]]).as_euler('ZYX')[0]-Rotation.from_quat(r[0,[4,5,6,3]]).as_euler('ZYX')[0]
            target=d.qpos[:3]+Rotation.from_euler('z',yaw).apply(r[3,:3]-r[0,:3])
            geom=sc.geoms[sc.ngeom];sc.ngeom+=1
            mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_SPHERE,np.ones(3)*.028,target,np.eye(3).ravel(),np.array([0.,1.,.9,.95],np.float32))
        img.paste(Image.fromarray(renderer.render()),(x,90))
        draw.rectangle((x+1,49,x+318,89),fill='#1d5261' if j>=2 else '#314760')
        draw.text((x+160,69),labels[j],font=f,fill='white',anchor='mm')
        draw.text((x+18,512),f'右肘目标差   {row[3]:5.1f}°',font=g,fill='#ffca89')
        draw.text((x+18,540),f'右腕误差     {row[8]:5.1f} cm' if t>=0 else '尚未接管',font=g,fill='#97eee0')
    if i in [150,1220,1240]:img.resize((800,360)).save(str(root/f'frame{i}.png'))
    w.send(np.asarray(img).tobytes())
w.close()
