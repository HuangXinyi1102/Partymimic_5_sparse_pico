"""Render local saved MuJoCo trajectories with measured load and tilt."""
import csv,os
os.environ.setdefault("MUJOCO_GL","egl")
from pathlib import Path
import mujoco as mj,numpy as np, imageio_ffmpeg as ff
from PIL import Image, ImageDraw, ImageFont
base=Path(__file__).resolve().parents[1]
out=base/'logs/pico_compare/party_hoist'
m=mj.MjModel.from_binary_path(str(base/'deploy/sonic_cycle/backpack.mjb'))
m.vis.global_.offwidth=640;m.vis.global_.offheight=572
m.vis.quality.offsamples=2;m.vis.quality.shadowsize=512
m.vis.headlight.ambient[:]=.55
d=mj.MjData(m)
cam=mj.MjvCamera();cam.distance=2.65;cam.azimuth=125;cam.elevation=-6;cam.lookat[:]=[.04,0,.88]
def font(n,b=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
title=font(24,True);label=font(19);num=font(21,True);sub=font(16)
def render(keys,titles,filename):
    data=[dict(np.load(out/(key+'.npz'))) for key in keys]
    rows=[list(csv.DictReader(open(out/(key+'.csv')))) for key in keys]
    if keys==['direct','init']:
        # Align both time axes at policy activation.
        rows[1]=rows[1][150:]
        data[1]['traj']=data[1]['traj'][150:]
    total=len(rows[0])
    assert all(len(r)==total for r in rows)
    w=ff.write_frames(str(out/(filename+'.mp4')),(1280,800),fps=25,codec='libx264',quality=8,macro_block_size=1,output_params=['-movflags','+faststart'])
    w.send(None)
    with mj.Renderer(m,572,640) as renderer:
        for i in range(0,total,2):
            img=Image.new('RGB',(1280,800),'#101d2a');draw=ImageDraw.Draw(img)
            for j,a in enumerate(data):
                x=640*j
                r=rows[j][i]; load=float(r['rope_N']);t=float(rows[0][i]['time'])
                d.qpos[:]=a['traj'][i];mj.mj_forward(m,d)
                renderer.update_scene(d,camera=cam)
                sc=renderer.scene
                if load>.1:
                    g=sc.geoms[sc.ngeom];sc.ngeom+=1
                    mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.full(3,.006),np.zeros(3),np.eye(3).ravel(),np.array([1,.51,.08,1],np.float32))
                    body=d.body('robot/torso_link')
                    mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.006,body.xpos+.18*body.xmat.reshape(3,3)[:,2],a['anchor'])
                img.paste(Image.fromarray(renderer.render()),(x,66))
                draw.text((x+22,14),titles[j],font=title,fill='#edf4ff')
                phase={'POSITION':'位置控制','PARTY':'策略已接管','INIT':'悬空初始化','AIR':'悬空保持' if keys[j]=='fixed' else '悬空接管','LOWER':'缓慢放绳','GROUND':'放绳结束'}[r['stage']]
                draw.text((x+606,20),phase,font=label,fill='#74daca',anchor='ra')
                ground=float(r['left_N'])+float(r['right_N'])
                for k,(name,value,color) in enumerate([('吊绳拉力',f'{load:.1f} N','#ffb252'),('双脚支撑力',f'{ground:.1f} N','#62dbca'),('骨盆倾角',f'{float(r["tilt"]):.1f}°','#f2f6fa')]):
                    draw.text((x+24+k*208,650),name,font=label,fill='#bdd0dd')
                    draw.text((x+24+k*208,680),value,font=num,fill=color)
            draw.line((640,0,640,730),fill='#516270',width=2)
            draw.line((0,730,1280,730),fill='#425261')
            draw.text((24,749),f'MuJoCo    /    G1  背包模型    /    {t:05.2f} s',font=label,fill='#d5e6f0')
            draw.text((1256,752),'整机重力 341 N     ·     橙线表示吊绳受力     ·     固定站立参考',font=sub,fill='#a5c2d6',anchor='ra')
            draw.rectangle((0,795,int(1280*(i+2)/total),799),fill='#58cebe')
            if i in (50,400,total-2):img.save(out/f'{filename}_{i}.png')
            w.send(np.asarray(img).tobytes())
    w.close()
if __name__=='__main__':
    render(['fixed','init'],['仅保持初始化关节角度','初始化后由 PartyMimic 接管'],'comparison')
    render(['direct','init'],['自然悬垂时直接接管','先初始化 3 秒，再接管'],'handoff')
    render(['ground_standing','ground_touch'],['等独立站稳后再切换','双脚接触后切换 PartyMimic'],'ground_compare')
