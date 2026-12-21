"""Side-by-side rendering of saved simulation results. No live control."""
import os
import argparse
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from play_live import Scene, deploy, make_scene_cfg

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--orin", action="store_true", help="Visualize the Orin TensorRT simulation")
parser.add_argument("--session", type=Path, default=Path("logs/pico_compare/session_902"))
comparison = parser.add_mutually_exclusive_group()
comparison.add_argument("--wrist", action="store_true", help="Compare wrist calibration at equal handover duration")
comparison.add_argument("--reach-mm", type=int, help="Show projection with errors against the unaltered goals")
args = parser.parse_args()
root = args.session / ("orin" if args.orin else "")
if args.reach_mm:
    dest = [root / "blend_400ms", root / f"reach_{args.reach_mm}mm"]
    labels = ["原始手腕目标", f"肩腕距离上限 {args.reach_mm/10:g} cm"]
    fields = [("left_angle", "左肘角度", "°"), ("right_angle", "右肘角度", "°"),
              ("error_cm", "两腕中较大位置误差", " cm")]
    note = "同一段 PICO 记录   ·   两侧均用 0.4 秒过渡   ·   误差均相对原始手腕目标计算"
    name = "reach"
elif args.wrist:
    dest = [root / "blend_400ms", root / "height_check" / "blend_400ms"]
    labels = ["原始标定", "双腕等高标定"]
    fields = [("elbow_deg", "右肘实际角度", "°"), ("sim_elbow_gap_deg", "右肘目标偏差", "°"),
              ("right_wrist_cm", "右腕位置误差", " cm")]
    note = "同一段 PICO 记录   ·   均为 0.4 秒平滑接管   ·   右侧仅调整标定时的右腕高度"
    name = "wrist"
else:
    dest = [root, root / "blend_400ms"]
    labels = ["直接接管", "0.4 秒平滑接管"]
    fields = [("target_step_deg","关节目标最大变化","°"), ("ankle_step_deg","右踝实际转动","°"),
              ("right_wrist_cm","右腕位置误差"," cm")]
    note = "每段独立初始化   ·   角度变化按每 20 ms 计算   ·   两侧使用相同 PICO 记录"
    name = "handover"
metrics = [np.genfromtxt(p/"metrics.csv", delimiter=",", names=True, dtype=None, encoding="utf8") for p in dest]
np.testing.assert_array_equal(metrics[0]["index"], metrics[1]["index"])
np.testing.assert_array_equal(metrics[0]["trial"], metrics[1]["trial"])
trials = np.unique(metrics[0]["trial"])
m = Scene(make_scene_cfg(deploy.get_robot("g1mj_backpack"), 1), device="cpu").compile()
d = mj.MjData(m)
m.vis.headlight.ambient[:] = .58
m.vis.quality.offsamples = 2
m.vis.quality.shadowsize = 512
m.vis.global_.offwidth, m.vis.global_.offheight = 640, 512
cam = mj.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 2.45, 122, -9
cam.lookat[:] = [0, 0, .73]
if args.reach_mm:
    cam.distance = 2.65
    cam.lookat[:] = [-.06, .09, .76]
white, muted, cyan, amber = "#f0f6ff", "#b9ccdf", "#71efe0", "#ffc180"
bg = "#0e1d2f"
fonts = {k: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", k, index=2)
         for k in (17, 19, 21, 24, 27, 29)}


def view(renderer, track, i, original):
    d.qpos[:] = track["traj"][i]
    mj.mj_forward(m, d)
    renderer.update_scene(d, camera=cam)
    scene = renderer.scene

    def marker(kind, radius, pos, color):
        g = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(g, kind, np.full(3, radius), pos, np.eye(3).ravel(), np.array(color, np.float32))
        return g

    if track["load"][i] > 1:
        cap = mj.mjtGeom.mjGEOM_CAPSULE
        line = marker(cap, .006, np.zeros(3), [1, .6, .16, 1])
        torso = d.body("robot/torso_link")
        at = torso.xpos + torso.xmat.reshape(3, 3)[:, 2]*.35
        mj.mjv_connector(line, cap, .006, at, track["anchor"])
    if i >= 200:
        ref = track["refs"][i-200]
        yaw = Rotation.from_quat(d.qpos[[4, 5, 6, 3]]).as_euler("ZYX")[0]
        yaw -= Rotation.from_quat(ref[0, [4, 5, 6, 3]]).as_euler("ZYX")[0]
        for k in (2, 3):
            goal = d.qpos[:3] + Rotation.from_euler("z", yaw).apply(ref[k, :3]-ref[0, :3])
            if args.reach_mm:
                raw = original["refs"][i-200]
                old = d.qpos[:3] + Rotation.from_euler("z", yaw).apply(raw[k, :3]-raw[0, :3])
                if np.linalg.norm(old-goal) > .025:
                    marker(mj.mjtGeom.mjGEOM_SPHERE, .018, goal, [1, .57, .04, 1])
                goal = old
            marker(mj.mjtGeom.mjGEOM_SPHERE, .021, goal, [0, 1, .85, .95])
    return Image.fromarray(renderer.render())


def render(renderer, tracks, series, trial, i):
    img = Image.new("RGB", (1280, 720), bg)
    draw = ImageDraw.Draw(img)
    def text(x, y, msg, size, color=white):
        draw.text((x, y), msg, font=fonts[size], fill=color, anchor="lm")
    backend = "Orin" if args.orin else "本机"
    text(25, 30, f"G1  /  {backend}  /  MuJoCo    ·    第 {trial} 段，共 {len(trials)} 段", 24)
    phase = "SONIC 初始化" if i < 150 else "保持站姿" if i < 200 else "PartyMimic 跟踪"
    speed = "0.2× 慢放" if 200 <= i < 225 else "1× 原速"
    text(608, 30, phase, 21, cyan)
    text(877, 30, f"接管时间  {(i-200)/50:+.2f} s", 19)
    text(1115, 30, speed, 19, amber)
    for k, (track, series_k, label, color) in enumerate(zip(tracks, series, labels, [amber, cyan])):
        x = 640*k
        img.paste(view(renderer, track, i, tracks[0]), (x, 60))
        draw.rounded_rectangle((x+18, 76, x+286, 124), 9, fill=bg)
        text(x+33, 99, label, 24, color)
        sample = series_k[i-200] if i >= 200 else None
        if args.reach_mm and sample is not None:
            sample = {key: values[i-200] for key, values in track["measured"].items()}
            sample["error_cm"] = max(sample["left_original_cm"], sample["right_original_cm"])
            if max(sample["left_angle"], sample["right_angle"]) > 120:
                draw.rounded_rectangle((x+374, 76, x+620, 124), 9, fill="#7e2637")
                text(x+390, 99, "肘部超过模型限位", 21)
        if args.wrist and sample is not None and sample["elbow_deg"] > 120:
            draw.rounded_rectangle((x+374, 76, x+620, 124), 9, fill="#7e2637")
            text(x+390, 99, "右肘超过模型限位", 21)
        for col, (key, title, unit) in enumerate(fields):
            xp = x + 26 + 211*col
            text(xp, 599, title, 17, muted)
            text(xp, 638, "—" if sample is None else f"{sample[key]:.2f}{unit}", 27, color)
    draw.line((640, 60, 640, 658), "#3a526a", 2)
    draw.line((24, 669, 1256, 669), "#3a526a", 2)
    text(24, 693, note, 17, muted)
    text(889, 693, "青点为原始目标" if args.reach_mm else "青点为双腕参考", 17, cyan)
    text(1082, 693, "橙点为收回后目标" if args.reach_mm else "橙线为模拟吊架", 17, amber)
    return img


def main():
    writer = ff.write_frames(str(root/f"{name}.mp4"), (1280, 720), fps=25, codec="libx264",
                             quality=8, macro_block_size=1, output_params=["-movflags", "+faststart"])
    writer.send(None)
    frames = 0
    try:
        with mj.Renderer(m, 512, 640) as renderer:
            for trial in trials:
                tracks = [dict(np.load(p/f"trial_{trial}.npz")) for p in dest]
                series = [a[a["trial"] == trial] for a in metrics]
                n = len(series[0])
                assert all(len(t["traj"]) == n+200 for t in tracks)
                mask = np.ones((6, 7), dtype=bool)
                if args.wrist:
                    mask[3, :3] = False
                if args.reach_mm:
                    mask[2:4, :3] = False
                    for track, kind in zip(tracks, ("original", "projected")):
                        track["measured"] = dict(np.load(dest[1]/f"{kind}_{trial}.npz"))
                        assert all(len(v) == n for v in track["measured"].values())
                np.testing.assert_array_equal(tracks[0]["refs"][:, mask], tracks[1]["refs"][:, mask])
                # First initialization in full, subsequent holds for half a second.
                timeline = [(i, 1) for i in range(0 if trial == 1 else 176, 200, 2)]
                timeline.extend((200+i, 2+(i%2)) for i in range(min(25, n)))
                timeline.extend((200+i, 1) for i in range(25, n, 2))
                for i, repeats in timeline:
                    img = render(renderer, tracks, series, trial, i)
                    if args.reach_mm and trial == trials[0] and i == 477:
                        img.save(root/"reach_arms.png")
                    if trial == trials[0] and i == (213 if args.wrist else 202):
                        img.save(root/f"{name}.png")
                    if trial == trials[-1] and i == min(303, 199+n):
                        img.save(root/f"{name}_tracking.png")
                    for _ in range(repeats):
                        writer.send(img.tobytes())
                        frames += 1
                print(trial, frames, flush=True)
    finally:
        writer.close()
    print("Duration", frames/25)


if __name__ == "__main__":
    main()
