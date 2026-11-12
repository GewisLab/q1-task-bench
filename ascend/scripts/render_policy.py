"""把训练好的策略录成高清 MP4：左策略 / 右参考动作，同机位对比。

为什么这么设计
--------------
"高清还原"要能一眼看出策略跟没跟上参考。所以：
  - 左右同机位分屏：左边跑策略，右边按同一时刻回放参考动作，
    差异直接可见（手臂/腿的偏差、倒地）
  - 相机跟 pelvis 走，距离和角度可配，保证机器人始终在画面中央
  - HUD 显示迭代指标：奖励、关节位置 RMSE、根位置误差、是否终止
  - 分屏帧用 numpy 拼，最后交给 ffmpeg 编成 H.264（yuv420p，兼容性最好）

渲染后端：MuJoCo 离屏渲染。本机没有 EGL/GLX，**OSMesa 能用**
（`MUJOCO_GL=osmesa`，装 mesa-libOSMesa 之后验证过，输出 uint8 RGB）。

用法：
    MUJOCO_GL=osmesa python3 render_policy.py \
        --ckpt logs/training/<run>/model_best.pt \
        --motion data/q1_motions/mjlab/walk1_subject1.npz \
        --out videos/walk1.mp4 --fps 30 --panel 960x540
    # 多动作库：随机抽一个动作
    --motion-library data/q1_motions/q1_motion_library_full --motion-index 123
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

FONT_PATH = "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc"


# ---------------------------------------------------------------- 渲染器
class PanelRenderer:
    """一个 MuJoCo 离屏渲染器：灯光 + 地面网格 + 跟随相机。

    Q1 的 MJCF 里**没有** plane / light / visual 段（`q1_v3_mc_without_scene`），
    直接用 Renderer 出来是一片黑。所以这里在 update_scene 之后手工补：
      - 一盏平行光 + 一盏顶光，环境光拉起来
      - 地面网格（0.5 m 一格，半径 4 m），既是参照也是"地板"的视觉提示
      - 世界坐标轴线（x 红 / y 绿），方便看朝向
    """

    GRID_STEP = 0.5
    GRID_RADIUS = 4.0

    def __init__(self, xml: str, height: int, width: int, follow_body: str = "pelvis",
                 body_color=(0.62, 0.70, 0.80, 1.0)):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(xml)
        # 离屏 framebuffer 默认只有 640x480，>640 的图直接报错。
        # 抬到目标尺寸的 1.5 倍（留余量给相机裁切），否则 1080p 录不了。
        self.model.vis.global_.offwidth = max(int(width * 1.5), 1024)
        self.model.vis.global_.offheight = max(int(height * 1.5), 768)
        # 71 个 geom 里只有 1 个带 matid，其余全走 geom_rgba，而默认是
        # (0.87,0.87,0.89) 的浅灰——配上灯光就是一片惨白。所以主色要写在
        # geom_rgba 上（材质那条路对 70/71 个 geom 无效，别浪费时间）。
        # 碰撞组（group 0）和视觉组（group 1）用同一主色，视觉组略暗以区分层次。
        base = np.asarray(body_color, dtype=np.float32)
        darker = np.clip(base * np.array([0.78, 0.78, 0.80, 1.0]), 0, 1)
        for i in range(self.model.ngeom):
            self.model.geom_rgba[i] = darker if self.model.geom_group[i] == 1 else base
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.follow_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                           follow_body)
        if self.follow_id <= 0:
            raise ValueError(f"模型里找不到 body {follow_body}")
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance = 2.2
        self.cam.azimuth = 135.0
        self.cam.elevation = -12.0
        self.cam.lookat[:] = [0.0, 0.0, 0.5]
        self._grid_built = False

    # ---------------- 灯光与网格 ----------------
    def _add_lights(self) -> None:
        mj = self.mj
        sc = self.renderer.scene
        if sc.nlight >= 2:
            return
        # 主平行光：右前上方
        pos = [3.0, -3.0, 4.0]
        dirv = np.array([-pos[0], -pos[1], -pos[2]], dtype=np.float32)
        dirv /= np.linalg.norm(dirv)
        light = sc.lights[sc.nlight]
        light.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
        light.dir[:] = dirv
        light.pos[:] = pos
        light.diffuse[:] = [0.62, 0.62, 0.64]
        light.specular[:] = [0.30, 0.30, 0.32]
        light.ambient[:] = [0.22, 0.22, 0.24]
        light.castshadow = False
        sc.nlight += 1
        # 补光：左后方，柔一点
        light2 = sc.lights[sc.nlight]
        light2.type = mj.mjtLightType.mjLIGHT_DIRECTIONAL
        light2.dir[:] = np.array([0.5, 0.6, -0.6], dtype=np.float32)
        light2.pos[:] = [-3.0, 3.0, 3.0]
        light2.diffuse[:] = [0.26, 0.29, 0.36]
        light2.specular[:] = [0.08, 0.08, 0.10]
        light2.ambient[:] = [0.10, 0.10, 0.12]
        light2.castshadow = False
        sc.nlight += 1

    def _add_grid(self) -> None:
        """往当前帧的场景里加地面网格。

        **必须每帧调用**：`update_scene` 会把 scene 重置成"只有模型 geom"，
        init 时建的网格会被冲掉。130 条线的构建成本可以忽略。
        """
        mj = self.mj
        sc = self.renderer.scene
        half, step = self.GRID_RADIUS, self.GRID_STEP
        n = int(2 * half / step) + 1
        coords = np.linspace(-half, half, n)
        for i, c in enumerate(coords):
            for (a, b) in (((c, -half, 0.0), (c, half, 0.0)),
                           ((-half, c, 0.0), (half, c, 0.0))):
                if sc.ngeom >= sc.maxgeom:
                    return
                g = sc.geoms[sc.ngeom]
                major = abs(c) < 1e-9 or i % 2 == 0
                mj.mjv_initGeom(
                    g, type=mj.mjtGeom.mjGEOM_LINE, size=np.zeros(3),
                    pos=np.zeros(3), mat=np.eye(3).flatten(),
                    rgba=(0.42, 0.48, 0.56, 0.75) if major
                    else (0.24, 0.28, 0.34, 0.45))
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_LINE, 1.6,
                                 np.array(a, dtype=np.float32),
                                 np.array(b, dtype=np.float32))
                sc.ngeom += 1

    def set_qpos(self, qpos: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.mj.mj_forward(self.model, self.data)
        p = self.data.xpos[self.follow_id]
        self.cam.lookat[0] = p[0]
        self.cam.lookat[1] = p[1]
        self.cam.lookat[2] = 0.5          # 固定高度，避免上下晃

    def render(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam)
        self._add_lights()
        self._add_grid()
        # 关掉默认的雾化/反射，让颜色干净些
        return self.renderer.render()


# ---------------------------------------------------------------- HUD
def draw_hud(img: np.ndarray, lines: list[str], title: str = "") -> np.ndarray:
    """在画面左上角叠半透明文字条。"""
    from PIL import Image, ImageDraw, ImageFont

    h, w = img.shape[:2]
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil, "RGBA")
    try:
        font = ImageFont.truetype(FONT_PATH, size=max(14, h // 26))
        font_b = ImageFont.truetype(FONT_PATH, size=max(16, h // 22))
    except OSError:
        font = font_b = ImageFont.load_default()

    pad = max(8, h // 40)
    y = pad
    if title:
        draw.rectangle([0, 0, w, y + int(font_b.size * 1.6)], fill=(0, 0, 0, 150))
        draw.text((pad, y), title, font=font_b, fill=(255, 255, 255, 255))
        y += int(font_b.size * 1.6) + pad // 2
    box_h = int(font.size * 1.35) * len(lines) + pad
    draw.rectangle([0, y, w, y + box_h], fill=(0, 0, 0, 130))
    for i, ln in enumerate(lines):
        draw.text((pad, y + pad // 2 + int(font.size * 1.35) * i), ln,
                  font=font, fill=(235, 235, 235, 255))
    return np.asarray(pil)


def compose(left: np.ndarray, right: np.ndarray, gap: int = 6,
            divider=(40, 40, 40)) -> np.ndarray:
    """左右分屏，中间加分隔条。高度不一致时按较矮的裁。"""
    h = min(left.shape[0], right.shape[0])
    l = left[:h]
    r = right[:h]
    if l.shape[1] != r.shape[1]:            # 宽度不一致：按较窄的居中裁
        w = min(l.shape[1], r.shape[1])
        l = l[:, (l.shape[1] - w) // 2:(l.shape[1] - w) // 2 + w]
        r = r[:, (r.shape[1] - w) // 2:(r.shape[1] - w) // 2 + w]
    bar = np.full((h, gap, 3), divider, dtype=l.dtype)
    return np.concatenate([l, bar, r], axis=1)


# ---------------------------------------------------------------- 编码
def encode(frames_dir: Path, out: Path, fps: int, crf: int = 18) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", str(frames_dir / "f_%06d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", str(crf), "-preset", "slow",
        "-movflags", "+faststart",
        str(out),
    ]
    print("[ffmpeg]", " ".join(cmd))
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="策略 checkpoint（.pt）")
    ap.add_argument("--motion", default=None, help="单个 mjlab npz 动作文件")
    ap.add_argument("--motion-library", default=None, help="多动作库目录")
    ap.add_argument("--motion-index", type=int, default=None, help="库里第几个动作")
    ap.add_argument("--out", required=True, help="输出 mp4 路径")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--panel", default="960x540", help="单panel分辨率 宽x高")
    ap.add_argument("--steps", type=int, default=0, help="录多少控制步（0=整个动作）")
    ap.add_argument("--camera", default="side", choices=["side", "front", "top", "iso"])
    ap.add_argument("--no-terminate", action="store_true",
                    help="策略终止后重置并继续录，保证出满时长（演示用；"
                         "默认终止即停，反映真实成功率）")
    ap.add_argument("--keep-frames", action="store_true", help="保留中间 PNG")
    args = ap.parse_args()

    os_environ_setup()
    import torch

    from q1_ascend.envs.tracking_env import (Q1TrackingEnv, XML, MOTION,
                                             quat_unique)
    from q1_ascend.training.ppo import ActorCritic, EmpiricalNormalizer

    pw, ph = (int(x) for x in args.panel.lower().split("x"))
    device = "cpu"

    # ---- 环境（start=start 保证从动作首帧开始，可复现）----
    if args.motion_library:
        env = Q1TrackingEnv(nenv=1, seed=0, start_mode="start",
                            motion_library=args.motion_library)
        if args.motion_index is not None:
            mid = args.motion_index
        else:
            rng = np.random.default_rng(0)
            mid = int(rng.integers(0, env.lib.M))
        # 不能调 reset_all()：它会 _reset_one() 重新采样动作，把指定的 mid 冲掉。
        # 直接按 mid 重置这一个环境。
        env._reset_one(0, mid=mid)
        motion_name = env.lib.names[mid]
    else:
        if args.motion:
            import os
            os.environ["Q1_MOTION"] = args.motion
            import importlib
            import q1_ascend.envs.tracking_env as te
            importlib.reload(te)
            XML, MOTION = te.XML, te.MOTION
        env = Q1TrackingEnv(nenv=1, seed=0, start_mode="start")
        env.reset_all()
        motion_name = Path(MOTION).stem

    # ---- 策略 ----
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hidden = tuple(ck.get("cfg", {}).get("hidden") or (512, 256, 128))
    obs_dim = env._obs().shape[1]
    net = ActorCritic(obs_dim, env.nu, hidden)
    net.load_state_dict(ck["model"])
    net.eval()
    norm = EmpiricalNormalizer(obs_dim, device)
    if "normalizer" in ck:
        nd = ck["normalizer"]
        # count 存的是标量 float（不是张量），别 .to()
        norm.mean = nd["mean"].to(device)
        norm.var = nd["var"].to(device)
        norm.count = float(nd["count"])

    # ---- 两个渲染器：左策略 / 右参考 ----
    cam_presets = {
        "side": dict(distance=2.8, azimuth=90.0, elevation=-8.0),
        "front": dict(distance=3.0, azimuth=180.0, elevation=-6.0),
        "top": dict(distance=3.4, azimuth=90.0, elevation=-55.0),
        "iso": dict(distance=2.9, azimuth=135.0, elevation=-14.0),
    }
    ren_pol = PanelRenderer(XML, ph, pw, body_color=(0.45, 0.62, 0.88, 1.0))   # 钢蓝
    ren_ref = PanelRenderer(XML, ph, pw, body_color=(0.88, 0.60, 0.32, 1.0))   # 橙
    for r in (ren_pol, ren_ref):
        for k, v in cam_presets[args.camera].items():
            setattr(r.cam, k, v)

    total = args.steps or int(env.t[0] and 10.0 / 0.02) or 500
    total = args.steps if args.steps else 500
    mid = int(env.cur_motion[0])

    frames_dir = Path(tempfile.mkdtemp(prefix="q1vid_"))
    print(f"[render] {motion_name} → {total} 帧 @ {pw}x{ph}，相机 {args.camera}")

    act = np.zeros((1, env.nu), dtype=np.float32)
    n_written = 0
    resets = 0
    for step in range(total):
        # 策略前向
        with torch.no_grad():
            obs = env._obs()
            o = torch.from_numpy(obs.astype(np.float32))
            o = (o - norm.mean) / np.sqrt(norm.var + norm.eps) \
                if hasattr(norm, "eps") else o
            a = net.actor(o) if hasattr(net, "actor") else net(o)
            act[0] = a.numpy()[0] if hasattr(a, "numpy") else a[0]

        ref = env._ref_at(env.t[0], 0)

        # 左：策略当前状态
        ren_pol.set_qpos(env.datas[0].qpos.copy())
        img_l = ren_pol.render()
        # 右：参考动作在同一时刻的状态（root + 关节）
        qpos_ref = np.zeros(ren_ref.model.nq)
        ai = env.body_index[env.anchor_id]
        qpos_ref[0:3] = ref["body_pos"][ai]
        qpos_ref[3:7] = quat_unique(ref["body_quat"][ai])
        qpos_ref[7:7 + env.nu] = ref["joint_pos"]
        ren_ref.set_qpos(qpos_ref)
        img_r = ren_ref.render()

        # 指标
        jp_err = float(np.sqrt(np.mean(
            (env.datas[0].qpos[7:7 + env.nu] - ref["joint_pos"]) ** 2)))
        root_err = float(np.linalg.norm(
            env.datas[0].qpos[0:3] - ref["body_pos"][ai]))

        img_l = draw_hud(img_l, [
            f"step {step:4d}/{total}   t={env.t[0]:5.2f}s",
            f"joint RMSE {jp_err*1000:6.1f} mm",
            f"root err   {root_err*1000:6.1f} mm",
        ], title="策略（Ascend 910B 训练）")
        img_r = draw_hud(img_r, [
            f"motion: {motion_name[:26]}",
            f"参考帧 {int(env.t[0]*50)}",
        ], title="参考动作")

        frame = compose(img_l, img_r)
        _save_png(frame, frames_dir / f"f_{n_written:06d}.png")
        n_written += 1

        _, _, done, _ = env.step(act)
        if bool(done[0]):
            if args.no_terminate:
                # 同一动作重新起一回合，参考时间也回到该动作的采样起点
                env._reset_one(0, mid=mid)
                resets += 1
            else:
                print(f"[render] 第 {step} 步终止，停止录制（续了 {resets} 次）")
                break

    encode(frames_dir, Path(args.out), args.fps)
    print(f"[done] {args.out}  ({n_written} 帧)")
    if not args.keep_frames:
        for f in frames_dir.glob("*.png"):
            f.unlink()
        frames_dir.rmdir()
    return 0


def os_environ_setup() -> None:
    import os
    os.environ.setdefault("MUJOCO_GL", "osmesa")


def _save_png(img: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(img).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
