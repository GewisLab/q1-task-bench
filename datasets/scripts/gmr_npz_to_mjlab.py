#!/usr/bin/env python3
"""把 GMR 重定向输出的 npz 转成 mjlab tracking 任务可直接加载的 npz。

GMR（scripts/bvh_to_robot.py --save_as_npz）输出的字段与真实语义
（2026-11-03 用 MuJoCo FK 逐 body 实测校准，误差 1e-6 m）：

    dof_positions [T,22]    关节角，列序 = q1_v3.xml 的 joint 序，与 mjlab 完全一致
    body_positions[T,26,3]  **世界系** body 位置。GMR 的 kinematics_model 解析的
                            就是 mjlab 同一份 q1_v3.xml（逐字节相同），其 FK 结果
                            与 MuJoCo 对 (root_pos, root_rot, dof_pos) 的
                            mj_kinematics 输出一致
    body_rotations[T,26,4]  世界系 body 四元数，**xyzw**（GMR 的 torch_utils 约定
                            w 在最后一维：q_w = q[:, -1]）
    body_lin_vel_w / body_ang_vel_w [T,26,3]  世界系速度，由上面两者差分得到
    root_pos [T,3]          pelvis 世界位置，但 x/y 已被 GMR 的 ROOT_ORIGIN_OFFSET
                            平移到首帧原点；**body_positions 未同步平移**
    root_rot [T,4]          pelvis 四元数，**wxyz**（GMR 存盘前单独重排过，
                            与 body_rotations 的 xyzw 不一致——这是 GMR 自己的怪癖）

mjlab tracking 的 MotionLoader 只读 7 个字段（以官方 q1_getUp.npz 为基准）：
    fps、joint_pos [T,22]、joint_vel [T,22]、body_pos_w [T,26,3]、
    body_quat_w [T,26,4]、body_lin_vel_w [T,26,3]、body_ang_vel_w [T,26,3]
    （joint_names / body_names 官方文件里没有，MotionLoader 也不读；本脚本仍然写出，
     供 verify_npz.py 与 merge_motions.py 做关节限位检查用）
    body 数组的**行序必须与 mjlab 模型的 body 序一致**——MotionLoader 用
    ``robot.find_bodies(cfg.body_names)`` 得到的机器人自身下标去索引 motion 数组。

转换策略（2026-11-03 修订）

一段动作的本征表示是 **root 位姿 + 22 个关节角**，body 位姿只是它的 FK 投影。
因此重采样在配置空间做，再用 MuJoCo FK 重建全部 body 位姿与速度：

  1. 取配置轨迹（pelvis 位置取自 body_positions[:,0]，即未平移的世界坐标；
     四元数取自 body_rotations[:,0] 并转 wxyz；关节角取 dof_positions）；
  2. 线性插值到目标帧率（位置/关节角线性，四元数 nlerp）；
  3. MuJoCo mj_kinematics 逐帧 FK → body_pos_w / body_quat_w；
  4. 速度由**重采样后的**轨迹差分得到（位置梯度 + 四元数 so3 中心差分，
     与 GMR 的 _so3_derivative 同法），保证参考位置与参考速度自洽——
     mjlab 的 tracking reward 同时用两者（rewards.py 的 body 线/角速度项）；
  5. 贴地抬升：整体上移，使最低 body 点落在 z=0。GMR 的 bvh_to_robot.py 里
     HEIGHT_ADJUST 是 False，倒地/爬行/撑地类动作（pelvis 降到 0.03 m 的那些）
     会有 body 陷到地面以下最多 0.36 m；mjlab 平地场景地面在 z=0，参考动作陷下去
     机器人既够不到也会被地面顶起来。整体平移不改变动作形状，也不影响速度。
  6. root x/y 重锚定：把 pelvis 首帧平移到原点。依据是 mjlab 的 MotionCommand
     以 ``anchor_body_name = "pelvis"`` 的 ``body_pos_w[:, 0]`` 作为 reset 时
     机器人的根位置（commands.py:562），官方 q1_getUp.npz 的 pelvis 也从原点起步。

为什么不再直接透传 body_positions：直接对世界系位置做线性插值会把快速摆动
的肢体"弦切"（圆弧插成弦），骨长出现 2~5 mm 偏差——run/sprint 类动作全部中招。
按配置重采样 + FK 后骨长恒等（偏差 0），参考动作严格落在机器人骨架上。

若环境里没有 mujoco 或找不到 Q1 模型，退化为直接透传 GMR 的世界系数据
（仍远好于历史版本手搓的 FK，但骨长会有毫米级弦切误差，脚本会打印警告）。

历史教训（值得记住，别再犯）：本脚本早期版本误以为 ``body_positions`` 是
"相对 parent 的局部坐标"，在上面又手搓了一层 FK（含按 URDF 命名推断父子关系）。
结果是 66 个动作的 body_pos_w/body_quat_w 全部损坏：torso→head 骨长从恒定的
0.26 m 变成 0.66~3.26 m 抖动，z 范围炸到 ±10 m，而当时的结构校验
（维度/NaN/限位）全部通过。真正的判据是**骨长恒定**，已补进 verify_npz.py。

用法：
    python3 gmr_npz_to_mjlab.py INPUT.npz [-o OUTPUT.npz] [--fps 50] [--verify] [--no-anchor]

模型路径按 /root/CLAUDE.md 的约定解析：Q1_XML 环境变量优先（官方资产只引用不分发），
否则依次尝试 mjlab 与 GMR 自带的 q1_v3.xml。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

#: mjlab 官方动作库的基准帧率（q1_getUp.npz / q1_lie.npz 实测）
MJLAB_FPS = 50.0

#: 常见标称帧率，用于把 GMR 实测帧率（如 30.0003）吸附到标称值
NOMINAL_FPS = (24.0, 25.0, 30.0, 50.0, 60.0, 100.0, 120.0)

#: Q1 模型候选路径（按优先级）。Q1_XML 环境变量优先，见模块 docstring。
#: 本机资产缓存排最前（官方资产仅引用不分发，见 /workspace/q1-ascend/assets/README.md）
Q1_XML_CANDIDATES = (
    "/workspace/q1-ascend/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml",
    "/workspace/q1-ascend/upstream/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc.xml",
    "/workspace/q1-ascend/upstream/GMR/assets/q1/xml/q1_v3_mc.xml",
    "/root/autodl-tmp/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3.xml",
    "/root/autodl-tmp/repos/GMR/assets/q1/xml/q1_v3.xml",
    "/autodl-tmp/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3.xml",
)


# ---------------------------------------------------------------- 基础工具

def nominal_fps(fps: float, tol: float = 0.01) -> float:
    """把实测帧率吸附到最近的标称值（容差 1%），避免 30.0003 这类噪声参与重采样。"""
    for cand in NOMINAL_FPS:
        if abs(fps - cand) / cand < tol:
            return cand
    return fps


def interp_axis0(traj: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """沿轴 0 做向量化线性插值。traj: [T, ...] → [len(t_dst), ...]。"""
    T = traj.shape[0]
    if T < 2:
        return np.repeat(traj[:1], len(t_dst), axis=0)
    idx = np.clip(np.searchsorted(t_src, t_dst, side="right") - 1, 0, T - 2)
    span = np.maximum(t_src[idx + 1] - t_src[idx], 1e-12)
    w = ((t_dst - t_src[idx]) / span).reshape((-1,) + (1,) * (traj.ndim - 1))
    return traj[idx] * (1.0 - w) + traj[idx + 1] * w


def resample(traj: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """按时间重采样轨迹（保持首末端点），支持任意形状 [T, ...]。"""
    if abs(src_fps - dst_fps) < 1e-6:
        return traj.copy()
    t_src = np.arange(len(traj)) / src_fps
    n_dst = max(2, int(round(t_src[-1] * dst_fps)) + 1)
    return interp_axis0(traj, t_src, np.linspace(0.0, t_src[-1], n_dst))


def nlerp_quat(q: np.ndarray) -> np.ndarray:
    """重归一化插值后的四元数（最后一维为 w,x,y,z）。"""
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norms, 1e-12)


# ---------------------------------------------------------------- 四元数（wxyz）

def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """wxyz 四元数乘法，a/b: [...,4]。"""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_conj(q: np.ndarray) -> np.ndarray:
    """共轭四元数。"""
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """wxyz 四元数 → 旋转向量（轴角）。"""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    xyz = q[..., 1:]
    s = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(s, q[..., 0])
    axis = np.where(s[..., None] > 1e-12, xyz / np.maximum(s[..., None], 1e-12), 0.0)
    return axis * angle[..., None]


def angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
    """世界系角速度，so3 中心差分（与 GMR 的 _so3_derivative 同法）。quat: [T,B,4] wxyz。"""
    dt = 1.0 / fps
    if len(quat) < 3:
        return np.zeros_like(quat[..., :3])
    q_rel = quat_mul(quat[2:], quat_conj(quat[:-2]))
    omega = quat_to_rotvec(q_rel) / (2.0 * dt)
    out = np.empty_like(omega[:1].repeat(len(quat), axis=0))
    out[1:-1] = omega
    out[0] = omega[0]
    out[-1] = omega[-1]
    return out


# ---------------------------------------------------------------- FK

def find_q1_xml() -> str | None:
    """按约定解析 Q1 模型路径：Q1_XML 环境变量优先，否则试候选列表。"""
    for key in ("Q1_XML", "Q1_MJCF"):
        val = os.environ.get(key)
        if val and Path(val).is_file():
            return val
    for cand in Q1_XML_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


def forward_kinematics(xml: str, root_pos: np.ndarray, root_quat: np.ndarray,
                       joint_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """用 MuJoCo 逐帧 FK。root_quat/joint_pos 均为 wxyz 序。返回 (body_pos_w, body_quat_w)。"""
    import mujoco

    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    n_body = model.nbody - 1  # 去掉 world
    T = len(joint_pos)
    pos = np.empty((T, n_body, 3), dtype=np.float64)
    quat = np.empty((T, n_body, 4), dtype=np.float64)
    for t in range(T):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = root_quat[t]
        data.qpos[7:] = joint_pos[t]
        mujoco.mj_kinematics(model, data)
        pos[t] = data.xpos[1:]
        quat[t] = data.xquat[1:]
    return pos, quat


# ---------------------------------------------------------------- 转换

def convert(
    src_path: Path,
    dst_path: Path,
    dst_fps: float = MJLAB_FPS,
    verify: bool = False,
    anchor: bool = True,
    ground: str = "lift",
) -> dict:
    """执行转换，返回汇总信息。"""
    src = np.load(src_path, allow_pickle=True)

    def pick(*names: str) -> str:
        """GMR 的 motion_data 同时写了 dof_positions/joint_pos 等两套别名，取第一个存在的。"""
        for n in names:
            if n in src:
                return n
        raise ValueError(
            f"{src_path.name} 缺字段 {list(names)}（不是 GMR --save_as_npz 的产物？）")

    key_pos = pick("dof_positions", "joint_pos")
    key_bpos = pick("body_positions", "body_pos_w")
    key_bquat = pick("body_rotations", "body_quat_w")
    if "fps" not in src:
        raise ValueError(f"{src_path.name} 缺字段 ['fps']")

    src_fps = nominal_fps(float(src["fps"]))
    joint_pos = np.asarray(src[key_pos], dtype=np.float64)      # [T,22]
    body_pos_src = np.asarray(src[key_bpos], dtype=np.float64)  # [T,26,3] 世界系
    body_quat_src = np.asarray(src[key_bquat], dtype=np.float64)  # [T,26,4] xyzw

    joint_names = [str(x) for x in np.asarray(src["dof_names"]).tolist()]
    body_names = [str(x) for x in np.asarray(src["body_names"]).tolist()]

    T = joint_pos.shape[0]
    if T < 2:
        raise ValueError(f"帧数过少（{T}），无法转换")

    # ---- 1. 提取配置轨迹 ----
    # pelvis 位姿取 body_*_src 的第 0 行（世界系、未被 ROOT_ORIGIN_OFFSET 平移），
    # 与 GMR 当初算 FK 时用的 root_pos/root_rot 一致。
    root_pos = body_pos_src[:, 0].copy()
    root_quat = body_quat_src[:, 0, :][:, [3, 0, 1, 2]]  # xyzw → wxyz

    # ---- 2. 配置空间重采样 ----
    root_pos = resample(root_pos, src_fps, dst_fps)
    root_quat = nlerp_quat(resample(root_quat, src_fps, dst_fps))
    joint_pos = resample(joint_pos, src_fps, dst_fps)

    # ---- 3. body 位姿：优先 MuJoCo FK（骨长恒等），否则透传插值后的世界系数据 ----
    xml = find_q1_xml()
    if xml is not None:
        body_pos_w, body_quat_w = forward_kinematics(xml, root_pos, root_quat, joint_pos)
        method = f"MuJoCo FK（{Path(xml).name}）"
    else:
        print("[WARN] 未找到 mujoco/Q1 模型，退化为透传插值后的世界系 body 位姿"
              "（骨长会有毫米级弦切误差）。设置 Q1_XML 可启用 FK 路径。", file=sys.stderr)
        body_pos_w = resample(body_pos_src, src_fps, dst_fps)
        body_quat_w = nlerp_quat(resample(body_quat_src[:, :, [3, 0, 1, 2]], src_fps, dst_fps))
        method = "透传（无 FK）"

    # ---- 4. 速度：由重采样后的轨迹差分，保证与参考位置自洽 ----
    dt = 1.0 / dst_fps
    joint_vel = np.gradient(joint_pos, dt, axis=0)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0)
    body_ang_vel_w = angular_velocity(body_quat_w, dst_fps)

    # ---- 5. 贴地抬升 + root x/y 重锚定 ----
    # 抬升：GMR 的 bvh_to_robot.py 里 HEIGHT_ADJUST 是 False，倒地/爬行/撑地类
    # 动作（pelvis 降到 0.03 m 的那些）会有 body 陷到地面以下最多 0.36 m。
    # mjlab 的平地场景地面在 z=0，参考动作陷下去的话机器人既够不到也会被地面
    # 顶起来，与跟踪奖励冲突。整体平移不改变动作形状，只把最低点放到地面上
    # （这与 GMR 原本打算做的 height adjust 一致，只是移到我们这一侧做）。
    # 常量平移不影响速度。
    lift = 0.0
    if ground == "lift":
        z_min = float(body_pos_w[..., 2].min())
        lift = -z_min
        body_pos_w[..., 2] += lift
    # x/y 重锚定：pelvis 首帧平移到原点。依据是 mjlab 的 MotionCommand 以
    # ``anchor_body_name = "pelvis"`` 的 ``body_pos_w[:, 0]`` 作为 reset 时
    # 机器人的根位置（commands.py:562），官方 q1_getUp.npz 的 pelvis 也从原点起步。
    if anchor:
        body_pos_w[..., :2] -= body_pos_w[0, 0, :2]

    # ---- 6. 组装输出 ----
    out = {
        "fps": np.array([dst_fps], dtype=np.float64),
        "joint_pos": joint_pos.astype(np.float32),
        "joint_vel": joint_vel.astype(np.float32),
        "body_pos_w": body_pos_w.astype(np.float32),
        "body_quat_w": body_quat_w.astype(np.float32),
        "body_lin_vel_w": body_lin_vel_w.astype(np.float32),
        "body_ang_vel_w": body_ang_vel_w.astype(np.float32),
        "joint_names": np.array(joint_names),
        "body_names": np.array(body_names),
    }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_path, **out)

    summary = {
        "src": str(src_path),
        "dst": str(dst_path),
        "src_fps": src_fps,
        "dst_fps": dst_fps,
        "frames_out": int(joint_pos.shape[0]),
        "joints": len(joint_names),
        "bodies": len(body_names),
        "method": method,
        "anchored": anchor,
        "lift_m": round(lift, 4),
    }

    if verify:
        problems = verify_npz(dst_path)
        summary["verify"] = "OK" if not problems else problems
    return summary


# ---------- 校验（完整版在 verify_npz.py，这里是轻量内联） ----------

def verify_npz(path: Path) -> list[str]:
    """结构 + 骨长校验；完整检查请用 scripts/verify_npz.py。"""
    problems: list[str] = []
    d = np.load(path, allow_pickle=True)
    required = {"fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                "body_lin_vel_w", "body_ang_vel_w"}
    if required - set(d.keys()):
        problems.append(f"缺字段: {sorted(required - set(d.keys()))}")
        return problems

    jp, bp, bq = d["joint_pos"], d["body_pos_w"], d["body_quat_w"]
    if jp.ndim != 2 or jp.shape[1] != 22:
        problems.append(f"joint_pos 形状异常: {jp.shape}，期望 (T,22)")
    if bq.ndim != 3 or bq.shape[2] != 4:
        problems.append(f"body_quat_w 应为 (T,26,4)，实际 {bq.shape}")
    if not (np.all(np.isfinite(jp)) and np.all(np.isfinite(bp))):
        problems.append("存在 NaN/Inf")
    norms = np.linalg.norm(bq, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        problems.append(f"四元数未归一化（{norms.min():.4f}~{norms.max():.4f}）")

    # 骨长恒定：刚性骨架的任一父子连杆间距必须恒定。这一条能抓住
    # "FK 语义错误"这类结构校验查不出来的问题。
    if "body_names" in d:
        names = [str(x) for x in d["body_names"].tolist()]
        for child, parent in (("head_link", "torso_link"), ("left_knee_link", "left_hip_yaw_link")):
            if child in names and parent in names:
                L = np.linalg.norm(bp[:, names.index(child)] - bp[:, names.index(parent)], axis=-1)
                if L.max() - L.min() > 5e-3:
                    problems.append(
                        f"骨长 {parent}→{child} 不恒定（{L.min():.3f}~{L.max():.3f} m），FK 可能损坏")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description="GMR npz → mjlab npz 转换（配置空间重采样 + MuJoCo FK）")
    parser.add_argument("input", type=Path, help="GMR 重定向输出的 .npz")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出路径（默认同名 _mjlab.npz）")
    parser.add_argument("--fps", type=float, default=MJLAB_FPS, help="目标帧率（mjlab 基准 50）")
    parser.add_argument("--verify", action="store_true", help="转换后校验")
    parser.add_argument("--no-anchor", dest="anchor", action="store_false",
                        help="不把 pelvis 首帧 x/y 平移到原点")
    parser.add_argument("--ground", choices=("lift", "none"), default="lift",
                        help="lift=把最低点抬到地面 z=0（默认）；none=保持 GMR 原始高度")
    args = parser.parse_args()

    dst = args.output or args.input.with_name(args.input.stem + "_mjlab.npz")
    summary = convert(args.input, dst, args.fps, args.verify, args.anchor, args.ground)
    print(f"[OK] {summary['src']} -> {summary['dst']}")
    print(f"     {summary['src_fps']}fps → {summary['dst_fps']}fps, "
          f"{summary['frames_out']} 帧, {summary['joints']} 关节, {summary['bodies']} body")
    print(f"     body 位姿来源: {summary['method']}, "
          f"锚定={'是' if summary['anchored'] else '否'}, 贴地抬升 {summary['lift_m']} m")
    if "verify" in summary:
        if summary["verify"] == "OK":
            print("     校验: OK")
        else:
            print("     校验发现问题:")
            for p in summary["verify"]:
                print(f"       - {p}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
