#!/usr/bin/env python3
"""把 GMR 重定向输出的 npz 转成 mjlab tracking 任务可直接加载的 npz。

GMR（scripts/bvh_to_robot.py --save_as_npz）输出的字段，以及它们的真实语义
（2026-11-03 用 MuJoCo FK 逐 body 实测校准，误差 1e-6 m）：

    dof_positions [T,22]    关节角，列序 = q1_v3.xml 的 joint 序，与 mjlab 完全一致
    dof_vel       [T,22]    关节角速度（GMR 用 torch.gradient 差分）
    body_positions[T,26,3]  **世界系** body 位置。GMR 的 kinematics_model 解析的
                            就是 mjlab 同一份 q1_v3.xml（逐字节相同），其 FK 结果
                            与 MuJoCo 对 (root_pos, root_rot, dof_pos) 的
                            mj_kinematics 输出一致
    body_rotations[T,26,4]  世界系 body 四元数，**xyzw**（GMR 的 torch_utils 约定
                            w 在最后一维：q_w = q[:, -1]）
    body_lin_vel_w / body_ang_vel_w [T,26,3]  世界系线/角速度，由上面两者差分得到
    root_pos [T,3]          pelvis 世界位置，但 x/y 已被 GMR 的 ROOT_ORIGIN_OFFSET
                            平移到首帧原点；**body_positions 未同步平移**，两者相差
                            一个常量（= body_positions[0,0,:2]）
    root_rot [T,4]          pelvis 四元数，**wxyz**（GMR 存盘前单独重排过，
                            与 body_rotations 的 xyzw 不一致——这是 GMR 自己的怪癖）

mjlab tracking 的 MotionLoader 只读 7 个字段（以官方 q1_getUp.npz 为基准）：
    fps、joint_pos [T,22]、joint_vel [T,22]、body_pos_w [T,26,3]、
    body_quat_w [T,26,4]、body_lin_vel_w [T,26,3]、body_ang_vel_w [T,26,3]
    （joint_names / body_names 官方文件里没有，MotionLoader 也不读；本脚本仍然写出，
     供 verify_npz.py 与 merge_motions.py 做关节限位检查用）
    body 数组的**行序必须与 mjlab 模型的 body 序一致**——MotionLoader 用
    ``robot.find_bodies(cfg.body_names)`` 得到的机器人自身下标去索引 motion 数组。

因此本脚本**不做任何运动学计算**，只做三件事：

  1. 字段改名 + 四元数 xyzw → wxyz；
  2. root x/y 重锚定：把 pelvis 首帧 x/y 平移到原点。依据是 mjlab 的
     MotionCommand 以 ``anchor_body_name = "pelvis"`` 的 ``body_pos_w[:, 0]``
     作为 reset 时机器人的根位置（commands.py:562），官方 q1_getUp.npz 的
     pelvis 也从原点附近起步；
  3. 帧率重采样（LAFAN1 BVH 30fps → mjlab 动作库 50fps）。

历史教训（值得记住，别再犯）：本脚本早期版本误以为 ``body_positions`` 是
"相对 parent 的局部坐标"，在上面又手搓了一层 FK（含按 URDF 命名推断父子关系）。
结果是 66 个动作的 body_pos_w/body_quat_w 全部损坏：torso→head 骨长从恒定的
0.26 m 变成 0.66~3.26 m 抖动，z 范围炸到 ±10 m，而当时的结构校验
（维度/NaN/限位）全部通过。真正的判据是**骨长恒定**，已补进 verify_npz.py。

用法：
    python3 gmr_npz_to_mjlab.py INPUT.npz [-o OUTPUT.npz] [--fps 50] [--verify] [--no-anchor]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

#: mjlab 官方动作库的基准帧率（q1_getUp.npz / q1_lie.npz 实测）
MJLAB_FPS = 50.0

#: 常见标称帧率，用于把 GMR 实测帧率（如 30.0003）吸附到标称值
NOMINAL_FPS = (24.0, 25.0, 30.0, 50.0, 60.0, 100.0, 120.0)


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


def convert(
    src_path: Path,
    dst_path: Path,
    dst_fps: float = MJLAB_FPS,
    verify: bool = False,
    anchor: bool = True,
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
    key_vel = pick("dof_vel", "joint_vel")
    key_bpos = pick("body_positions", "body_pos_w")
    key_bquat = pick("body_rotations", "body_quat_w")
    if "fps" not in src:
        raise ValueError(f"{src_path.name} 缺字段 ['fps']")

    src_fps = nominal_fps(float(src["fps"]))
    joint_pos = np.asarray(src[key_pos], dtype=np.float64)             # [T,22]
    joint_vel = np.asarray(src[key_vel], dtype=np.float64)             # [T,22]
    body_pos_w = np.asarray(src[key_bpos], dtype=np.float64)           # [T,26,3] 世界系
    body_quat_w = np.asarray(src[key_bquat], dtype=np.float64)         # [T,26,4] xyzw
    body_lin_vel_w = np.asarray(src["body_lin_vel_w"], dtype=np.float64)
    body_ang_vel_w = np.asarray(src["body_ang_vel_w"], dtype=np.float64)

    joint_names = [str(x) for x in np.asarray(src["dof_names"]).tolist()]
    body_names = [str(x) for x in np.asarray(src["body_names"]).tolist()]

    T = joint_pos.shape[0]
    if T < 2:
        raise ValueError(f"帧数过少（{T}），无法转换")

    # ---- 1. 四元数 xyzw → wxyz（mjlab/MuJoCo 约定） ----
    body_quat_w = body_quat_w[:, :, [3, 0, 1, 2]]

    # ---- 2. root x/y 重锚定：pelvis 首帧平移到原点 ----
    # 常量平移不改变任何相对运动，也不改变速度；只是让动作从原点起步，
    # 与官方动作库、与 MotionCommand 的 anchor 语义一致。
    if anchor:
        body_pos_w[..., :2] -= body_pos_w[0, 0, :2]

    # ---- 3. 帧率重采样（四元数插值后重归一化） ----
    joint_pos = resample(joint_pos, src_fps, dst_fps)
    joint_vel = resample(joint_vel, src_fps, dst_fps)
    body_pos_w = resample(body_pos_w, src_fps, dst_fps)
    body_quat_w = nlerp_quat(resample(body_quat_w, src_fps, dst_fps))
    body_lin_vel_w = resample(body_lin_vel_w, src_fps, dst_fps)
    body_ang_vel_w = resample(body_ang_vel_w, src_fps, dst_fps)

    # ---- 4. 组装输出 ----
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
        "anchored": anchor,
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
    parser = argparse.ArgumentParser(description="GMR npz → mjlab npz 转换（透传，不做 FK）")
    parser.add_argument("input", type=Path, help="GMR 重定向输出的 .npz")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出路径（默认同名 _mjlab.npz）")
    parser.add_argument("--fps", type=float, default=MJLAB_FPS, help="目标帧率（mjlab 基准 50）")
    parser.add_argument("--verify", action="store_true", help="转换后校验")
    parser.add_argument("--no-anchor", dest="anchor", action="store_false",
                        help="不把 pelvis 首帧 x/y 平移到原点")
    args = parser.parse_args()

    dst = args.output or args.input.with_name(args.input.stem + "_mjlab.npz")
    summary = convert(args.input, dst, args.fps, args.verify, args.anchor)
    print(f"[OK] {summary['src']} -> {summary['dst']}")
    print(f"     {summary['src_fps']}fps → {summary['dst_fps']}fps, "
          f"{summary['frames_out']} 帧, {summary['joints']} 关节, {summary['bodies']} body, "
          f"锚定={'是' if summary['anchored'] else '否'}")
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
