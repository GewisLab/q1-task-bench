#!/usr/bin/env python3
"""把 GMR 重定向输出转成 mjlab tracking 任务所需的 npz 格式。

GMR（bvh_to_robot.py --save_as_npz）输出：
    dof_positions [T,22]、body_positions [T,26,3]、body_rotations [T,26,4]、
    root_pos [T,3]、root_rot [T,4]、joint_vel [T,22]、body_lin_vel_w [T,26,3]...

mjlab tracking 任务（primebot_rl_mjlab/src/tasks/tracking/mdp）需要的格式
（以官方 q1_getUp.npz 为基准）：
    fps、joint_pos [T,22]、joint_vel [T,22]、
    body_pos_w [T,26,3]、body_quat_w [T,26,4]、
    body_lin_vel_w [T,26,3]、body_ang_vel_w [T,26,3]

关键差异（这是转换脚本存在的理由，不是简单改字段名）：
  1. GMR 的 body_positions 是**局部坐标系**（相对 parent），mjlab 要世界系；
  2. GMR 的 root_pos/root_rot 单独存放，mjlab 要求 root 融合进 body_*_w；
  3. GMR 的 joint_vel 是 float32 且为有限差分，mjlab 基准为 float32（保持一致）；
  4. mjlab 的 body 顺序与 URDF 定义一致（pelvis 在前），需按 joint_names 对齐；
  5. 帧率：GMR 用 BVH 原生 fps（30），mjlab 官方动作库为 50fps —— 需重采样。

用法：
    python3 gmr_npz_to_mjlab.py INPUT.npz [-o OUTPUT.npz] [--fps 50] [--verify]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# mjlab 官方动作库的基准帧率（q1_getUp.npz / q1_lie.npz 实测）
MJLAB_FPS = 50.0


def resample(traj: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """按时间线性重采样轨迹（保持首末端点）。

    支持任意形状 [T, ...]：把 [T, ...] 展平成 [T, K] 逐列插值后再还原。
    对角度/位置轨迹线性插值；四元数需调用方在插值后做 nlerp 归一化。
    """
    if abs(src_fps - dst_fps) < 1e-6:
        return traj
    t_src = np.arange(len(traj)) / src_fps
    duration = t_src[-1]
    n_dst = max(2, int(round(duration * dst_fps)) + 1)
    t_dst = np.linspace(0.0, duration, n_dst)

    orig_shape = traj.shape
    flat = traj.reshape(orig_shape[0], -1)  # [T, K]
    out = np.empty((n_dst, flat.shape[1]), dtype=traj.dtype)
    for k in range(flat.shape[1]):
        out[:, k] = np.interp(t_dst, t_src, flat[:, k])
    return out.reshape((n_dst,) + orig_shape[1:])


def nlerp_quat(q: np.ndarray) -> np.ndarray:
    """归一化线性插值后的四元数（假设调用方已完成插值）。"""
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return q / norms


def convert(src_path: Path, dst_path: Path, dst_fps: float = MJLAB_FPS, verify: bool = False) -> dict:
    """执行转换，返回汇总信息。"""
    src = np.load(src_path, allow_pickle=True)

    # ---- 字段提取（GMR 命名 → mjlab 命名） ----
    src_fps = float(src["fps"]) if "fps" in src else 30.0
    joint_pos = np.asarray(src["dof_positions"], dtype=np.float64)   # [T,22]
    joint_vel = np.asarray(src["joint_vel"], dtype=np.float64)       # [T,22]
    body_pos = np.asarray(src["body_positions"], dtype=np.float64)   # [T,26,3] 局部系
    body_quat = np.asarray(src["body_rotations"], dtype=np.float64)  # [T,26,4]
    root_pos = np.asarray(src["root_pos"], dtype=np.float64)         # [T,3]
    root_quat = np.asarray(src["root_rot"], dtype=np.float64)        # [T,4]

    joint_names = [str(x) for x in np.asarray(src["dof_names"]).tolist()]
    body_names = [str(x) for x in np.asarray(src["body_names"]).tolist()]

    T = joint_pos.shape[0]
    if T < 2:
        raise ValueError(f"帧数过少（{T}），无法转换")

    # ---- 1. 局部系 → 世界系（前向运动学累乘） ----
    # mjlab 的 body_pos_w 是根（pelvis）为第 0 个 body 的世界坐标；
    # GMR 的 root_pos/root_rot 即 pelvis 的世界位姿。
    # 对子 body：world = parent_world ⊕ local
    # ⚠️ 必须按拓扑序累乘：GMR 的 body 列表顺序不保证 parent 索引 < child
    #    （如 waist_roll_link 在 torso_link 之前），直接按索引算会用未初始化的父位姿。
    body_pos_w = np.zeros_like(body_pos)
    body_quat_w = np.zeros_like(body_quat)
    body_pos_w[:, 0] = root_pos
    body_quat_w[:, 0] = root_quat
    parent_of = _infer_parents(body_names)
    order = _topological_order(parent_of)  # 保证父先于子
    for t in range(T):
        for b in order:
            if b == 0:
                continue
            p = parent_of[b]
            if p < 0:
                # 无父节点：直接挂根
                body_pos_w[t, b] = body_pos_w[t, 0] + body_pos[t, b]
                body_quat_w[t, b] = body_quat[t, b]
                continue
            body_pos_w[t, b] = body_pos_w[t, p] + _quat_rotate(body_quat_w[t, p], body_pos[t, b])
            body_quat_w[t, b] = _quat_mul(body_quat_w[t, p], body_quat[t, b])

    # ---- 2. 速度：body_lin_vel_w / body_ang_vel_w ----
    # GMR 已提供世界系速度（若有直接用）；否则由位置差分算
    if "body_lin_vel_w" in src:
        body_lin_vel_w = np.asarray(src["body_lin_vel_w"], dtype=np.float64)
        body_ang_vel_w = np.asarray(src["body_ang_vel_w"], dtype=np.float64)
    else:
        dt = 1.0 / src_fps
        body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0)
        body_ang_vel_w = np.zeros_like(body_pos_w)
        # 角速度由四元数差分（so3 log）近似
        for t in range(1, T):
            dq = _quat_mul(body_quat_w[t], _quat_conj(body_quat_w[t - 1]))
            body_ang_vel_w[t] = _quat_to_rotvec(dq) / dt
        body_ang_vel_w[0] = body_ang_vel_w[1] if T > 1 else 0.0

    # ---- 3. 重采样到 mjlab 帧率 ----
    joint_pos = resample(joint_pos, src_fps, dst_fps)
    joint_vel = resample(joint_vel, src_fps, dst_fps)
    body_pos_w = resample(body_pos_w, src_fps, dst_fps)
    body_quat_w = resample(body_quat_w, src_fps, dst_fps)
    body_lin_vel_w = resample(body_lin_vel_w, src_fps, dst_fps)
    body_ang_vel_w = resample(body_ang_vel_w, src_fps, dst_fps)
    body_quat_w = nlerp_quat(body_quat_w)

    # ---- 4. 组装输出（mjlab 字段名与官方一致） ----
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
    }

    if verify:
        problems = verify_npz(dst_path)
        summary["verify"] = "OK" if not problems else problems
    return summary


# ---------- 四元数工具（w-last，与 GMR/mjlab 一致） ----------

def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用四元数旋转向量（w-last）。"""
    qv = np.array([0.0, v[0], v[1], v[2]])
    return _quat_mul(_quat_mul(q, qv), _quat_conj(q))[1:]


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """四元数 → 旋转向量（轴角，w-last）。"""
    q = q / max(np.linalg.norm(q), 1e-12)
    w = np.clip(q[0], -1.0, 1.0)
    angle = 2.0 * np.arccos(abs(w))
    if angle < 1e-8:
        return np.zeros(3)
    s = np.sqrt(1 - w * w)
    if s < 1e-8:
        return np.zeros(3)
    axis = q[1:] / s
    return axis * angle * np.sign(w if w != 0 else 1.0)


def _topological_order(parents: list[int]) -> list[int]:
    """返回拓扑序（父在子之前）。pelvis（index 0）与无父节点排最前。"""
    n = len(parents)
    order: list[int] = []
    visited = [False] * n

    def visit(node: int) -> None:
        if visited[node]:
            return
        visited[node] = True
        p = parents[node]
        if node != 0 and p >= 0:
            visit(p)
        order.append(node)

    for i in range(n):
        visit(i)
    return order


def _infer_parents(body_names: list[str]) -> list[int]:
    """按 Q1 URDF 的连杆命名推断父子关系。

    命名规律（来自 primebot-q1-urdf/urdf/q1_v3.urdf）：
      pelvis → torso_link → (waist_roll_link) → 四肢各链
      left/right_hip_* → knee → ankle_*
      left/right_shoulder_* → elbow → wrist_yaw
      head_link 挂 torso_link
    无法识别时返回 -1（调用方按挂根处理）。
    """
    parents = [-1] * len(body_names)
    idx = {n: i for i, n in enumerate(body_names)}

    def setp(child: str, parent: str) -> None:
        if child in idx and parent in idx:
            parents[idx[child]] = idx[parent]

    # 躯干链
    setp("torso_link", "pelvis")
    setp("waist_roll_link", "torso_link")
    setp("waist_yaw_link", "waist_roll_link")
    setp("head_link", "torso_link")
    # 腿（hip → knee → ankle）
    for side in ("left", "right"):
        setp(f"{side}_hip_pitch_link", "pelvis")
        setp(f"{side}_hip_roll_link", f"{side}_hip_pitch_link")
        setp(f"{side}_hip_yaw_link", f"{side}_hip_roll_link")
        setp(f"{side}_knee_link", f"{side}_hip_yaw_link")
        setp(f"{side}_ankle_pitch_link", f"{side}_knee_link")
        setp(f"{side}_ankle_roll_link", f"{side}_ankle_pitch_link")
        # 臂（shoulder → elbow → wrist）
        setp(f"{side}_shoulder_pitch_link", "torso_link")
        setp(f"{side}_shoulder_roll_link", f"{side}_shoulder_pitch_link")
        setp(f"{side}_shoulder_yaw_link", f"{side}_shoulder_roll_link")
        setp(f"{side}_elbow_link", f"{side}_shoulder_yaw_link")
        setp(f"{side}_wrist_yaw_link", f"{side}_elbow_link")
    return parents


# ---------- 校验 ----------

def verify_npz(path: Path) -> list[str]:
    """校验 mjlab npz 的结构与数值健康度，返回问题列表（空 = 通过）。"""
    problems: list[str] = []
    d = np.load(path, allow_pickle=True)

    required = {
        "fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w",
    }
    missing = required - set(d.keys())
    if missing:
        problems.append(f"缺字段: {sorted(missing)}")
        return problems

    jp = d["joint_pos"]
    bq = d["body_quat_w"]
    bp = d["body_pos_w"]

    if jp.ndim != 2 or jp.shape[1] != 22:
        problems.append(f"joint_pos 形状异常: {jp.shape}，期望 (T,22)")
    if bq.ndim != 3 or bq.shape[2] != 4:
        problems.append(f"body_quat_w 应为 (T,26,4)，实际 {bq.shape}")
    if bp.ndim != 3 or bp.shape[2] != 3:
        problems.append(f"body_pos_w 应为 (T,26,3)，实际 {bp.shape}")
    if jp.shape[0] != bp.shape[0] or jp.shape[0] != bq.shape[0]:
        problems.append(f"帧数不一致: joint_pos {jp.shape[0]} vs body_pos_w {bp.shape[0]} vs body_quat_w {bq.shape[0]}")
    if not (np.all(np.isfinite(jp)) and np.all(np.isfinite(bp)) and np.all(np.isfinite(bq))):
        problems.append("存在 NaN/Inf")
    # 四元数归一化
    norms = np.linalg.norm(bq, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        problems.append(f"四元数未归一化（norm 范围 {norms.min():.4f}~{norms.max():.4f}）")
    # 关节限位（Q1 官方 URDF 的合理范围，超出说明重定向可能失真）
    limits = {
        "hip": (-3.14, 3.14), "knee": (-0.5, 2.6), "ankle": (-0.9, 0.9),
        "shoulder": (-3.14, 3.14), "elbow": (-1.6, 1.8), "waist": (-3.14, 3.14),
    }
    if "joint_names" in d:
        names = [str(x) for x in d["joint_names"].tolist()]
        for j, name in enumerate(names):
            for key, (lo, hi) in limits.items():
                if key in name:
                    col = jp[:, j]
                    if col.min() < lo - 0.35 or col.max() > hi + 0.35:
                        problems.append(f"关节 {name} 超限 [{col.min():.2f},{col.max():.2f}]（参考 {lo}~{hi}）")
                    break
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="GMR npz → mjlab npz 转换")
    parser.add_argument("input", type=Path, help="GMR 重定向输出的 .npz")
    parser.add_argument("-o", "--output", type=Path, default=None, help="输出路径（默认同名 _mjlab.npz）")
    parser.add_argument("--fps", type=float, default=MJLAB_FPS, help="目标帧率（mjlab 基准 50）")
    parser.add_argument("--verify", action="store_true", help="转换后校验")
    args = parser.parse_args()

    dst = args.output or args.input.with_name(args.input.stem + "_mjlab.npz")
    summary = convert(args.input, dst, args.fps, args.verify)
    print(f"[OK] {summary['src']} -> {summary['dst']}")
    print(f"     {summary['src_fps']}fps → {summary['dst_fps']}fps, "
          f"{summary['frames_out']} 帧, {summary['joints']} 关节, {summary['bodies']} body")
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
