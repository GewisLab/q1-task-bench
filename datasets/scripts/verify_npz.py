#!/usr/bin/env python3
"""校验 mjlab tracking npz 的结构、数值与运动学自洽性。

这是 q1-task-bench「先写校验器再写转换器」约定的落地文件。它要抓的不只是
"文件能不能打开"，而是**转换器语义错误**——2026-11-03 那次事故里，
gmr_npz_to_mjlab.py 误把 GMR 的世界系 body 位置当局部坐标又叠了一层 FK，
66 个动作的 body_pos_w 全部损坏（骨长从恒定 0.26 m 抖到 0.66~3.26 m），
而当时的维度/NaN/限位校验全绿。真正能抓住它的是下面第 7 条：**骨长恒定**。

检查项：
  1. 必需字段齐全（MotionLoader 只读 7 个）
  2. 形状正确：joint_pos [T,22]、body_* [T,26,3|4]
  3. fps 合理（25~60）且所有字段帧数一致
  4. 无 NaN/Inf
  5. 四元数单位模长
  6. 关节角在 Q1 URDF 限位内（含容差）
  7. **骨长恒定且等于 MJCF 标称值**（刚性骨架，抓 FK 错误）
  8. 帧间连续性（无瞬移）
  9. pelvis 首帧在原点附近（mjlab 的 anchor 约定）
 10. 不穿透地面（最低点不低于 -0.15 m）
 11. 可选：用 MuJoCo 从 joint_pos + pelvis 位姿重算 FK，与 body_pos_w 对比（黄金标准）

用法：
    python3 verify_npz.py FILE.npz [FILE2.npz ...]
    python3 verify_npz.py --dir /path/to/mjlab_npz [--fk] [--limit-tol 0.25]

退出码：0 = 全部通过；1 = 存在问题；2 = 用法/文件错误。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

#: MotionLoader 实际读取的字段
REQUIRED_FIELDS = (
    "fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
    "body_lin_vel_w", "body_ang_vel_w",
)

#: Q1 本体基准
NUM_JOINTS = 22
NUM_BODIES = 26

#: 父子连杆标称间距（米）。取自 primebot_rl_mjlab 的 q1_v3.xml：
#: world 系下父子 body 原点的距离恒等于 |body_pos[child]|，与关节角无关，
#: 因此可以直接拿来当标称骨长。改模型时同步更新此表。
BONE_LENGTHS = {
    ("pelvis", "left_hip_pitch_link"): 0.0710,
    ("left_hip_pitch_link", "left_hip_roll_link"): 0.0502,
    ("left_hip_roll_link", "left_hip_yaw_link"): 0.0583,
    ("left_hip_yaw_link", "left_knee_link"): 0.1080,
    ("left_knee_link", "left_ankle_pitch_link"): 0.1707,
    ("left_ankle_pitch_link", "left_ankle_roll_link"): 0.0212,
    ("pelvis", "right_hip_pitch_link"): 0.0710,
    ("right_hip_pitch_link", "right_hip_roll_link"): 0.0502,
    ("right_hip_roll_link", "right_hip_yaw_link"): 0.0583,
    ("right_hip_yaw_link", "right_knee_link"): 0.1080,
    ("right_knee_link", "right_ankle_pitch_link"): 0.1707,
    ("right_ankle_pitch_link", "right_ankle_roll_link"): 0.0212,
    ("pelvis", "waist_roll_link"): 0.0895,
    ("waist_roll_link", "torso_link"): 0.0410,
    ("torso_link", "left_shoulder_pitch_link"): 0.1951,
    ("left_shoulder_pitch_link", "left_shoulder_roll_link"): 0.0358,
    ("left_shoulder_roll_link", "left_shoulder_yaw_link"): 0.0736,
    ("left_shoulder_yaw_link", "left_elbow_link"): 0.0713,
    ("left_elbow_link", "left_wrist_yaw_link"): 0.1270,
    ("torso_link", "right_shoulder_pitch_link"): 0.1951,
    ("right_shoulder_pitch_link", "right_shoulder_roll_link"): 0.0358,
    ("right_shoulder_roll_link", "right_shoulder_yaw_link"): 0.0736,
    ("right_shoulder_yaw_link", "right_elbow_link"): 0.0713,
    ("right_elbow_link", "right_wrist_yaw_link"): 0.1270,
    ("torso_link", "head_link"): 0.2625,
}

#: 关节限位（弧度），取自 q1_v3.xml 的 jnt_range。左右肩是不对称的，别写反。
JOINT_LIMITS = {
    "left_hip_pitch_joint": (-2.95, 1.47), "left_hip_roll_joint": (-0.60, 1.47),
    "left_hip_yaw_joint": (-1.47, 1.47), "left_knee_joint": (0.10, 2.34),
    "left_ankle_pitch_joint": (-0.70, 0.38), "left_ankle_roll_joint": (-0.30, 0.30),
    "right_hip_pitch_joint": (-2.95, 1.47), "right_hip_roll_joint": (-1.47, 0.60),
    "right_hip_yaw_joint": (-1.47, 1.47), "right_knee_joint": (0.10, 2.34),
    "right_ankle_pitch_joint": (-0.70, 0.38), "right_ankle_roll_joint": (-0.30, 0.30),
    "waist_roll_joint": (-0.22, 0.22), "waist_yaw_joint": (-1.47, 1.47),
    "left_shoulder_pitch_joint": (-3.04, 1.47), "left_shoulder_roll_joint": (0.00, 1.54),
    "left_shoulder_yaw_joint": (-1.47, 1.47), "left_elbow_joint": (-0.80, 1.57),
    "right_shoulder_pitch_joint": (-3.04, 1.47), "right_shoulder_roll_joint": (-1.54, 0.00),
    "right_shoulder_yaw_joint": (-1.47, 1.47), "right_elbow_joint": (-0.80, 1.57),
}

#: 骨长刚性容差（米）：插值带来的抖动在亚毫米级，超过它说明 FK 有问题
BONE_RIGID_TOL = 0.002
#: 骨长与标称值的偏差容差（米）：抓"骨架装错/尺度不对"
BONE_NOMINAL_TOL = 0.005
#: 帧间关节跳变阈值（弧度/帧，50fps）
JUMP_TOL = 0.5


def _interior_frames(d: np.lib.npyio.NpzFile, total: int) -> list[tuple[int, int]]:
    """返回"每个动作自己的"帧段；非合并文件就是整个文件。

    合并文件（有 motion_boundaries）要把拼接处的过渡段排除：那是两个姿势的线性
    混合，骨长不刚性、关节可能略微越限，都是设计如此而非缺陷。
    """
    if "motion_boundaries" not in d:
        return [(0, total)]
    trans = (float(np.asarray(d["transition_s"]).reshape(-1)[0])
             if "transition_s" in d else 0.3)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0]) if "fps" in d else 50.0
    n_trans = max(1, int(round(trans * fps)))
    spans: list[tuple[int, int]] = []
    for start, end in d["motion_boundaries"].tolist():
        lo = start + (n_trans if start > 0 else 0)
        if end - lo > 1:
            spans.append((lo, end))
    return spans or [(0, total)]


def verify(path: Path, limit_tol: float = 0.25, fk: bool = False,
            ground_tol: float = 0.10) -> tuple[list[str], list[str]]:
    """校验单个文件，返回 (problems, notes)。problems 非空即不通过。"""
    problems: list[str] = []
    notes: list[str] = []

    try:
        d = np.load(path, allow_pickle=True)
    except Exception as exc:  # noqa: BLE001
        return [f"无法读取: {exc}"], []

    # ---- 1. 字段 ----
    missing = [k for k in REQUIRED_FIELDS if k not in d]
    if missing:
        problems.append(f"缺字段: {missing}")
        return problems, notes

    jp = d["joint_pos"]
    bp = d["body_pos_w"]
    bq = d["body_quat_w"]
    blv = d["body_lin_vel_w"]
    bav = d["body_ang_vel_w"]
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])

    # ---- 2. 形状 ----
    if jp.ndim != 2 or jp.shape[1] != NUM_JOINTS:
        problems.append(f"joint_pos 形状 {jp.shape}，期望 (T,{NUM_JOINTS})")
    for name, arr, last in (("body_pos_w", bp, 3), ("body_quat_w", bq, 4),
                            ("body_lin_vel_w", blv, 3), ("body_ang_vel_w", bav, 3)):
        if arr.ndim != 3 or arr.shape[1] != NUM_BODIES or arr.shape[2] != last:
            problems.append(f"{name} 形状 {arr.shape}，期望 (T,{NUM_BODIES},{last})")
    if problems:
        return problems, notes

    T = jp.shape[0]
    if T < 20:
        problems.append(f"帧数过少（{T}），不足以作为训练动作")
    for name, arr in (("joint_vel", d["joint_vel"]), ("body_pos_w", bp), ("body_quat_w", bq)):
        if arr.shape[0] != T:
            problems.append(f"帧数不一致: joint_pos {T} vs {name} {arr.shape[0]}")

    # ---- 3. fps ----
    if not (25.0 <= fps <= 60.0):
        problems.append(f"fps 异常: {fps}（mjlab 动作库为 50）")

    # ---- 4. NaN/Inf ----
    for name, arr in (("joint_pos", jp), ("joint_vel", d["joint_vel"]), ("body_pos_w", bp),
                      ("body_quat_w", bq), ("body_lin_vel_w", blv), ("body_ang_vel_w", bav)):
        if not np.all(np.isfinite(arr)):
            problems.append(f"{name} 含 NaN/Inf")

    # ---- 5. 四元数模长 ----
    norms = np.linalg.norm(bq, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        problems.append(f"四元数未归一化（norm {norms.min():.4f}~{norms.max():.4f}）")

    # ---- 合并产物的过渡段 ----
    # merge_motions.py 在动作拼接处插入一段线性过渡（默认 0.3s），那是两个姿势的
    # 混合、本来就不刚性，骨长/限位检查会误报。它把 transition_s 与
    # motion_boundaries 写进了文件，据此把过渡段排除在严格检查之外。
    interior = _interior_frames(d, T)

    # ---- 6. 关节限位 ----
    # 合并产物的过渡段是两个姿势的线性混合，可能略微越过限位，只查各动作自己的帧段。
    if "joint_names" in d:
        names = [str(x) for x in d["joint_names"].tolist()]
        for j, name in enumerate(names):
            if name not in JOINT_LIMITS:
                notes.append(f"关节 {name} 不在限位表中，跳过")
                continue
            lo, hi = JOINT_LIMITS[name]
            for s, e in interior:
                col = jp[s:e, j]
                if col.min() < lo - limit_tol or col.max() > hi + limit_tol:
                    problems.append(
                        f"关节 {name} 超限 [{col.min():.3f},{col.max():.3f}]，"
                        f"URDF 范围 [{lo},{hi}]（帧段 {s}:{e}，容差 {limit_tol}）")
                    break

    # ---- 7. 骨长：恒定 + 等于标称值（抓 FK 语义错误） ----
    if "body_names" in d:
        body_names = [str(x) for x in d["body_names"].tolist()]
        idx = {n: i for i, n in enumerate(body_names)}
        worst_dev, worst_pair = 0.0, ""
        worst_err, worst_err_pair = 0.0, ""
        for (parent, child), nominal in BONE_LENGTHS.items():
            if parent not in idx or child not in idx:
                continue
            for s, e in interior:
                L = np.linalg.norm(bp[s:e, idx[child]] - bp[s:e, idx[parent]], axis=-1)
                dev = float(L.max() - L.min())
                err = abs(float(L.mean()) - nominal)
                if dev > worst_dev:
                    worst_dev, worst_pair = dev, f"{parent}→{child}"
                if err > worst_err:
                    worst_err, worst_err_pair = err, f"{parent}→{child}"
        if worst_dev > BONE_RIGID_TOL:
            problems.append(
                f"骨长不恒定：{worst_pair} 波动 {worst_dev * 1000:.1f} mm"
                f"（容差 {BONE_RIGID_TOL * 1000:.0f} mm）——FK 或帧系可能损坏")
        if worst_err > BONE_NOMINAL_TOL:
            problems.append(
                f"骨长偏离 MJCF 标称值：{worst_err_pair} 偏差 {worst_err * 1000:.1f} mm"
                f"（容差 {BONE_NOMINAL_TOL * 1000:.0f} mm）——骨架装错或尺度不对")
        notes.append(f"骨长检查 {len(BONE_LENGTHS)} 对：最大波动 {worst_dev * 1000:.3f} mm，"
                     f"最大标称偏差 {worst_err * 1000:.3f} mm")
    else:
        notes.append("无 body_names，跳过骨长检查（官方 npz 即如此）")

    # ---- 8. 帧间连续性 ----
    dj = np.abs(np.diff(jp, axis=0))
    max_jump = float(dj.max()) if T > 1 else 0.0
    if max_jump > JUMP_TOL:
        n_bad = int((dj.max(axis=1) > JUMP_TOL).sum())
        problems.append(f"{n_bad} 处关节跳变 > {JUMP_TOL} rad/帧（最大 {max_jump:.3f}）")

    # ---- 9. pelvis 锚定 ----
    pelvis_xy = np.linalg.norm(bp[0, 0, :2])
    if pelvis_xy > 0.1:
        problems.append(f"pelvis 首帧不在原点附近（|xy| = {pelvis_xy:.3f} m），"
                        f"mjlab 以 pelvis 为 anchor，reset 会偏离原点")

    # ---- 10. 地面 ----
    # 容差 0.10 m：官方 q1_getUp.npz 自身就有 -0.084 m 穿透（躺着起身，官方资产如此，
    # 训练照常工作），所以不能一刀切要求 0；而本仓库转换器会把最低点抬到 0，
    # 未抬升的文件会落在 -0.17~-0.36 m，仍能被抓住。
    z_min = float(bp[..., 2].min())
    if z_min < -ground_tol:
        problems.append(f"最低点 z = {z_min:.3f} m，穿透地面超过 {ground_tol} m"
                        f"（本仓库转换产物应已抬升到 0）")
    elif z_min > 0.05:
        problems.append(f"最低点 z = {z_min:.3f} m，悬空未贴地（正常动作最低点应在 0 附近）")
    notes.append(f"pelvis 首帧 z = {bp[0, 0, 2]:.3f} m，全体最低点 z = {z_min:.3f} m")

    # ---- 11. 可选：MuJoCo FK 黄金标准 ----
    if fk:
        problems.extend(_fk_check(d, jp, bp, bq))

    return problems, notes


def _fk_check(d: np.lib.npyio.NpzFile, jp: np.ndarray, bp: np.ndarray, bq: np.ndarray) -> list[str]:
    """用 MuJoCo 从 joint_pos + pelvis 位姿重算全部 body 位姿，与文件内容对比。"""
    try:
        import mujoco  # noqa: PLC0415
    except ImportError:
        return ["--fk 需要 mujoco（当前环境未安装），已跳过"]
    xml = os_environ_q1_xml()
    if xml is None:
        return ["--fk 需要 Q1_XML 指向 q1_v3.xml，已跳过"]
    try:
        model = mujoco.MjModel.from_xml_path(xml)
    except Exception as exc:  # noqa: BLE001
        return [f"MuJoCo 加载 Q1_XML 失败: {exc}"]

    data = mujoco.MjData(model)
    n = min(len(jp), 50)
    pos_err = quat_err = 0.0
    for t in range(n):
        data.qpos[:3] = bp[t, 0]
        data.qpos[3:7] = bq[t, 0]
        data.qpos[7:] = jp[t]
        mujoco.mj_kinematics(model, data)
        pos_err = max(pos_err, float(np.abs(data.xpos[1:] - bp[t]).max()))
        quat_err = max(quat_err, float(np.abs(data.xquat[1:] - bq[t]).max()))
    if pos_err > 1e-3:
        return [f"MuJoCo FK 复现失败：body 位置最大偏差 {pos_err * 1000:.2f} mm——"
                f"body_pos_w 与 joint_pos/pelvis 位姿不自洽"]
    return []


def os_environ_q1_xml() -> str | None:
    """按 CLAUDE.md 的约定从 Q1_XML 环境变量取模型路径（官方资产只引用不分发）。"""
    import os  # noqa: PLC0415

    for key in ("Q1_XML", "Q1_MJCF"):
        val = os.environ.get(key)
        if val and Path(val).is_file():
            return val
    for cand in (
        "/root/autodl-tmp/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3.xml",
        "/root/autodl-tmp/repos/GMR/assets/q1/xml/q1_v3.xml",
    ):
        if Path(cand).is_file():
            return cand
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 mjlab tracking npz（结构 + 运动学自洽）")
    parser.add_argument("files", nargs="*", type=Path, help="待校验的 npz")
    parser.add_argument("--dir", type=Path, default=None, help="校验目录下全部 .npz")
    parser.add_argument("--limit-tol", type=float, default=0.25, help="关节限位容差（弧度）")
    parser.add_argument("--fk", action="store_true", help="额外做 MuJoCo FK 复现校验（需 Q1_XML）")
    parser.add_argument("--ground-tol", type=float, default=0.10,
                        help="允许的地面穿透深度（米）；官方 getUp 资产为 0.084")
    parser.add_argument("--quiet", action="store_true", help="只输出有问题的文件")
    args = parser.parse_args()

    files = list(args.files)
    if args.dir:
        files.extend(sorted(args.dir.glob("*.npz")))
    if not files:
        parser.error("需要指定文件或 --dir")

    n_fail = 0
    for f in files:
        if not f.is_file():
            print(f"[ERROR] 不存在: {f}", file=sys.stderr)
            n_fail += 1
            continue
        problems, notes = verify(f, args.limit_tol, args.fk, args.ground_tol)
        if problems:
            n_fail += 1
            print(f"[FAIL] {f.name}")
            for p in problems:
                print(f"    - {p}")
        elif not args.quiet:
            print(f"[ OK ] {f.name}")
            for note in notes:
                print(f"    · {note}")

    print()
    print(f"共 {len(files)} 个文件，{len(files) - n_fail} 通过，{n_fail} 失败")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
