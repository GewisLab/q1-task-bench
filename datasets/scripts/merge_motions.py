#!/usr/bin/env python3
"""把多个 Q1 动作 npz 合并成一个 mjlab tracking 可用的训练文件。

背景：官方 mjlab 的 ``MotionCommandCfg.motion_file`` 只接受**单个** npz
（见 primebot_rl_mjlab/src/tasks/tracking/mdp/commands.py 的 MotionLoader），
一次只能跟踪一段参考动作。要扩充动作库（LAFAN1 77 个动作），必须合并。

设计：
  - 保留每个动作的帧序列，按顺序拼接成一段长轨迹；
  - 额外写 ``motion_ids`` 与 ``motion_boundaries`` 两个字段，记录每个动作
    的起止帧，供下游按动作采样/统计（不破坏官方 MotionLoader 的读取——
    它只读 joint_pos/joint_vel/body_pos_w/body_quat_w/body_lin_vel_w/body_ang_vel_w）；
  - 拼接处做 0.3s 线性过渡，避免关节角跳变导致训练初期物理爆炸；
  - 全部动作的 fps 归一化到目标帧率（默认 50，与官方动作库一致）。

用法：
    python3 merge_motions.py OUT.npz IN1.npz IN2.npz [...]
    python3 merge_motions.py OUT.npz --dir /path/to/mjlab_npz_dir [--fps 50] [--verify]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# 骨长表与关节限位表以 verify_npz.py 为唯一来源（它直接取自 q1_v3.xml），
# 避免两份手写表不一致——早期 merge_motions 自己那份限位表就和 MJCF 对不上。
from verify_npz import BONE_LENGTHS, JOINT_LIMITS, NUM_BODIES, NUM_JOINTS  # noqa: E402

REQUIRED_FIELDS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
#: 拼接过渡时长（秒）：在两个动作之间插值，避免位姿跳变
TRANSITION_S = 0.3
#: 名称字段：不参与数值运算，但要透传到合并产物，否则合并文件无法做骨长/限位校验
NAME_FIELDS = ("joint_names", "body_names")


def load_one(path: Path, target_fps: float | None) -> dict:
    """读取单个动作 npz 并做基础校验。"""
    d = np.load(path, allow_pickle=True)
    missing = [k for k in REQUIRED_FIELDS if k not in d]
    if missing:
        raise ValueError(f"{path.name} 缺字段: {missing}")

    out = {k: np.asarray(d[k], dtype=np.float32) for k in REQUIRED_FIELDS}
    fps = float(d["fps"][0]) if "fps" in d else 30.0

    if target_fps is not None and abs(fps - target_fps) > 1e-6:
        # 帧率归一化：线性重采样（四元数在调用方插值后归一化）
        factor = target_fps / fps
        n_new = max(2, int(round(out["joint_pos"].shape[0] * factor)))
        idx = np.linspace(0, out["joint_pos"].shape[0] - 1, n_new)
        resampled = {}
        for k in REQUIRED_FIELDS:
            arr = out[k]
            flat = arr.reshape(arr.shape[0], -1)
            new_flat = np.stack([np.interp(idx, np.arange(len(flat)), flat[:, c]) for c in range(flat.shape[1])], axis=1)
            resampled[k] = new_flat.reshape((n_new,) + arr.shape[1:]).astype(np.float32)
        out = resampled
        fps = target_fps

    out["fps"] = np.array([fps], dtype=np.float64)
    for key in NAME_FIELDS:
        if key in d:
            out[key] = [str(x) for x in d[key].tolist()]
    return out


def blend(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """两段轨迹之间做 n 帧过渡（位置线性、四元数 nlerp）。"""
    if n <= 0:
        return a
    # 取 a 的尾部和 b 的头部，长度均为 n
    tail = a[-n:]
    head = b[:n]
    w = np.linspace(0.0, 1.0, n, dtype=np.float32).reshape((n,) + (1,) * (tail.ndim - 1))
    if tail.shape[-1] == 4:  # 四元数：nlerp
        # 保证同号（最短路径）
        dots = np.sum(tail * head, axis=-1, keepdims=True)
        head = np.where(dots < 0, -head, head)
        q = tail * (1 - w) + head * w
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        return q.astype(np.float32)
    return (tail * (1 - w) + head * w).astype(np.float32)


def merge(paths: list[Path], out_path: Path, target_fps: float | None = 50.0,
          transition_s: float = TRANSITION_S, verify: bool = False) -> dict:
    """合并多个动作，返回汇总。"""
    if not paths:
        raise ValueError("没有输入文件")

    clips = []
    for p in paths:
        clips.append((p.stem, load_one(p, target_fps)))

    fps = float(clips[0][1]["fps"][0])
    for name, clip in clips:
        if abs(float(clip["fps"][0]) - fps) > 1e-6:
            raise ValueError(f"{name} 帧率不一致，请先用 --fps 归一化")

    n_trans = max(1, int(round(transition_s * fps)))

    # ---- 拼接（含过渡段） ----
    # 结构：clip0[:-n] + trans(clip0尾, clip1头) + clip1[n:-n] + trans(...) + clipN[n:]
    # 这样每个动作的完整姿态都被保留，只有接缝处做插值。
    segments: list[dict] = []
    boundaries: list[tuple[str, int, int]] = []

    for i, (name, clip) in enumerate(clips):
        if i == 0:
            segments.append(dict(clip))
            continue
        prev = segments[-1]
        # 过渡段：prev 尾部 + clip 头部
        trans = {k: blend(prev[k][-n_trans:], clip[k][:n_trans], n_trans) for k in REQUIRED_FIELDS}
        # 裁掉 prev 尾部与 clip 头部（被过渡段取代）
        trimmed_prev = {k: prev[k][:-n_trans] for k in REQUIRED_FIELDS}
        trimmed_clip = {k: clip[k][n_trans:] for k in REQUIRED_FIELDS}
        segments[-1] = trimmed_prev
        segments.append(trans)
        segments.append(trimmed_clip)

    # 逐段拼接，并记录每个动作的起止帧（含其后的过渡段）
    merged: dict[str, list[np.ndarray]] = {k: [] for k in REQUIRED_FIELDS}
    cursor = 0
    seg_idx = 0
    for i, (name, clip) in enumerate(clips):
        start = cursor
        if i == 0:
            seg = segments[0]
            for k in REQUIRED_FIELDS:
                merged[k].append(seg[k])
            cursor += seg["joint_pos"].shape[0]
            seg_idx = 1
        else:
            # 过渡段 + 本动作主体
            trans_seg = segments[seg_idx]
            body_seg = segments[seg_idx + 1]
            for k in REQUIRED_FIELDS:
                merged[k].append(trans_seg[k])
                merged[k].append(body_seg[k])
            cursor += trans_seg["joint_pos"].shape[0] + body_seg["joint_pos"].shape[0]
            seg_idx += 2
        boundaries.append((name, start, cursor))

    # 名称表一致性：所有输入的关节/body 名字与顺序必须相同，否则拼接出来的文件
    # 按名字做的校验（骨长、限位）会张冠李戴。官方 q1_getUp.npz 没有名称字段，
    # 那种输入只能跳过校验（与 verify_npz.py 的行为一致）。
    for key in NAME_FIELDS:
        seen = {tuple(clip[key]) for _, clip in clips if key in clip}
        if len(seen) > 1:
            raise ValueError(f"各动作的 {key} 不一致，无法安全合并（共 {len(seen)} 种）")

    out = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in merged.items()}
    out["fps"] = np.array([fps], dtype=np.float64)
    out["motion_names"] = np.array([b[0] for b in boundaries])
    out["motion_boundaries"] = np.array([[b[1], b[2]] for b in boundaries], dtype=np.int64)
    for key in NAME_FIELDS:
        if any(key in clip for _, clip in clips):
            out[key] = np.array(next(clip[key] for _, clip in clips if key in clip))
    # 过渡时长也写进文件：合并产物的过渡段是两个姿势的线性混合、本来就不刚性，
    # 校验器（verify_npz.py）据此把过渡段排除在骨长/限位检查之外。
    out["transition_s"] = np.array([transition_s], dtype=np.float64)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)

    summary = {
        "out": str(out_path),
        "num_motions": len(clips),
        "total_frames": int(out["joint_pos"].shape[0]),
        "fps": fps,
        "duration_s": round(out["joint_pos"].shape[0] / fps, 2),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "motions": [{"name": n, "frames": e - s} for n, s, e in boundaries],
    }

    if verify:
        problems = verify_merged(out_path, transition_s)
        summary["verify"] = "OK" if not problems else problems
    return summary


def verify_merged(path: Path, transition_s: float = TRANSITION_S) -> list[str]:
    """校验合并产物：字段、形状、NaN、四元数、关节限位、骨长、过渡平滑度。

    骨长与限位只在**每个动作自己的帧段**上检查：拼接处的过渡段是两个姿势的
    线性混合，本来就不刚性（这是 merge 的设计，用平滑换取不跳变），
    按 motion_boundaries 排除掉。官方 q1_getUp.npz 这类没有名称字段的输入，
    骨长检查自动跳过。
    """
    problems: list[str] = []
    d = np.load(path, allow_pickle=True)
    for k in REQUIRED_FIELDS:
        if k not in d:
            problems.append(f"缺字段 {k}")
    if problems:
        return problems

    jp = d["joint_pos"]
    bp = d["body_pos_w"]
    bq = d["body_quat_w"]
    if jp.ndim != 2 or jp.shape[1] != NUM_JOINTS:
        problems.append(f"joint_pos 形状 {jp.shape}，期望 (T,{NUM_JOINTS})")
    if bp.ndim != 3 or bp.shape[1] != NUM_BODIES or bp.shape[2] != 3:
        problems.append(f"body_pos_w 形状 {bp.shape}，期望 (T,{NUM_BODIES},3)")
    if not (np.all(np.isfinite(jp)) and np.all(np.isfinite(bp))):
        problems.append("joint_pos/body_pos_w 含 NaN/Inf")
    norms = np.linalg.norm(bq, axis=-1)
    if not np.allclose(norms, 1.0, atol=2e-3):
        problems.append(f"四元数未归一化（{norms.min():.3f}~{norms.max():.3f}）")

    fps = float(d["fps"][0]) if "fps" in d else 50.0
    n_trans = max(1, int(round(transition_s * fps)))

    # 每个动作自己的帧段（去掉首尾过渡段）
    interior: list[tuple[int, int]] = []
    if "motion_boundaries" in d:
        for start, end in d["motion_boundaries"].tolist():
            lo = start + (n_trans if start > 0 else 0)
            interior.append((lo, end))
    else:
        interior = [(0, len(jp))]

    # 关节限位 + 骨长（只在 interior 上）
    if "joint_names" in d:
        names = [str(x) for x in d["joint_names"].tolist()]
        for j, name in enumerate(names):
            if name not in JOINT_LIMITS:
                continue
            lo, hi = JOINT_LIMITS[name]
            for s, e in interior:
                col = jp[s:e, j]
                if col.min() < lo - 0.25 or col.max() > hi + 0.25:
                    problems.append(
                        f"关节 {name} 超限 [{col.min():.3f},{col.max():.3f}]，"
                        f"URDF 范围 [{lo},{hi}]（帧段 {s}:{e}）")
                    break

    if "body_names" in d:
        body_names = [str(x) for x in d["body_names"].tolist()]
        idx = {n: i for i, n in enumerate(body_names)}
        worst = 0.0
        for (parent, child), nominal in BONE_LENGTHS.items():
            if parent not in idx or child not in idx:
                continue
            for s, e in interior:
                L = np.linalg.norm(bp[s:e, idx[child]] - bp[s:e, idx[parent]], axis=-1)
                worst = max(worst, float(L.max() - L.min()))
                if worst > 0.005:
                    problems.append(
                        f"骨长 {parent}→{child} 不恒定（波动 {worst * 1000:.1f} mm，"
                        f"帧段 {s}:{e}）——拼接或重定向有问题")
                    break
            if worst > 0.005:
                break

    # 过渡平滑度：相邻帧关节角跳变不应超过 0.5 rad（50fps 下约 25rad/s）
    dj = np.abs(np.diff(jp, axis=0))
    max_jump = float(dj.max())
    if max_jump > 0.5:
        bad = int((dj.max(axis=1) > 0.5).sum())
        problems.append(f"有 {bad} 处关节跳变 > 0.5rad（最大 {max_jump:.2f}），检查过渡段")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="合并多个 Q1 动作为 mjlab 训练文件")
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="*", type=Path, help="输入 npz（多个）")
    parser.add_argument("--dir", type=Path, default=None, help="或指定目录（取其中所有 .npz）")
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--transition", type=float, default=TRANSITION_S, help="过渡时长（秒）")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    inputs = list(args.inputs)
    if args.dir:
        inputs.extend(sorted(args.dir.glob("*.npz")))
    if not inputs:
        parser.error("需要输入文件或 --dir")
    for p in inputs:
        if not p.is_file():
            print(f"[ERROR] 不存在: {p}", file=sys.stderr)
            return 2

    summary = merge(inputs, args.output, args.fps, args.transition, args.verify)
    print(f"[OK] 合并 {summary['num_motions']} 个动作 → {summary['out']}")
    print(f"     {summary['total_frames']} 帧 @ {summary['fps']}fps"
          f"（{summary['duration_s']}s），{summary['size_mb']} MB")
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
