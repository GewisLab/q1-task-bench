#!/usr/bin/env python3
"""mjlab npz（body_* 格式）→ SuperMimic/mjlab_research 的 root_* 格式。

两份 MotionLoader 的字段约定不同
--------------------------------
- `PrimebotTech/primebot_rl_mjlab` 的 MotionLoader 读
  `joint_pos / joint_vel / body_pos_w / body_quat_w / body_lin_vel_w / body_ang_vel_w`
  （26 个 body 的世界位姿），reward 直接用 body 项
- `HybridRobotics/mjlab_research` 的 MotionLoader（SuperMimic 依赖的那份）
  读 `joint_pos / joint_vel / root_pos_w / root_quat_w / root_lin_vel_w /
  root_ang_vel_w / joint_names`，body 位姿由它自己用 FK 算

差异就在"根链路怎么给"：后者要显式的 root 六维。而根链路就是 pelvis——
mjlab 模型里 pelvis 是第一个非 world body，即 body 数组的第 0 行。
所以转换就是取第 0 行，其余字段原样透传，没有数值损失。

用法：
    python3 mjlab_npz_to_supermimic_npz.py <目录或单文件> -o <输出目录>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

#: body_* → root_* 的字段对应（全部取 pelvis，即 body 数组第 0 行）
FIELD_MAP = {
    "body_pos_w": "root_pos_w",
    "body_quat_w": "root_quat_w",
    "body_lin_vel_w": "root_lin_vel_w",
    "body_ang_vel_w": "root_ang_vel_w",
}
PASSTHROUGH = ("joint_pos", "joint_vel", "joint_names", "fps")


def convert_one(src: Path, dst: Path) -> dict:
    d = np.load(src, allow_pickle=True)
    missing = [k for k in (*FIELD_MAP, "joint_pos", "joint_vel") if k not in d]
    if missing:
        raise ValueError(f"缺字段 {missing}")
    out: dict[str, np.ndarray] = {}
    for k in PASSTHROUGH:
        if k in d:
            out[k] = np.asarray(d[k])
    for src_key, dst_key in FIELD_MAP.items():
        arr = np.asarray(d[src_key], dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] < 1:
            raise ValueError(f"{src_key} 形状异常 {arr.shape}")
        out[dst_key] = arr[:, 0, :].copy()      # pelvis = 第 0 行
    T = out["joint_pos"].shape[0]
    for k in FIELD_MAP.values():
        if out[k].shape != (T, out[k].shape[1]):
            raise ValueError(f"{k} 帧数不一致")
    if "joint_names" not in out:
        raise ValueError("缺 joint_names（MotionLoader 要校验它与机器人一致）")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)
    return {"frames": T, "joints": out["joint_pos"].shape[1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="mjlab npz 目录，或单个 npz")
    ap.add_argument("-o", "--output", type=Path, required=True)
    args = ap.parse_args()

    files = sorted(args.src.glob("*.npz")) if args.src.is_dir() else [args.src]
    if not files:
        raise SystemExit(f"{args.src} 下没有 npz")
    ok = fail = 0
    for f in files:
        try:
            info = convert_one(f, args.output / f.name)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"[FAIL] {f.name}: {e}", file=sys.stderr)
    print(f"[done] ok={ok} fail={fail} → {args.output}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
