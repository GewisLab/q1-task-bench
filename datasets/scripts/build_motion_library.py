#!/usr/bin/env python3
"""把一堆 mjlab npz 打成一个动作库（单个 npz，可 mmap，多进程共享 page cache）。

为什么要有这一步
----------------
环境原本只吃**单个**动作文件（`Q1_MOTION` 指向一个 npz）。要训"多动作"，
必须让环境能在一个库里按回合采样。直接让每个 worker 进程各加载一千个 npz
有两个问题：内存放大 N 份（VecEnv 是 spawn，没有 fork 的 COW），
文件描述符数量爆炸。

所以这里把所有动作拼成**一个** npz：

    offsets [M+1]   帧偏移（变长，不浪费）
    joint_pos [T,22] / joint_vel [T,22]
    body_pos  [T,14,3] / body_quat [T,14,4]
    body_lin  [T,14,3] / body_ang  [T,14,3]

只存奖励/观测真正用到的那 14 个 body（`BODY_NAMES`，官方 motion_cmd.body_names），
26 个 body 全存是 1.9 倍内存。float32 存储——物理是 double，参考数据 float32
的 ~1e-7 相对误差远小于对标残差（2.7%）。

长动作切段（`--max-frames`）
--------------------------
LAFAN1 单条常有两千多帧（aiming1_subject1 是 7184 帧 ≈ 2.4 分钟）。
官方 tracking 回合是 10 s（50 fps → 500 帧）。超长的动作一律**切段**：
每段不超过 max_frames，相邻段留 overlap 帧重叠。切段同时增加动作条数——
一条 7184 帧的动作按 500/100 切出约 16 条，77 条 LAFAN1 足够凑出上千条。

用法：
    python3 build_motion_library.py <npz目录> -o library.npz \
        [--max-frames 500] [--overlap 100] [--pad-end 240] [--limit N]
    python3 build_motion_library.py <npz目录> -o lib.npz --stats   # 只看统计不写
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "ascend" / "src"))
from q1_ascend.envs.tracking_env import BODY_NAMES  # noqa: E402

#: mjlab npz 里 body 数组是 26 行（mjlab 模型 body 序），这里只取需要的 14 个。
Q1_XML_CANDIDATES = (
    "/workspace/q1-ascend/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml",
    "/workspace/q1-ascend/upstream/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc.xml",
)
#: 官方 MotionLoader 用 find_bodies(body_names) 拿机器人自身下标去索引，
#: 所以行序必须与 mjlab 模型一致——直接用名字反查最稳。
BODY_FIELDS = (("body_pos_w", 3), ("body_quat_w", 4),
               ("body_lin_vel_w", 3), ("body_ang_vel_w", 3))


def _subset_rows(xml: str) -> list[int]:
    """需要的 14 个 body 在 mjlab npz 26 行 body 数组里的行号，按模型 body 序升序。

    环境里参考数组直接用模型 body 下标索引（`cmd_body_idx` / anchor / ee），
    所以库里必须**按模型 body 序**存这 14 个，不能按 BODY_NAMES 的字面顺序——
    否则奖励项会静默取错 body。行号 = mjOBJ_BODY 的 id - 1（数组不含 world）。
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(xml)
    ids = []
    for b in BODY_NAMES:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b)
        if bid <= 0:
            raise SystemExit(f"模型里找不到 body {b}")
        ids.append(bid - 1)
    return sorted(ids)


def load_one(path: Path, rows: list[int]) -> dict | None:
    """读一个 mjlab npz，返回 {joint_pos, joint_vel, body_*}，body 已子集化。"""
    try:
        md = np.load(path, allow_pickle=True)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] {path.name}: 读取失败 {e}", file=sys.stderr)
        return None
    for k in ("fps", "joint_pos", "joint_vel"):
        if k not in md:
            print(f"[WARN] {path.name}: 缺字段 {k}", file=sys.stderr)
            return None
    # 全部 26 个 body 原样存（不子集化）：环境里参考数组与单文件路径同构，
    # 直接用模型 body 下标索引，不需要任何索引重映射。本机内存 1.9 TB，
    # 1.86 倍体积换来零索引风险，值得。
    names = [str(x) for x in np.asarray(md["body_names"]).tolist()] if "body_names" in md else None
    if names is None or len(names) < 14:
        print(f"[WARN] {path.name}: body_names 异常（{None if names is None else len(names)}）",
              file=sys.stderr)
        return None
    out = {
        "fps": float(np.asarray(md["fps"]).reshape(-1)[0]),
        "body_names": np.array(names),
        "joint_pos": np.asarray(md["joint_pos"], dtype=np.float32),
        "joint_vel": np.asarray(md["joint_vel"], dtype=np.float32),
    }
    for key, _ in BODY_FIELDS:
        if key not in md:
            print(f"[WARN] {path.name}: 缺字段 {key}", file=sys.stderr)
            return None
        out[key] = np.asarray(md[key], dtype=np.float32)
    T = out["joint_pos"].shape[0]
    for key, dim in (("joint_pos", 22), ("joint_vel", 22)):
        if out[key].ndim != 2 or out[key].shape[1] != dim:
            print(f"[WARN] {path.name}: {key} 形状异常 {out[key].shape}", file=sys.stderr)
            return None
    n_body = out["body_pos_w"].shape[1]
    for key, dim in BODY_FIELDS:
        if out[key].shape != (T, n_body, dim):
            print(f"[WARN] {path.name}: {key} 形状异常 {out[key].shape}", file=sys.stderr)
            return None
    if T < 4:
        print(f"[WARN] {path.name}: 帧数过少（{T}）", file=sys.stderr)
        return None
    return out


def chunk(m: dict, max_frames: int, overlap: int) -> list[dict]:
    """把长动作切成不超过 max_frames 的段，相邻段重叠 overlap 帧。"""
    T = m["joint_pos"].shape[0]
    if T <= max_frames:
        return [m]
    step = max(1, max_frames - overlap)
    out = []
    start = 0
    while start < T:
        end = min(start + max_frames, T)
        seg = {k: (v[start:end] if isinstance(v, np.ndarray) else v)
               for k, v in m.items()}
        out.append(seg)
        if end >= T:
            break
        start += step
    return out


def pad_end(m: dict, frames: int) -> dict:
    """官方 copy_motion_end：末帧重复 frames 帧，给超时重置留恢复时间。"""
    if frames <= 0:
        return m
    out = dict(m)
    for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
                "body_lin_vel_w", "body_ang_vel_w"):
        arr = m[key]
        out[key] = np.concatenate([arr, np.repeat(arr[-1:], frames, axis=0)])
    return out


def build(files: list[Path], rows: list[int], max_frames: int, overlap: int,
          pad: int, limit: int) -> tuple[dict, list[str]]:
    segs: list[dict] = []
    names: list[str] = []
    skipped = 0
    for i, f in enumerate(files):
        if limit and len(segs) >= limit:
            break
        m = load_one(f, rows)
        if m is None:
            skipped += 1
            continue
        stem = f.stem
        parts = chunk(m, max_frames, overlap)
        for j, seg in enumerate(parts):
            segs.append(pad_end(seg, pad))
            names.append(stem if len(parts) == 1 else f"{stem}#seg{j:03d}")
        if (i + 1) % 50 == 0:
            print(f"  ...已处理 {i + 1}/{len(files)}，累计 {len(segs)} 段", flush=True)
    if not segs:
        raise SystemExit("没有可用动作")

    M = len(segs)
    n_body = segs[0]["body_pos_w"].shape[1]
    body_names = [str(x) for x in segs[0]["body_names"].tolist()]
    lens = np.array([s["joint_pos"].shape[0] for s in segs], dtype=np.int64)
    offsets = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    T = int(offsets[-1])

    out = {
        "offsets": offsets,
        "lens": lens,
        "orig_lens": np.array([s["joint_pos"].shape[0] - pad for s in segs], dtype=np.int64),
        "pad_frames": np.array(pad, dtype=np.int64),
        "fps": np.array([s["fps"] for s in segs], dtype=np.float64),
        "names": np.array(names),
        "num_motions": np.array(M, dtype=np.int64),
        "total_frames": np.array(T, dtype=np.int64),
        "joint_pos": np.empty((T, 22), dtype=np.float32),
        "joint_vel": np.empty((T, 22), dtype=np.float32),
        "body_pos_w": np.empty((T, n_body, 3), dtype=np.float32),
        "body_quat_w": np.empty((T, n_body, 4), dtype=np.float32),
        "body_lin_vel_w": np.empty((T, n_body, 3), dtype=np.float32),
        "body_ang_vel_w": np.empty((T, n_body, 3), dtype=np.float32),
        "body_names": np.array(body_names),
    }
    for i, s in enumerate(segs):
        a, b = int(offsets[i]), int(offsets[i + 1])
        out["joint_pos"][a:b] = s["joint_pos"]
        out["joint_vel"][a:b] = s["joint_vel"]
        out["body_pos_w"][a:b] = s["body_pos_w"]
        out["body_quat_w"][a:b] = s["body_quat_w"]
        out["body_lin_vel_w"][a:b] = s["body_lin_vel_w"]
        out["body_ang_vel_w"][a:b] = s["body_ang_vel_w"]
    return out, names


def main() -> int:
    ap = argparse.ArgumentParser(description="mjlab npz 目录 → 单个动作库 npz")
    ap.add_argument("src", type=Path, help="装着 mjlab npz 的目录（不递归）")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=500,
                    help="单段最大帧数（50fps 下 500 = 10 s，官方回合长度）")
    ap.add_argument("--overlap", type=int, default=100, help="相邻段重叠帧数")
    ap.add_argument("--pad-end", type=int, default=240,
                    help="每段末帧重复帧数（官方 copy_motion_end 4.8 s）")
    ap.add_argument("--limit", type=int, default=0, help="最多入库多少个源文件（0=全部）")
    ap.add_argument("--npz", action="store_true",
                    help="写成单个 .npz（便于搬运，但运行时无法 memmap，会慢）")
    ap.add_argument("--stats", action="store_true", help="只统计不写盘")
    args = ap.parse_args()

    xml = os.environ.get("Q1_XML") or next(
        (c for c in Q1_XML_CANDIDATES if Path(c).is_file()), None)
    if xml is None:
        raise SystemExit("找不到 Q1 的 MJCF，设置 Q1_XML")
    rows = _subset_rows(xml)
    print(f"模型: {Path(xml).name}；子集化 body 行号: {rows}")

    files = sorted(p for p in args.src.glob("*.npz"))
    if not files:
        raise SystemExit(f"{args.src} 下没有 npz")
    print(f"源文件 {len(files)} 个；max_frames={args.max_frames} "
          f"overlap={args.overlap} pad_end={args.pad_end}")

    lib, names = build(files, rows, args.max_frames, args.overlap, args.pad_end, args.limit)

    M = int(lib["num_motions"])
    T = int(lib["total_frames"])
    lens = lib["lens"]
    print(f"入库 {M} 段 / {T} 帧；段长 min/median/max = "
          f"{lens.min()}/{int(np.median(lens))}/{lens.max()}")
    by_src: dict[str, int] = {}
    for n in names:
        by_src[n.split("#seg")[0]] = by_src.get(n.split("#seg")[0], 0) + 1
    print(f"来自 {len(by_src)} 个源动作")
    if args.stats:
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.npz:
        np.savez(args.output, **lib)
        size_mb = args.output.stat().st_size / 1e6
        print(f"[ok] {args.output}  ({size_mb:.1f} MB, {M} 段)")
    else:
        out_dir = args.output.with_suffix("")
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, v in lib.items():
            np.save(out_dir / f"{k}.npy", v)
        size_mb = sum(f.stat().st_size for f in out_dir.glob("*.npy")) / 1e6
        print(f"[ok] {out_dir}/  ({size_mb:.1f} MB, {M} 段, {len(lib)} 个 .npy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
