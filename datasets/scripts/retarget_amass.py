#!/usr/bin/env python3
"""AMASS npz → GMR IK 重定向 → GMR pkl（与 bvh_to_robot_dataset.py 同格式）。

链路：AMASS npz（SMPL-H 参数）→ SMPL FK → GMR bone 帧 → GMR IK → pkl
前两步在 `amass_to_gmr.py`，第三步复用 GMR 的 `GeneralMotionRetargeting`。

为什么单独一个脚本而不是改 bvh_to_robot_dataset.py
--------------------------------------------------
那个脚本从 BVH 读帧，AMASS 是参数格式，入口不同；但重定向循环、NaN 检查、
pkl 落盘格式完全一样，所以这里复用同样的逻辑，只换帧来源。

用法：
    python3 retarget_amass.py <amass_npz目录> <输出pkl目录> [--limit N] [--jobs 1]
单进程跑（并行由外层 shell 管），带断点续跑（产物已存在则跳过）。
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/workspace/q1-ascend/upstream/GMR")

from amass_to_gmr import SmplModel, ROT_M, mat_to_quat, quat_mul_wxyz  # noqa: E402
from amass_to_gmr import SMPL_JOINTS, TO_GMR, FOOT_MOD  # noqa: E402

SMPL_DIR = Path(os.environ.get("SMPL_DIR", "/workspace/q1-ascend/data/smpl_models"))
_MODEL_CACHE: dict[str, SmplModel] = {}


def model_for(gender: str) -> SmplModel:
    key = "f" if gender.startswith("f") else "m"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = SmplModel(SMPL_DIR / f"smpl_{'female' if key == 'f' else 'male'}.npz")
    return _MODEL_CACHE[key]


def amass_frames(src: Path) -> tuple[list[dict], float]:
    """AMASS npz → GMR 帧序列（逻辑与 amass_to_gmr.convert 一致，不落中间盘）。"""
    md = np.load(src, allow_pickle=True)
    poses = np.asarray(md["poses"], dtype=np.float64)
    trans = np.asarray(md["trans"], dtype=np.float64)
    T = poses.shape[0]
    if T < 4:
        raise ValueError(f"帧数过少（{T}）")
    betas = np.asarray(md["betas"], dtype=np.float64) if "betas" in md else np.zeros(10)
    gender = str(np.asarray(md["gender"]).reshape(-1)[0]) if "gender" in md else "neutral"
    fps = float(np.asarray(md["mocap_framerate"]).reshape(-1)[0]) if "mocap_framerate" in md else 60.0
    if not (1.0 < fps < 500.0):
        fps = 60.0

    # 帧率下采样：AMASS 有 60/100/120 fps，而我们的库最终只要 50 fps。
    # 按原帧率把每一帧都喂给 IK 是白算——120 fps 的动作多算 2.4 倍。
    # 抽到 ≤ RETARGET_FPS（默认 60，仍高于目标 50，不损失信息）再算。
    step = max(1, int(np.ceil(fps / float(os.environ.get("RETARGET_FPS", "60")))))
    if step > 1:
        poses = poses[::step]
        trans = trans[::step]
        fps = fps / step
        T = poses.shape[0]
        if T < 4:
            raise ValueError(f"下采样后帧数过少（{T}）")

    m = model_for(gender)
    rot72 = poses[:, :72] if poses.shape[1] >= 72 else \
        np.concatenate([poses, np.zeros((T, 72 - poses.shape[1]))], axis=1)
    joints = m.joints_posed(betas, np.concatenate([rot72, np.zeros((T, 207 - 72))], axis=1))

    from amass_to_gmr import rotvec_to_mat
    local = rotvec_to_mat(rot72.reshape(T, 24, 3))
    glob = np.zeros((T, 24, 3, 3))
    glob[:, 0] = local[:, 0]
    for j in range(1, 24):
        p = int(m.parent[j])
        glob[:, j] = glob[:, p] @ local[:, j]
    quats = mat_to_quat(glob)
    rot_quat = mat_to_quat(ROT_M[None])[0]

    frames = []
    for t in range(T):
        res: dict[str, list] = {}
        for j, name in enumerate(SMPL_JOINTS):
            g = TO_GMR.get(name)
            if g is None:
                continue
            res[g] = [joints[t, j] @ ROT_M.T,
                      quat_mul_wxyz(rot_quat[None], quats[t, j][None])[0]]
        for mod, (foot, toe) in FOOT_MOD.items():
            res[mod] = [res[foot][0], res[toe][1]]
        frames.append(res)
    return frames, fps


def retarget_one(src: Path, dst: Path) -> dict:
    import mujoco as mj
    from general_motion_retargeting import GeneralMotionRetargeting as GMR
    from general_motion_retargeting.kinematics_model import KinematicsModel

    frames, fps = amass_frames(src)
    retarget = GMR(src_human="bvh_lafan1", tgt_robot="q1", actual_human_height=1.8)
    model = mj.MjModel.from_xml_path(retarget.xml_file)

    qpos_list = []
    for t, smplx_data in enumerate(frames):
        try:
            qpos_list.append(retarget.retarget(smplx_data).copy())
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"帧 {t} 重定向失败: {e}") from e
    qpos_list = np.array(qpos_list)

    device = os.environ.get("GMR_DEVICE", "cpu")
    km = KinematicsModel(retarget.xml_file, device=device)
    root_pos = qpos_list[:, :3]
    root_rot = qpos_list[:, 3:7].copy()
    root_rot[:, [0, 1, 2, 3]] = root_rot[:, [1, 2, 3, 0]]      # wxyz → xyzw
    dof_pos = qpos_list[:, 7:]
    n = root_pos.shape[0]

    ident_pos = torch_zeros((n, 3), device)
    ident_rot = torch_zeros((n, 4), device)
    ident_rot[:, -1] = 1.0
    local_body_pos, _ = km.forward_kinematics(
        ident_pos, ident_rot,
        torch_from(dof_pos, device))
    body_names = km.body_names

    motion = {
        "root_pos": root_pos, "root_rot": root_rot, "dof_pos": dof_pos,
        "local_body_pos": local_body_pos.detach().cpu().numpy(),
        "fps": fps, "link_body_list": body_names,
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(motion, f)
    return {"frames": n, "fps": fps}


def torch_zeros(shape, device):
    import torch
    return torch.zeros(shape, device=device)


def torch_from(a, device):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=torch.float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default=None,
                    help="输出文件名主干（默认从路径推）。并行驱动传入 "
                         "<DATASET>__<stem>，避免临时目录是平的时丢掉来源")
    args = ap.parse_args()

    files = sorted(args.src.rglob("*.npz"))
    if not files:
        raise SystemExit(f"{args.src} 下没有 npz")
    args.dst_dir.mkdir(parents=True, exist_ok=True)

    ok = fail = skip = 0
    t0 = time.time()
    for i, f in enumerate(files):
        if args.limit and ok >= args.limit:
            break
        # 带数据集前缀：不同数据集有同名动作（CMU/KIT/BMLmovi 全有 walk 类）。
        # 并行驱动把文件拷进扁平临时目录，路径里没有数据集信息，所以用 --name 传入
        if args.name:
            dst = args.dst_dir / f"{args.name}.pkl"
        else:
            parts = f.relative_to(args.src).parts
            tag = parts[0] if len(parts) > 1 else "misc"
            dst = args.dst_dir / f"{tag}__{f.stem}.pkl"
        if dst.exists():
            skip += 1
            continue
        try:
            info = retarget_one(f, dst)
            ok += 1
            print(f"[ok] {f.name} {info}", flush=True)
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"[FAIL] {f.name}: {e}", flush=True)
    print(f"=== 完成 ok={ok} fail={fail} skip={skip}，耗时 {time.time()-t0:.0f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
