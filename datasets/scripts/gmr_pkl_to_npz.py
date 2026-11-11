#!/usr/bin/env python3
"""GMR ``bvh_to_robot_dataset.py`` 的 pkl 产物 → GMR ``--save_as_npz`` 方言的 npz。

为什么需要这一层
----------------
GMR 有两条重定向出口：

1. ``scripts/bvh_to_robot.py --save-as-npz True``：直接吐 GMR 方言 npz
   （dof_positions / body_positions / body_rotations / 速度全有），
   但**需要显示与 TTY**（RobotMotionViewer + termios），无头机器跑不了。
2. ``scripts/bvh_to_robot_dataset.py``：**无头**，批量、带 NaN 检查、可断点，
   但只存 root_pos / root_rot / dof_pos / local_body_pos / fps，
   没有世界系 body 位姿，也没有速度——``gmr_npz_to_mjlab.py`` 吃不下。

本脚本把第 2 条的产物补成第 1 条的方言：用 MuJoCo FK 重建世界系 body 位姿
（模型文件就是权威），速度按中心差分补上。补完仍然交给
``gmr_npz_to_mjlab.py`` 做配置空间重采样 + FK + 贴地抬升 + 校验——
本脚本**不做**重采样，帧率原样透传，避免插值两次。

四元数约定（GMR 自己的怪癖，别混）：
    pkl 的 root_rot 是 **xyzw**；GMR npz 的 root_rot 是 **wxyz**；
    GMR npz 的 body_rotations 是 **xyzw**。本脚本按这个写。

用法：
    python3 gmr_pkl_to_npz.py in.pkl [-o out.npz] [--xml /path/q1_v3_mc.xml]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gmr_npz_to_mjlab import forward_kinematics, find_q1_xml  # noqa: E402

Q1_XML_CANDIDATES = [
    "/workspace/q1-ascend/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml",
    "/workspace/q1-ascend/upstream/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc.xml",
    "/workspace/q1-ascend/upstream/GMR/assets/q1/xml/q1_v3_mc.xml",
]


def load_pkl(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def joint_and_body_names(xml: str):
    import mujoco

    model = mujoco.MjModel.from_xml_path(xml)
    # 只取非 free 关节：q1_v3_mc.xml 的根 freejoint 也有名字（否则会被误计入 22）
    dof_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(model.njnt)
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
    ]
    body_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
        for b in range(1, model.nbody)
    ]
    return dof_names, body_names


def convert(src_path: Path, dst_path: Path, xml: str | None) -> dict:
    d = load_pkl(src_path)
    for k in ("root_pos", "root_rot", "dof_pos", "fps"):
        if k not in d:
            raise ValueError(f"{src_path.name} 缺字段 {k}（不是 bvh_to_robot_dataset.py 的产物？）")

    root_pos = np.asarray(d["root_pos"], dtype=np.float64)          # [T,3]
    root_rot_xyzw = np.asarray(d["root_rot"], dtype=np.float64)     # [T,4] xyzw
    dof_pos = np.asarray(d["dof_pos"], dtype=np.float64)            # [T,22]
    fps = float(d["fps"])
    T = dof_pos.shape[0]
    if T < 2:
        raise ValueError(f"帧数过少（{T}）")

    if xml is None:
        xml = find_q1_xml() or next((c for c in Q1_XML_CANDIDATES if Path(c).is_file()), None)
    if xml is None:
        raise FileNotFoundError("找不到 Q1 的 MJCF，无法做 FK。设置 Q1_XML。")

    dof_names, body_names = joint_and_body_names(xml)
    if len(dof_names) != dof_pos.shape[1]:
        raise ValueError(
            f"关节数不一致：pkl 的 dof_pos 是 {dof_pos.shape[1]} 维，"
            f"模型 {Path(xml).name} 有 {len(dof_names)} 个命名关节")

    # xyzw → wxyz（MuJoCo / 下游统一用 wxyz）
    root_quat_wxyz = root_rot_xyzw[:, [3, 0, 1, 2]]

    body_pos_w, body_quat_w = forward_kinematics(xml, root_pos, root_quat_wxyz, dof_pos)
    n_body = body_pos_w.shape[1]
    if n_body != len(body_names):
        raise ValueError(f"body 数不一致：FK 得 {n_body}，模型名 {len(body_names)}")

    # 速度：位置一阶中心差分；姿态按 so3 中心差分（与 GMR 的 _so3_derivative 同法）
    body_lin_vel_w = np.gradient(body_pos_w, axis=0) * fps
    quat_prev = np.roll(body_quat_w, 1, axis=0)
    quat_next = np.roll(body_quat_w, -1, axis=0)
    dq = quat_next * np.sign(np.sum(quat_next * quat_prev, axis=-1, keepdims=True)) - quat_prev
    body_ang_vel_w = 2.0 * _quat_apply_vec(dq) * fps / 2.0  # 近似角速度（rad/s）

    out = {
        "fps": np.array(fps),
        "dof_positions": dof_pos,
        "body_positions": body_pos_w,                                    # 世界系
        "body_rotations": body_quat_w[:, :, [1, 2, 3, 0]],               # wxyz → xyzw
        "root_pos": root_pos,
        "root_rot": root_quat_wxyz,                                      # wxyz
        "body_lin_vel_w": body_lin_vel_w,
        "body_ang_vel_w": body_ang_vel_w,
        "local_body_pos": np.asarray(d.get("local_body_pos", body_pos_w)),
        "dof_names": np.array(dof_names),
        "body_names": np.array(body_names),
    }
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst_path, **out)
    return {"frames": T, "fps": fps, "bodies": n_body, "joints": dof_pos.shape[1],
            "xml": Path(xml).name}


def _quat_apply_vec(q: np.ndarray) -> np.ndarray:
    """四元数向量部（w,x,y,z 的 x,y,z）——用于构造近似角速度。"""
    return q[..., 1:]


def main() -> int:
    ap = argparse.ArgumentParser(description="GMR pkl → GMR npz 方言")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--xml", default=None, help="Q1 的 MJCF（默认按约定查找）")
    args = ap.parse_args()

    out = args.output or args.input.with_suffix(".npz")
    info = convert(args.input, out, args.xml)
    print(f"[ok] {args.input.name} → {out.name}: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
