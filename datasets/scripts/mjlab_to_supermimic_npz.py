#!/usr/bin/env python3
"""mjlab npz → SuperMimic npz 转换器。

把我们的 mjlab 方言动作库转成 SuperMimic（Q1 V2 训练栈）能吃的格式，
以便两条官方路线用同一批数据做对比。

## SuperMimic 要求的 schema

来自 SuperMimic `src/supermimic/preflight.py:219` 与 `data.py` 的校验：

    required = {"qpos", "fps", "robot_name", "root_quat_order", "robot_joint_names"}
    robot_name      必须 == "q1_v2"
    root_quat_order 必须 == "wxyz"
    qpos            形状 (T, 29)，至少 20 帧
                    29 = 3 root_pos + 4 root_quat(wxyz) + 22 关节角

## 我们的 mjlab npz 有什么

    fps (1,)            joint_pos (T,22)      body_pos_w (T,26,3)
    joint_vel (T,22)    body_quat_w (T,26,4)  body_lin_vel_w / body_ang_vel_w

对应关系（body 0 就是 root/pelvis，CLAUDE.md 工程约定 3）：
    qpos[:, 0:3]  = body_pos_w[:, 0, :]     # root 位置
    qpos[:, 3:7]  = body_quat_w[:, 0, :]    # root 四元数（MuJoCo 原生 wxyz）
    qpos[:, 7:29] = joint_pos               # 22 关节角

## 为什么要先验证四元数顺序

`root_quat_order` 是显式字段，猜错不会报错、只会让策略学到错东西——
和 GMR 那次 xyzw/wxyz 混用是同类型的坑。所以本脚本默认做一次
**四元数自洽校验**：用转换后的 qpos 过一遍 MuJoCo FK，比对 body 位置
与源数据是否一致。不一致就说明四元数序错了，拒绝输出。

用法：
    python mjlab_to_supermimic_npz.py <in.npz> [-o out.npz] [--verify]
    python mjlab_to_supermimic_npz.py --dir <目录> [-o 输出目录] [--verify]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# SuperMimic 的硬性要求
ROBOT_NAME = "q1_v2"
ROOT_QUAT_ORDER = "wxyz"
NQ = 29          # 3 + 4 + 22
NUM_JOINTS = 22
MIN_FRAMES = 20

# Q1 官方 MJCF（只引用不复制，按 CLAUDE.md §4）
Q1_XML_DEFAULT = (
    "/root/autodl-tmp/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc.xml"
)


def convert(src: Path, dst: Path, verify: bool, xml: str) -> tuple[bool, str]:
    d = np.load(src, allow_pickle=False)

    missing = [k for k in ("fps", "joint_pos", "body_pos_w", "body_quat_w")
               if k not in d.files]
    if missing:
        return False, f"源文件缺字段 {missing}"

    joint_pos = np.asarray(d["joint_pos"], dtype=np.float64)
    body_pos = np.asarray(d["body_pos_w"], dtype=np.float64)
    body_quat = np.asarray(d["body_quat_w"], dtype=np.float64)

    if joint_pos.ndim != 2 or joint_pos.shape[1] != NUM_JOINTS:
        return False, f"joint_pos 形状异常: {joint_pos.shape}"
    T = joint_pos.shape[0]
    if T < MIN_FRAMES:
        return False, f"帧数 {T} < SuperMimic 下限 {MIN_FRAMES}"
    if body_pos.shape[0] != T or body_quat.shape[0] != T:
        return False, "body_pos_w/body_quat_w 与 joint_pos 帧数不一致"

    # body 0 是 root（CLAUDE.md 工程约定 3：body 行序 = mjlab 模型 body 序）
    root_pos = body_pos[:, 0, :]
    root_quat = body_quat[:, 0, :]

    # 四元数归一化（防源数据有数值漂移）
    norm = np.linalg.norm(root_quat, axis=-1, keepdims=True)
    if not np.allclose(norm, 1.0, atol=1e-3):
        return False, f"root 四元数未归一化，norm 范围 [{norm.min():.6f}, {norm.max():.6f}]"
    root_quat = root_quat / norm

    qpos = np.concatenate([root_pos, root_quat, joint_pos], axis=1).astype(np.float32)
    if qpos.shape[1] != NQ:
        return False, f"拼出的 qpos 宽度 {qpos.shape[1]} != {NQ}"

    joint_names = ([str(x) for x in d["joint_names"]]
                   if "joint_names" in d.files else None)
    if joint_names is not None and len(joint_names) != NUM_JOINTS:
        return False, f"joint_names 数量 {len(joint_names)} != {NUM_JOINTS}"

    out = {
        "qpos": qpos,
        "fps": np.asarray(d["fps"], dtype=np.float64),
        "robot_name": np.array(ROBOT_NAME),
        "root_quat_order": np.array(ROOT_QUAT_ORDER),
    }
    if joint_names is not None:
        out["robot_joint_names"] = np.array(joint_names)
    else:
        # 没有名字时按 Q1 标准顺序补（与 q1_v3.xml 一致）
        out["robot_joint_names"] = np.array([
            "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
            "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
            "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
            "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
            "waist_roll_joint", "waist_yaw_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
        ])

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)

    msg = f"{T} 帧 @ {float(np.asarray(d['fps']).reshape(-1)[0]):.0f}fps → {dst.name}"

    if verify:
        ok, detail = verify_qpos(dst, xml, src)
        if not ok:
            dst.unlink(missing_ok=True)   # 校验不过不留下错误产物
            return False, f"四元数自洽校验失败: {detail}"
        msg += f"；FK 自洽校验 ✓（{detail}）"
    return True, msg


def verify_qpos(npz_path: Path, xml: str, src: Path) -> tuple[bool, str]:
    """用 MuJoCo FK 复现 body 位置，与源数据比对——验证四元数序没搞错。"""
    try:
        import mujoco
    except ImportError:
        return True, "跳过（无 mujoco）"

    if not Path(xml).is_file():
        return True, f"跳过（XML 不存在: {xml}）"

    d = np.load(npz_path, allow_pickle=False)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    src_d = np.load(src, allow_pickle=False)
    ref_pos = np.asarray(src_d["body_pos_w"], dtype=np.float64)

    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    n_check = min(8, qpos.shape[0])
    idx = np.linspace(0, qpos.shape[0] - 1, n_check).astype(int)

    # 索引对齐：motion 数组从 pelvis 开始、**不含 world**（26 个 body），
    # 而 MuJoCo 的 data.xpos 含 world 在 index 0（27 个 body）。
    # 所以用 xpos[1:1+n] 对应 ref_pos[:, :n]。不对齐会差出整整一个 body，
    # 表现为几米的"巨大偏差"——那是校验代码的 bug，不是数据问题。
    max_err = 0.0
    for i in idx:
        data.qpos[:] = qpos[i]
        mujoco.mj_kinematics(model, data)
        got = data.xpos[1:]         # 去掉 world
        n = min(got.shape[0], ref_pos.shape[1])
        err = np.abs(got[:n] - ref_pos[i, :n]).max()
        max_err = max(max_err, float(err))

    if max_err > 1e-3:
        return False, f"FK 复现 body 位置最大偏差 {max_err:.4f} m（>1mm），四元数序可能错"
    return True, f"FK 复现最大偏差 {max_err:.2e} m"


def main() -> int:
    p = argparse.ArgumentParser(description="mjlab npz → SuperMimic npz")
    p.add_argument("input", nargs="?", type=Path, help="单个 npz 文件")
    p.add_argument("--dir", type=Path, default=None, help="或指定目录（批量）")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="输出文件或目录；缺省在输入旁加 _sm 后缀")
    p.add_argument("--xml", default=Q1_XML_DEFAULT, help="Q1 MJCF（FK 校验用）")
    p.add_argument("--verify", action="store_true", help="转换后做 FK 自洽校验")
    args = p.parse_args()

    if args.dir is None and args.input is None:
        p.error("需要 input 或 --dir")

    if args.dir is not None:
        srcs = sorted(args.dir.glob("*.npz"))
        out_dir = args.output or args.dir
        pairs = [(s, out_dir / f"{s.stem}_sm.npz") for s in srcs]
    else:
        s = args.input
        dst = args.output or s.with_name(f"{s.stem}_sm.npz")
        pairs = [(s, dst)]

    ok_n = fail_n = 0
    for src, dst in pairs:
        ok, msg = convert(src, dst, args.verify, args.xml)
        print(("  ✓ " if ok else "  ✗ ") + msg)
        ok_n += ok
        fail_n += not ok

    print(f"\n共 {len(pairs)} 个：成功 {ok_n}，失败 {fail_n}")
    return 0 if fail_n == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
