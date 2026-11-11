#!/usr/bin/env python3
"""AMASS npz（SMPL-H 参数）→ GMR pkl 方言，供 bvh_to_robot_dataset.py 之后用。

为什么值得做这一步
------------------
LAFAN1 只有 77 个源动作（切成 2088 段）。要真正的广度，AMASS 是现成的大库：
`realdream-ai/AMASS` 开放访问，15,806 个动作文件、23 个数据集
（KIT 4232 / BioMotionLab_NTroje 3061 / CMU 2088 / BMLmovi 1887 / …）。
但它存的是 **SMPL-H 参数**（poses 156 维 + trans + betas），GMR 只吃 BVH 或
SMPL-X 模型输出，中间缺一层。

本脚本补上这一层：跑 SMPL 前向，产出与 `load_bvh_file` 完全同构的
`{bone_name: [position, quaternion]}` 帧序列，然后直接复用 GMR 的 IK。

SMPL → GMR 骨骼名映射（GMR 的 ik_configs/bvh_to_q1_lafan.json 只认这些名字）
    Hips←Pelvis(0)  Spine1←Spine1(3)
    LeftUpLeg←L_Hip(1)  RightUpLeg←R_Hip(2)
    LeftLeg←L_Knee(4)   RightLeg←R_Knee(5)
    LeftFoot←L_Ankle(7) RightFoot←R_Ankle(8)
    LeftToe←L_Foot(10)  RightToe←R_Foot(11)     # SMPL 的 L_Foot 其实是趾关节
    LeftArm←L_Shoulder(16) RightArm←R_Shoulder(17)
    LeftForeArm←L_Elbow(18) RightForeArm←R_Elbow(19)
    LeftHand←L_Wrist(20)  RightHand←R_Wrist(21)

坐标系：GMR 的 BVH 加载器对每个 bone 做了
`pos = pos_bvh @ [[1,0,0],[0,0,-1],[0,1,0]].T / 100`（cm→m 且 Y-up→Z-up），
四元数左乘同一个旋转。SMPL 本身是 Y-up、米制，所以这里做同样的旋转但不除 100。

用法：
    python3 amass_to_gmr.py in.npz -o out.pkl [--smpl-dir data/smpl_models]
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

#: SMPL 24 关节名（官方顺序，勿改）
SMPL_JOINTS = (
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
    "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck",
    "L_Collar", "R_Collar", "Head", "L_Shoulder", "R_Shoulder",
    "L_Elbow", "R_Elbow", "L_Wrist", "R_Wrist", "L_Hand", "R_Hand",
)
#: SMPL 关节 → GMR bone 名
TO_GMR = {
    "Pelvis": "Hips", "Spine1": "Spine1",
    "L_Hip": "LeftUpLeg", "R_Hip": "RightUpLeg",
    "L_Knee": "LeftLeg", "R_Knee": "RightLeg",
    "L_Ankle": "LeftFoot", "R_Ankle": "RightFoot",
    "L_Foot": "LeftToe", "R_Foot": "RightToe",
    "L_Shoulder": "LeftArm", "R_Shoulder": "RightArm",
    "L_Elbow": "LeftForeArm", "R_Elbow": "RightForeArm",
    "L_Wrist": "LeftHand", "R_Wrist": "RightHand",
    "Head": "Head",
}
#: GMR 的 lafan1 加载器补的 FootMod：位置取脚踝、朝向取趾
FOOT_MOD = {"LeftFootMod": ("LeftFoot", "LeftToe"),
            "RightFootMod": ("RightFoot", "RightToe")}

#: 与 GMR utils/lafan1.py 完全一致的坐标系旋转（Y-up → Z-up）
ROT_M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


# ---------------------------------------------------------------- SMPL 模型
class SmplModel:
    """只做 FK 需要的那部分：J_regressor / kintree / shapedirs / v_template."""

    def __init__(self, npz_path: Path):
        d = np.load(npz_path)
        self.J_reg = np.asarray(d["J_regressor"], dtype=np.float64)      # [24,6890]
        self.parent = np.asarray(d["kintree_table"][0], dtype=np.int64)  # [24]
        self.v_template = np.asarray(d["v_template"], dtype=np.float64)  # [6890,3]
        self.shapedirs = np.asarray(d["shapedirs"], dtype=np.float64)     # [6890,3,10]
        self.posedirs = np.asarray(d["posedirs"], dtype=np.float64)       # [6890,206/207]

    def _v_shaped(self, betas: np.ndarray) -> np.ndarray:
        """v_template + shapedirs·betas → [6890,3]。shapedirs 是 [6890,3,nb]。"""
        nb = self.shapedirs.shape[2]
        b = np.zeros(nb)
        b[: min(len(betas), nb)] = betas[: nb]
        return self.v_template + np.einsum("vcb,b->vc", self.shapedirs, b)

    def joint_tpose(self, betas: np.ndarray) -> np.ndarray:
        return self.J_reg @ self._v_shaped(betas)                          # [24,3]

    def joints_posed(self, betas: np.ndarray, rot: np.ndarray,
                     chunk: int = 512) -> np.ndarray:
        """含 pose blend shape 的关节位置。rot: [T,>=207]（root+body 轴角展平）。

        posedirs 形状是 [6890, 3, 207]（三维，不是二维），所以：
            v_posed[t] = v_shaped + reshape(posedirs, (6890*3, 207)) @ rot[t]
        用矩阵乘而不是 einsum 出 [T,6890,3] 的中间张量，再按帧分块压内存。
        """
        v_shaped = self._v_shaped(betas)                                  # [6890,3]
        n = min(rot.shape[1], self.posedirs.shape[2])
        pd = self.posedirs[:, :, :n].reshape(6890 * 3, n)
        T = rot.shape[0]
        out = np.empty((T, 24, 3), dtype=np.float64)
        for a in range(0, T, chunk):
            b = min(a + chunk, T)
            vp = (rot[a:b, :n] @ pd.T).reshape(b - a, 6890, 3) + v_shaped
            out[a:b] = self.J_reg @ vp                              # [T,24,3]
        return out


def rotvec_to_mat(r: np.ndarray) -> np.ndarray:
    """轴角 [...,3] → 旋转矩阵 [...,3,3]（Rodrigues，避免依赖 scipy 版本差异）。"""
    theta = np.linalg.norm(r, axis=-1, keepdims=True)
    small = theta < 1e-8
    k = np.where(small, 0.0, r / np.where(small, 1.0, theta))
    K = np.zeros(r.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    eye = np.eye(3)
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    return eye + s * K + (1 - c) * np.einsum("...ij,...jk->...ik", K, K)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 [...,3,3] → 四元数 [...,4]，wxyz 序（与 GMR 的 scalar_first 一致）。"""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t = m00 + m11 + m22
    w = np.sqrt(np.maximum(0, 1 + t)) / 2
    x = np.sqrt(np.maximum(0, 1 + m00 - m11 - m22)) / 2
    y = np.sqrt(np.maximum(0, 1 - m00 + m11 - m22)) / 2
    z = np.sqrt(np.maximum(0, 1 - m00 - m11 + m22)) / 2
    x = np.copysign(x, m21 - m12)
    y = np.copysign(y, m02 - m20)
    z = np.copysign(z, m10 - m01)
    q = np.stack([w, x, y, z], axis=-1)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def convert(src: Path, dst: Path, smpl_dir: Path) -> dict:
    md = np.load(src, allow_pickle=True)
    for k in ("poses", "trans"):
        if k not in md:
            raise ValueError(f"{src.name} 缺字段 {k}（不是 AMASS npz？）")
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

    model = SmplModel(smpl_dir / ("smpl_female.npz" if gender.startswith("f")
                                  else "smpl_male.npz"))

    # 关节位置（含 pose blend shape）
    rot72 = poses[:, :72] if poses.shape[1] >= 72 else \
        np.concatenate([poses, np.zeros((T, 72 - poses.shape[1]))], axis=1)
    joints = model.joints_posed(betas, np.concatenate([rot72, np.zeros((T, 207 - 72))], axis=1))

    # 全局姿态（树形 FK）
    local = rotvec_to_mat(rot72.reshape(T, 24, 3))
    glob = np.zeros((T, 24, 3, 3))
    glob[:, 0] = local[:, 0]
    for j in range(1, 24):
        p = int(model.parent[j])
        glob[:, j] = glob[:, p] @ local[:, j]
    quats = mat_to_quat(glob)                                    # [T,24,4] wxyz

    # BVH 加载器的坐标变换：Y-up → Z-up（米制，不除 100）
    rot_quat = mat_to_quat(ROT_M[None])[0]

    frames = []
    for t in range(T):
        res: dict[str, list] = {}
        for j, name in enumerate(SMPL_JOINTS):
            gname = TO_GMR.get(name)
            if gname is None:
                continue
            pos = joints[t, j] @ ROT_M.T
            quat = quat_mul_wxyz(rot_quat[None], quats[t, j][None])[0]
            res[gname] = [pos, quat]
        for mod, (foot, toe) in FOOT_MOD.items():
            res[mod] = [res[foot][0], res[toe][1]]
        frames.append(res)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump({"frames": frames, "fps": fps, "gender": gender}, f)
    return {"frames": T, "fps": fps, "gender": gender}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--smpl-dir", type=Path,
                    default=Path("/workspace/q1-ascend/data/smpl_models"))
    args = ap.parse_args()
    info = convert(args.input, args.output, args.smpl_dir)
    print(f"[ok] {args.input.name} → {args.output.name}: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
