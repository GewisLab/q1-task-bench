"""Q1 asset resolution and MuJoCo model construction."""

from __future__ import annotations

import os

import mujoco
import numpy as np

from ..contracts import (
    ACT_DIM,
    DEFAULT_JOINT_POS,
    SIM_DT,
)


def _resolve_asset(env_key: str, default_rel: str) -> str:
    """资源路径解析：环境变量优先；否则按本机资产缓存 / 上游 clone 布局查找。"""
    val = os.environ.get(env_key)
    if val:
        return val
    for root in (
        "/workspace/q1-ascend/assets/q1",
        "/workspace/q1-ascend/upstream",
        os.path.expanduser("~/primebot_rl_mjlab"),
    ):
        path = os.path.join(root, default_rel)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"找不到 Q1 资源（{env_key} / {default_rel}）。请设置环境变量 "
        f"{env_key}，或运行 scripts/sync_assets.sh 同步官方资产。"
    )


XML = _resolve_asset("Q1_XML", "robots/q1_v3/xml/q1_v3_mc_without_scene.xml")
MOTION = _resolve_asset("Q1_MOTION", "motions/q1/q1_getUp.npz")
ANCHOR_BODY = "pelvis"


def actuator_gains(name: str) -> tuple[float, float, float]:
    if name == "waist_roll_joint":
        return 80.0, 3.5, 36.0
    if any(
        key in name
        for key in (
            "waist_yaw_joint",
            "hip_pitch",
            "hip_yaw",
            "hip_roll",
            "knee_joint",
        )
    ):
        return 30.0, 1.5, 36.0
    if "ankle_" in name:
        return 20.0, 0.8, 21.0
    if any(
        key in name
        for key in ("elbow_joint", "shoulder_pitch", "shoulder_roll", "shoulder_yaw")
    ):
        return 20.0, 0.8, 21.0
    raise KeyError(f"未定义增益的关节: {name}")


def validate_motion_file(path: str) -> dict[str, tuple[int, ...]]:
    """在创建 worker 前验证 mjlab motion NPZ 的内容契约。"""
    required = (
        "fps",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
    )
    with np.load(path, allow_pickle=False) as data:
        missing = [name for name in required if name not in data]
        if missing:
            raise ValueError(f"motion 缺少字段: {missing}")
        shapes = {name: data[name].shape for name in required}
        frames = shapes["joint_pos"][0] if shapes["joint_pos"] else 0
        if frames < 1:
            raise ValueError("motion 帧数必须 >= 1")
        if shapes["joint_pos"] != (frames, ACT_DIM) or shapes["joint_vel"] != (frames, ACT_DIM):
            raise ValueError(f"motion 关节维度错误: {shapes['joint_pos']} / {shapes['joint_vel']}")
        for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            width = 4 if name == "body_quat_w" else 3
            if shapes[name] != (frames, 26, width):
                raise ValueError(f"motion {name} 形状错误: {shapes[name]}")
        fps_array = np.asarray(data["fps"])
        if fps_array.shape != (1,):
            raise ValueError(f"motion fps 形状错误: {fps_array.shape}")
        fps = float(fps_array[0])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"motion fps 非法: {fps}")
        for name in required:
            if name != "fps" and not np.isfinite(data[name]).all():
                raise ValueError(f"motion {name} 包含 NaN/Inf")
    return shapes


def build_q1_model(xml_path: str) -> mujoco.MjModel:
    """按官方 q1_v3_constants.FULL_COLLISION 的规则构建模型。"""
    import re

    spec = mujoco.MjSpec.from_file(xml_path)
    collision_re = re.compile(r".*_collision$")
    feet_re = re.compile(r"^(left|right)_foot[1-7]_collision$")
    for geom in spec.geoms:
        name = geom.name
        if name is None:
            continue
        if collision_re.fullmatch(name):
            if feet_re.fullmatch(name):
                geom.condim = 3
                geom.priority = 1
                geom.friction[0] = 0.6
            else:
                geom.condim = 1
                geom.priority = 0
            geom.contype = 1
            geom.conaffinity = 1
        else:
            geom.contype = 0
            geom.conaffinity = 0

    terrain_body = spec.worldbody.add_body(name="terrain")
    terrain_body.add_geom(
        name="terrain",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 0.01),
    )

    for joint_name in DEFAULT_JOINT_POS:
        stiffness, damping, effort_limit = actuator_gains(joint_name)
        actuator = spec.add_actuator(name=joint_name, target=joint_name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.dyntype = mujoco.mjtDyn.mjDYN_NONE
        actuator.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        actuator.gainprm[0] = stiffness
        actuator.biasprm[1] = -stiffness
        actuator.biasprm[2] = -damping
        actuator.inheritrange = 0.0
        actuator.ctrllimited = False
        actuator.forcelimited = True
        actuator.forcerange[:] = np.array([-effort_limit, effort_limit])
        target_range = spec.joint(joint_name).range
        delta = effort_limit / stiffness
        actuator.ctrlrange[:] = np.array(
            [target_range[0] - delta, target_range[1] + delta]
        )
        spec.joint(joint_name).armature = 0.002

    model = spec.compile()
    model.opt.timestep = SIM_DT
    model.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    model.opt.ccd_iterations = 500
    model.opt.cone = int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
    model.opt.jacobian = int(mujoco.mjtJacobian.mjJAC_SPARSE)
    model.opt.solver = int(mujoco.mjtSolver.mjSOL_NEWTON)
    model.opt.impratio = 1.0
    model.opt.gravity[:] = (0.0, 0.0, -9.81)
    model.opt.tolerance = 1e-8
    model.opt.ls_tolerance = 0.01
    if os.environ.get("Q1_DISABLE_SENSORS", "0") != "0":
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    return model
