"""Q1 tracking 的统一本体、观测、动作与训练契约。"""

from __future__ import annotations

import numpy as np

OBS_DIM = 119
ACT_DIM = 22
SIM_DT = 0.002
DECIMATION = 10
CONTROL_DT = SIM_DT * DECIMATION
EPISODE_S = 10.0
ACTION_SCALE = 0.25

JOINT_ORDER = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
)

BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)

EE_BODIES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)

DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.09, "left_hip_roll_joint": -0.02,
    "left_hip_yaw_joint": -0.02, "left_knee_joint": 0.22,
    "left_ankle_pitch_joint": -0.13, "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.09, "right_hip_roll_joint": 0.02,
    "right_hip_yaw_joint": 0.02, "right_knee_joint": 0.22,
    "right_ankle_pitch_joint": -0.13, "right_ankle_roll_joint": 0.0,
    "waist_roll_joint": 0.0, "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0, "left_shoulder_roll_joint": 0.18,
    "left_shoulder_yaw_joint": 0.0, "left_elbow_joint": 1.4,
    "right_shoulder_pitch_joint": 0.0, "right_shoulder_roll_joint": -0.18,
    "right_shoulder_yaw_joint": 0.0, "right_elbow_joint": 1.4,
}

REWARD_WEIGHTS = {
    "root_pos": 0.5,
    "root_ori": 0.5,
    "body_pos": 1.0,
    "body_ori": 1.0,
    "body_lin_vel": 1.0,
    "body_ang_vel": 1.0,
    "action_rate": -0.1,
    "joint_limit": -10.0,
    "self_collision": -10.0,
}

REWARD_STD = {
    "root_pos": 0.3,
    "root_ori": 0.4,
    "body_pos": 0.3,
    "body_ori": 0.4,
    "body_lin_vel": 1.0,
    "body_ang_vel": 3.14,
}

TERM_ANCHOR_POS_Z = 0.25
TERM_ANCHOR_ORI = 0.7
TERM_EE_POS_Z = 0.15

CHECKPOINT_SCHEMA = "q1-ascend-checkpoint-v2"
REPORT_SCHEMA = "q1-benchmark-report-v2"


def joint_index_map() -> dict[str, int]:
    return {name: i for i, name in enumerate(JOINT_ORDER)}


def validate_joint_order(names: tuple[str, ...] | list[str]) -> None:
    if len(names) != ACT_DIM or set(names) != set(JOINT_ORDER):
        raise ValueError(f"关节集合与 Q1 契约不一致: {names}")


def validate_observation(obs: np.ndarray) -> None:
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"观测最后一维必须为 {OBS_DIM}，实际为 {obs.shape[-1]}")
    if not np.isfinite(obs).all():
        raise ValueError("观测包含 NaN/Inf")


def validate_action(action: np.ndarray) -> None:
    if action.shape[-1] != ACT_DIM:
        raise ValueError(f"动作最后一维必须为 {ACT_DIM}，实际为 {action.shape[-1]}")
    if not np.isfinite(action).all():
        raise ValueError("动作包含 NaN/Inf")
