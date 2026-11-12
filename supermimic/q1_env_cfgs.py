"""SuperMimic 的 Q1 任务配置（把官方 G1 任务适配到启元 Q1）。

为什么要有这个文件
------------------
官方 SuperMimic 只注册了 G1 任务（`SuperMimic-GenCoord-G1` /
`SuperMimic-MaxCoord-G1`），env_cfgs 直接建在 mjlab 的
`unitree_g1_flat_tracking_env_cfg` 上。我们要在 Q1 上跑，就得把底座换成
启元的 `q1_flat_tracking_env_cfg`，并把 SuperMimic 加的观测组/事件过滤/
奖励裁剪照搬一遍。

改什么、为什么
--------------
1. **actor 观测改成纯本体感知**（去掉 command 和 motion_anchor_ori_b）。
   SuperMimic 的分工是：actor 只看"真机能读到的"（投影重力、基座角速度、
   关节位置/速度、上一步动作 = 3+3+22+22+22 = 72 维），动作参考走独立的
   goal 组。官方 Q1 的 actor 是 119 维（含 44 维参考），直接拿来训世界模型
   会把参考信息漏给策略，想象 rollout 时就没有"未知未来"可学了。
2. **角速度传感器名**：G1 用 `robot/imu_ang_vel`，Q1 用
   `robot/body-angular-velocity`（见 primebot_rl_mjlab 的 env_cfgs）。
3. **域随机化只留三项**：foot_friction / base_com / encoder_bias——
   世界模型的 sim-context 条件就建在这三项上（见 sim_context.py），
   留别的项它读不到。Q1 原生配置里这三项都有，直接过滤即可。
4. **奖励裁掉 self_collisions、joint_limit 权重改 -2.0**：与官方一致。
5. **终止裁掉 ee_body_pos**：与官方一致（世界模型不建模末端偏差终止）。

任务 ID：`SuperMimic-GenCoord-Q1` / `SuperMimic-MaxCoord-Q1`。
"""
from __future__ import annotations

from mjlab.managers import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from supermimic.tasks.env_cfgs import (
    _goal_obs_group,
    _sensor_actor_group,
    body_ang_vel_w,
    body_lin_vel_w,
    body_pos_w,
    body_quat_w,
    joint_pos,
    joint_vel,
    root_ang_vel,
    root_lin_vel,
    root_ori,
    root_pos,
)

#: Q1 的基座角速度传感器名（G1 是 robot/imu_ang_vel，名字不同）
Q1_IMU_SENSOR = "robot/body-angular-velocity"

#: 世界模型 sim-context 条件只用这三项 DR，其余留不留都不读
WM_DR_EVENTS = ("foot_friction", "base_com", "encoder_bias")


def _q1_base_cfg(play: bool = False):
    """启元 Q1 平地跟踪配置（官方仓库的唯一事实来源）。"""
    from src.tasks.tracking.config.q1.env_cfgs import q1_flat_tracking_env_cfg

    return q1_flat_tracking_env_cfg(has_state_estimation=False, copy_motion_end=True,
                                    play=play)


def _full_state_group() -> ObservationGroupCfg:
    """广义坐标全状态：root 位姿 + 关节 + 根速度。"""
    return ObservationGroupCfg(
        terms={
            "root_pos": ObservationTermCfg(func=root_pos),
            "root_ori": ObservationTermCfg(func=root_ori),
            "joint_pos": ObservationTermCfg(func=joint_pos),
            "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
            "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
            "joint_vel": ObservationTermCfg(func=joint_vel),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def _maxcoord_full_state_group() -> ObservationGroupCfg:
    """极大坐标全状态：逐 body 的位姿+速度（body 数 × 13）。"""
    return ObservationGroupCfg(
        terms={
            "body_pos_w": ObservationTermCfg(func=body_pos_w,
                                             params={"command_name": "motion"}),
            "body_quat_w": ObservationTermCfg(func=body_quat_w,
                                              params={"command_name": "motion"}),
            "body_lin_vel_w": ObservationTermCfg(func=body_lin_vel_w,
                                                 params={"command_name": "motion"}),
            "body_ang_vel_w": ObservationTermCfg(func=body_ang_vel_w,
                                                 params={"command_name": "motion"}),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def q1_gencoord_env_cfg(play: bool = False):
    """Q1 广义坐标版 SuperMimic 环境配置。"""
    cfg = _q1_base_cfg(play=play)

    cfg.commands["motion"].anchor_body_name = "pelvis"

    actor = _sensor_actor_group()
    actor.terms["base_ang_vel"].params = {"sensor_name": Q1_IMU_SENSOR}
    cfg.observations["actor"] = actor

    cfg.observations["full_state"] = _full_state_group()
    cfg.observations["goal"] = _goal_obs_group()

    cfg.events = {k: v for k, v in cfg.events.items() if k in WM_DR_EVENTS}
    cfg.rewards.pop("self_collisions", None)
    cfg.rewards["joint_limit"].weight = -2.0
    cfg.terminations.pop("ee_body_pos", None)
    return cfg


def q1_maxcoord_env_cfg(play: bool = False):
    """Q1 极大坐标版：full_state 换成逐 body 表示。"""
    cfg = q1_gencoord_env_cfg(play=play)
    cfg.observations["full_state"] = _maxcoord_full_state_group()
    cfg.observations["goal"] = _goal_obs_group()
    return cfg


#: 复用官方 Q1 tracking 的 RL 配置（SuperMimic 用的是自己的 runner，
#: 这个 rl_cfg 只是满足 registry 的签名，训练时不走它）
BASE_TASK_ID = "Q1-Tracking-No-State-Estimation"


def register_q1_tasks() -> None:
    """注册两个 Q1 任务。重复注册会被 registry 拒绝，按官方做法吞掉。"""
    rl_cfg = load_rl_cfg(BASE_TASK_ID)
    for task_id, factory in (
        ("SuperMimic-GenCoord-Q1", q1_gencoord_env_cfg),
        ("SuperMimic-MaxCoord-Q1", q1_maxcoord_env_cfg),
    ):
        try:
            register_mjlab_task(
                task_id=task_id,
                env_cfg=factory(play=False),
                play_env_cfg=factory(play=True),
                rl_cfg=rl_cfg,
            )
        except ValueError:
            pass  # 已注册


register_q1_tasks()
