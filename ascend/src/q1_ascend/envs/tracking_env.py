"""Q1 motion-tracking 环境的原生 MuJoCo 实现（CPU 物理 + NPU 训练）。

与 mjlab 实现逐项对齐（公式直接移植自 mjlab tasks/tracking/mdp/{commands,rewards,terminations}.py）：
  - 参考帧重锚定：body_pos_relative_w = delta_pos_w + R(delta_ori_w) @ (ref_body_pos - ref_anchor_pos)
    其中 delta_pos_w.xy = robot_anchor.xy, delta_pos_w.z = ref_anchor.z,
    delta_ori_w = yaw_quat(robot_anchor_quat * ref_anchor_quat^-1)
  - 奖励 9 项（6 motion + action_rate + joint_limit + self_collision），权重/std 与 Q1 配置一致
  - 终止：time_out / anchor_pos_z(0.25) / anchor_ori 重力差(0.7) / ee_body_pos_z(0.15) / nan
  - 动作：ctrl = default_joint_pos + action * 0.25；timestep 0.002，decimation 10
  - 观测（actor）：ref_joint_pos(22) + ref_joint_vel(22) + ref_anchor_gravity(3)
    + projected_gravity(3) + base_ang_vel(3) + joint_pos_rel(22) + joint_vel_rel(22)
    + last_action(22) = 119 维

已知偏离（记为 TODO，M5 对齐）：
  - 观测噪声未加（mjlab 用 GaussianNoise 注入，训练时可忽略）
  - 超时重置用动作首帧（mjlab Q1 配置为 copy_motion_end=True）
  - self_collision 用穿透接触计数近似（mjlab 用力阈值 sensor）
"""
from __future__ import annotations

import os
import re

import mujoco
import numpy as np

from .motion_library import MotionLibrary


def _resolve_asset(env_key: str, default_rel: str) -> str:
    """资源路径解析：环境变量优先；否则按本机资产缓存 / 上游 clone 布局查找。

    Q1 资产（MJCF/motion）来自启元官方仓库（无 LICENSE，仅引用不复制），
    因此不在本仓库内置。本机缓存位于 /workspace/q1-ascend/assets/q1/，
    由 scripts/sync_assets.sh 从上游 primebot_rl_mjlab 同步。
    """
    val = os.environ.get(env_key)
    if val:
        return val
    for root in ("/workspace/q1-ascend/assets/q1", "/workspace/q1-ascend/upstream",
                 os.path.expanduser("~/primebot_rl_mjlab")):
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
# 与 Q1 env_cfgs 的 motion_cmd.body_names 一致（14 个 body）
BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
)
EE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link",
             "left_wrist_yaw_link", "right_wrist_yaw_link")
SIM_DT = 0.002
DECIMATION = 10
EPISODE_S = 10.0
ACTION_SCALE = 0.25

R_STD = {"root_pos": 0.3, "root_ori": 0.4, "body_pos": 0.3,
         "body_ori": 0.4, "body_lin_vel": 1.0, "body_ang_vel": 3.14}

# Q1 HOME_KEYFRAME 默认关节角（来自 primebot_rl_mjlab q1_v3_constants.py 的
# EntityCfg.InitialStateCfg；MJCF 无 keyframe，必须显式给出，动作目标与
# joint_pos_rel 观测都以它为偏置）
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
TERM_ANCHOR_POS_Z = 0.25
TERM_ANCHOR_ORI = 0.7
TERM_EE_POS_Z = 0.15

OBS_DIM = 119
NU = 22


# ---------------- quat / math utils（与 mjlab lab_api 等价） ----------------
GRAVITY_W = np.array([0.0, 0.0, -1.0])

def quat_mul_batch(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """批量 Hamilton 乘积，qa 可为 (4,) 或 (B,4)，qb 为 (B,4)。"""
    a = np.broadcast_to(qa, qb.shape)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = qb[..., 0], qb[..., 1], qb[..., 2], qb[..., 3]
    out = np.empty_like(qb)
    out[..., 0] = aw * bw - ax * bx - ay * by - az * bz
    out[..., 1] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 2] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 3] = aw * bz + ax * by - ay * bx + az * bw
    return out


def _cross_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """手写叉积，避免 np.cross 在小数组上的 moveaxis 开销。"""
    out = np.empty_like(a)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def quat_apply_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """批量旋转向量，q 可为 (4,) 或 (B,4)，v 为 (B,3)。"""
    q = np.broadcast_to(q, v.shape[:-1] + (4,))
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * _cross_batch(qv, v)
    return v + qw * t + _cross_batch(qv, t)




def quat_unique(q: np.ndarray) -> np.ndarray:
    return q * np.sign(q[3]) if q[3] < 0 else q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def quat_inv(q: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_negQuat(out, q)
    return out


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.empty(3)
    mujoco.mju_rotVecQuat(out, v, q)
    return out


def gravity_from_quat(q: np.ndarray) -> np.ndarray:
    """R^T @ (0,0,-1)，等价于用共轭四元数旋转重力向量。"""
    out = np.empty(3)
    qc = np.empty(4)
    mujoco.mju_negQuat(qc, q)
    mujoco.mju_rotVecQuat(out, GRAVITY_W, qc)
    return out


def quat_error_magnitude(q1: np.ndarray, q2: np.ndarray) -> float:
    d = abs(float(np.dot(q1, q2)))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_unique(q)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


FEET_RE = re.compile(r"^(left|right)_foot[1-7]_collision$")
COLLISION_RE = re.compile(r".*_collision$")


def build_q1_model(xml_path: str) -> mujoco.MjModel:
    """按官方 q1_v3_constants.FULL_COLLISION 的规则构建模型。

    官方规则（mjlab CollisionCfg.edit_spec）：
      - 只保留名字匹配 `.*_collision` 的 geom 参与碰撞
      - 脚部（foot1-7）condim=3、priority=1、friction[0]=0.6
      - 其余 collision geom condim=1（允许自碰撞）
      - 不匹配的 geom 全部 contype=conaffinity=0
    地面沿用 q1_v3_mc.xml 的 plane 参数（contype=1, affinity=0, priority=1,
    friction 0.6, condim 3）。
    """
    spec = mujoco.MjSpec.from_file(xml_path)
    for g in spec.geoms:
        name = g.name or ""
        if COLLISION_RE.fullmatch(name):
            if FEET_RE.fullmatch(name):
                g.condim = 3
                g.priority = 1
                g.friction[0] = 0.6
            else:
                g.condim = 1
                g.priority = 0
            g.contype = 1
            g.conaffinity = 1
        else:
            g.contype = 0
            g.conaffinity = 0

    floor = spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0.0, 0.0, 0.01),
        pos=(0.0, 0.0, 0.0),
    )
    floor.name = "floor"
    # 官方 terrain 为挂在 body 上的 plane，参数无法逐位复刻；
    # 这里允许用环境变量扫描地面参数（用于对标实验）
    floor.contype = int(os.environ.get("Q1_FLOOR_CONTYPE", "1"))
    floor.conaffinity = int(os.environ.get("Q1_FLOOR_AFFINITY", "0"))
    floor.priority = int(os.environ.get("Q1_FLOOR_PRIORITY", "1"))
    floor.friction[0] = float(os.environ.get("Q1_FLOOR_FRICTION", "0.6"))
    floor.condim = 3
    model = spec.compile()
    # 本环境不使用 MJCF 传感器（重力/角速度直接由 qpos/qvel 计算），
    # 关闭传感器计算可省约 15% 物理步时间。可用 Q1_DISABLE_SENSORS=0 关闭。
    if os.environ.get("Q1_DISABLE_SENSORS", "1") != "0":
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    return model


class Q1TrackingEnv:
    """单进程批量环境：nenv 个独立 MjData 同步步进，逐环境自动重置。"""

    def __init__(self, nenv: int, seed: int = 0, joint_noise: float = 0.1,
                 start_mode: str = "uniform", obs_noise: bool = False,
                 act_delay_max: int = 0, motion_library: str | None = None):
        self.model = build_q1_model(XML)
        m = self.model
        self.nenv = nenv
        self.rng = np.random.default_rng(seed)
        self.joint_noise = joint_noise
        self.start_mode = start_mode
        self.obs_noise = obs_noise
        # 多动作库（None = 单文件路径，用于对标/评估）
        self.lib = MotionLibrary(motion_library) if motion_library else None
        # 官方 GaussianNoise：motion_anchor_ori_b 0.115、projected_gravity 0.029、
        # base_ang_vel 0.115、joint_pos 0.0058、joint_vel 1.0
        self.obs_noise_stds = np.array([0.115, 0.029, 0.115, 0.0058, 1.0])
        self.act_delay_max = int(act_delay_max)

        self.nu = m.nu                      # 22
        self.nq = m.nq                      # 29
        self.anchor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ANCHOR_BODY)
        self.all_body_ids = list(range(1, m.nbody))          # 26
        self.body_index = {bid: i for i, bid in enumerate(self.all_body_ids)}
        self.ee_idx = [self.body_index[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)]
                       for b in EE_BODIES]
        # 奖励/观测使用的 14 个 body（按 BODY_NAMES 顺序）
        self.cmd_body_idx = [self.body_index[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)]
                             for b in BODY_NAMES]
        # 只计算用得到的 body：奖励/观测用 14 个 + anchor
        self.needed_idx = sorted(set(self.cmd_body_idx + [self.body_index[self.anchor_id]]))
        self.vel_idx = list(dict.fromkeys(self.cmd_body_idx))
        self.needed_body_ids = np.array([self.all_body_ids[j] for j in self.needed_idx])
        self.vel_body_ids = np.array([self.all_body_ids[j] for j in self.vel_idx])
        n_all = len(self.all_body_ids)
        # 每环境一份状态缓冲，避免每次 step 反复分配
        self._pos_bufs = [np.zeros((n_all, 3)) for _ in range(nenv)]
        self._quat_bufs = [np.zeros((n_all, 4)) for _ in range(nenv)]
        self._lin_bufs = [np.zeros((n_all, 3)) for _ in range(nenv)]
        self._ang_bufs = [np.zeros((n_all, 3)) for _ in range(nenv)]

        # 自由关节 qpos[0:7] + 22 个 hinge qpos[7:29]
        hinge_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                       for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        missing = [n for n in hinge_names if n not in DEFAULT_JOINT_POS]
        assert not missing, f"DEFAULT_JOINT_POS 缺少关节: {missing}"
        self.default_joint = np.array([DEFAULT_JOINT_POS[n] for n in hinge_names], dtype=np.float64)
        self.default_qpos = np.zeros(self.nq)
        self.default_qpos[7:7 + self.nu] = self.default_joint
        self.joint_names = hinge_names

        # ---- 位置伺服增益（对齐 mjlab q1_v3_constants 的四组 actuator）----
        # MJCF 里是力矩电机（gain=1, bias=0），mjlab 包成位置伺服：
        # tau = clip(kp*(q_des - q) - kd*qd, ±effort)，并给关节加 armature。
        def gains_for(name: str) -> tuple[float, float, float]:
            if name == "waist_roll_joint":
                return 80.0, 3.5, 36.0
            if any(k in name for k in ("waist_yaw_joint", "hip_pitch", "hip_yaw",
                                       "hip_roll", "knee_joint")):
                return 30.0, 1.5, 36.0
            if "ankle_" in name:
                return 20.0, 0.8, 21.0
            if any(k in name for k in ("elbow_joint", "shoulder_pitch",
                                       "shoulder_roll", "shoulder_yaw")):
                return 20.0, 0.8, 21.0
            raise KeyError(f"未定义增益的关节: {name}")

        g = np.array([gains_for(n) for n in hinge_names])       # (22,3)
        self.kp, self.kd, self.effort = g[:, 0], g[:, 1], g[:, 2]

        # armature：mjlab ARMATURE_ROB_S=0.002 加到每个 hinge dof 上
        m.dof_armature[6:6 + self.nu] = 0.002
        # ctrl 由本环境写入力矩，关闭 XML 的 ctrlrange 截断（我们按 effort 自行裁剪）
        for a in range(m.nu):
            m.actuator_ctrllimited[a] = 0

        # hinge 关节限位（跳过 free joint）
        ranges = []
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                ranges.append(m.jnt_range[j])
        self.joint_ranges = np.array(ranges) if len(ranges) == self.nu else None
        # 官方 soft_joint_pos_limit_factor = 0.9：reset 时按软限位裁剪
        if self.joint_ranges is not None:
            center = 0.5 * (self.joint_ranges[:, 0] + self.joint_ranges[:, 1])
            half = 0.5 * (self.joint_ranges[:, 1] - self.joint_ranges[:, 0]) * 0.9
            self.soft_limits = np.stack([center - half, center + half], axis=1)
        else:
            self.soft_limits = None

        # 官方 self_collision 传感器：primary/secondary 都是 pelvis 子树
        # → 机器人自身 geom 两两接触，force > 10N 计数（最近 4 个物理子步）
        self.robot_geom_mask = (m.geom_bodyid != 0)
        self._force_buf = np.zeros(6)

        # motion 数据
        if self.lib is not None:
            self._init_motion_library()
        else:
            self._init_single_motion()

        if self.act_delay_max > 0:
            self._act_len = self.act_delay_max + 1
            self._act_hist = np.zeros((nenv, self._act_len, self.nu), dtype=np.float64)
            self._act_ptr = np.zeros(nenv, dtype=np.int64)
            self._act_filled = np.zeros(nenv, dtype=bool)
            # 官方 DelayedActuator 是每个执行器组一个延迟缓冲，组内关节共享 lag
            groups = []
            for name in self.joint_names:
                if name == "waist_roll_joint":
                    groups.append(2)
                elif any(k in name for k in ("waist_yaw_joint", "hip_pitch", "hip_yaw",
                                             "hip_roll", "knee_joint")):
                    groups.append(1)
                elif "ankle_" in name:
                    groups.append(3)
                else:
                    groups.append(0)
            self._act_group = np.array(groups, dtype=np.int64)
            self._act_group_ids = np.unique(self._act_group)
            self._act_lag = np.zeros((nenv, len(self._act_group_ids)), dtype=np.int64)
            self._nu_idx = np.arange(self.nu)

        self.datas = [mujoco.MjData(m) for _ in range(nenv)]
        # 热路径预分配缓冲区：PD 力矩与 kd*qd 各一块，避免每子步分配临时数组
        self._tau_buf = np.empty(self.nu, dtype=np.float64)
        self._kd_buf = np.empty(self.nu, dtype=np.float64)
        # 延迟批量化用的常量：0..DECIMATION-1
        self._dec_arange = np.arange(DECIMATION)
        self._vel_buf = np.zeros(6)
        self.reset_all()

    # ---------------- motion 初始化 ----------------
    def _init_single_motion(self) -> None:
        """单文件路径（对标/评估用）：Q1_MOTION 指向一个 mjlab npz。"""
        md = np.load(MOTION)
        self.m_joint_pos = md["joint_pos"].astype(np.float64)
        self.m_joint_vel = md["joint_vel"].astype(np.float64)
        self.m_body_pos = md["body_pos_w"].astype(np.float64)
        self.m_body_quat = md["body_quat_w"].astype(np.float64)
        self.m_body_lin = md["body_lin_vel_w"].astype(np.float64)
        self.m_body_ang = md["body_ang_vel_w"].astype(np.float64)
        self.m_fps = float(md["fps"][0])
        self.m_len_orig = self.m_joint_pos.shape[0]
        self.m_dt = 1.0 / self.m_fps

        # 官方 MotionLoader：copy_motion_end=True 时把末帧重复 4.8 秒
        copy_frames = int(self.m_fps * 4.8)
        if copy_frames > 0:
            self.m_joint_pos = np.concatenate([self.m_joint_pos, np.repeat(self.m_joint_pos[-1:], copy_frames, 0)])
            self.m_joint_vel = np.concatenate([self.m_joint_vel, np.repeat(self.m_joint_vel[-1:], copy_frames, 0)])
            self.m_body_pos = np.concatenate([self.m_body_pos, np.repeat(self.m_body_pos[-1:], copy_frames, 0)])
            self.m_body_quat = np.concatenate([self.m_body_quat, np.repeat(self.m_body_quat[-1:], copy_frames, 0)])
            self.m_body_lin = np.concatenate([self.m_body_lin, np.repeat(self.m_body_lin[-1:], copy_frames, 0)])
            self.m_body_ang = np.concatenate([self.m_body_ang, np.repeat(self.m_body_ang[-1:], copy_frames, 0)])
        self.m_len = self.m_joint_pos.shape[0]
        self._motion = None

        # 官方 adaptive 采样：按失败 bin 加权 + 均匀比例 0.1 + alpha 平滑
        self.adaptive_alpha = 0.001
        self.adaptive_uniform_ratio = 0.1
        if self.start_mode == "adaptive":
            self.bin_count = int(self.m_len // (1.0 / (SIM_DT * DECIMATION))) + 1
            self.bin_failed = np.zeros(self.bin_count, dtype=np.float64)
            self._cur_bin_failed = np.zeros(self.bin_count, dtype=np.float64)
        self.cur_motion = np.zeros(self.nenv, dtype=np.int64)

    def _init_motion_library(self) -> None:
        """多动作路径：动作库 mmap，按回合先采动作再采起始帧。

        与官方 MotionCommand 的两级采样对齐：
          1. 采动作——权重 = 该动作失败率 + 均匀比例（adaptive 模式），否则均匀
          2. 采起始帧——在该动作内部按失败 bin 加权（adaptive），否则均匀
        bin 宽 = 1 控制步 = 20 ms，与单文件路径同公式。
        """
        lib = self.lib
        self._motion_cache: dict[int, dict] = {}
        self.m_dt = 1.0 / float(np.median(lib.fps))
        self.adaptive_alpha = 0.001
        self.adaptive_uniform_ratio = 0.1

        # 每个动作一套 bin（变长，用偏移拼成扁平数组）
        self.bin_offsets = lib.bin_offsets.copy()
        self.bin_failed = np.zeros(lib.total_bins, dtype=np.float64)
        self._cur_bin_failed = np.zeros(lib.total_bins, dtype=np.float64)

        # 动作级失败率（adaptive 采样用）
        self.motion_fail = np.zeros(lib.M, dtype=np.float64)
        self.motion_count = np.zeros(lib.M, dtype=np.float64)
        self.cur_motion = np.zeros(self.nenv, dtype=np.int64)

    def _motion_data(self, mid: int) -> dict:
        """取第 mid 个动作的字段。

        库路径把该动作的六个数组**拷成普通 ndarray** 再缓存。为什么值得拷：
        cProfile 显示 `np.memmap.__getitem__` 占 step 的 9.5%（22964 次调用，
        每次约 3.8us，是普通 ndarray 切片的 8 倍）——`_ref_at` 每步要从库里
        切 30 多刀。按动作缓存成 ndarray 后，这些切片全走快路径。
        代价是每个动作约 1 MB 内存 × 32 个缓存槽 = 32 MB/worker，可接受。
        float32 保持不变，不转 float64（那会把内存流量放大一倍）。
        """
        if self.lib is not None:
            cached = self._motion_cache.get(mid)
            if cached is None:
                s = self.lib.slice(mid)
                cached = {
                    "joint_pos": np.array(s["joint_pos"]),
                    "joint_vel": np.array(s["joint_vel"]),
                    "body_pos": np.array(s["body_pos_w"]),
                    "body_quat": np.array(s["body_quat_w"]),
                    "body_lin": np.array(s["body_lin_vel_w"]),
                    "body_ang": np.array(s["body_ang_vel_w"]),
                    "fps": s["fps"],
                    "len": s["len"],
                    "orig_len": s["orig_len"],
                }
                if len(self._motion_cache) >= 32:
                    self._motion_cache.pop(next(iter(self._motion_cache)))
                self._motion_cache[mid] = cached
            return cached
        return {
            "joint_pos": self.m_joint_pos,
            "joint_vel": self.m_joint_vel,
            "body_pos": self.m_body_pos,
            "body_quat": self.m_body_quat,
            "body_lin": self.m_body_lin,
            "body_ang": self.m_body_ang,
            "fps": self.m_fps,
            "len": self.m_len,
            "orig_len": self.m_len_orig,
        }

    def _ref_at(self, t: float, i: int) -> dict:
        """第 i 个环境在时刻 t 的参考帧（按它当前所处的动作取）。"""
        md = self._motion_data(int(self.cur_motion[i]))
        idx = min(int(t * md["fps"]), md["len"] - 1)
        return {
            "joint_pos": md["joint_pos"][idx],
            "joint_vel": md["joint_vel"][idx],
            "body_pos": md["body_pos"][idx],
            "body_quat": md["body_quat"][idx],
            "body_lin": md["body_lin"][idx],
            "body_ang": md["body_ang"][idx],
        }

    # ---------------- robot ----------------
    def _robot_state(self, d: mujoco.MjData, i: int) -> dict:
        """kinematics + 需要的 body 世界位姿/速度（14 个，非全部 26 个）。"""
        m = self.model
        anchor_i = self.body_index[self.anchor_id]
        pos = self._pos_bufs[i]
        quat = self._quat_bufs[i]
        lin = self._lin_bufs[i]
        ang = self._ang_bufs[i]
        pos[self.needed_idx] = d.xpos[self.needed_body_ids]
        quat[self.needed_idx] = d.xquat[self.needed_body_ids]

        buf = self._vel_buf
        for j in self.vel_idx:
            b = self.all_body_ids[j]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, buf, 0)
            ang[j] = buf[0:3]
            lin[j] = buf[3:6]

        return {
            "anchor_pos": pos[anchor_i].copy(),
            "anchor_quat": quat[anchor_i].copy(),
            "body_pos": pos,
            "body_quat": quat,
            "body_lin": lin,
            "body_ang": ang,
            "gravity": gravity_from_quat(quat[anchor_i]),
        }

    # ---------------- reset ----------------
    def _sample_motion(self) -> int:
        """采一个动作。adaptive 模式下权重 = 失败率 + 均匀比例，否则均匀。"""
        if self.lib is None:
            return 0
        if self.start_mode == "adaptive":
            rate = self.motion_fail / np.maximum(self.motion_count, 1.0)
            w = rate + self.adaptive_uniform_ratio / self.lib.M
            w = w / w.sum()
            return int(self.rng.choice(self.lib.M, p=w))
        return int(self.rng.integers(0, self.lib.M))

    def _reset_one(self, i: int, t0: float | None = None, mid: int | None = None) -> None:
        if mid is None:
            mid = self._sample_motion()
        self.cur_motion[i] = mid
        md = self._motion_data(mid)
        m_len, m_len_orig, m_dt = md["len"], md["orig_len"], 1.0 / md["fps"]
        if t0 is None:
            if self.start_mode == "adaptive":
                bin_count = int(m_len // (1.0 / (SIM_DT * DECIMATION))) + 1
                if self.lib is not None:
                    base = int(self.bin_offsets[mid])
                    probs = self.bin_failed[base:base + bin_count] \
                        + self.adaptive_uniform_ratio / bin_count
                else:
                    probs = self.bin_failed + self.adaptive_uniform_ratio / bin_count
                probs = probs / probs.sum()
                b = int(self.rng.choice(bin_count, p=probs))
                frac = float(self.rng.uniform(0.0, 1.0))
                t0 = (b + frac) / bin_count * (m_len - 1) * m_dt
            elif self.start_mode == "uniform":
                t0 = float(self.rng.uniform(0.0, (m_len_orig - 1) * m_dt))
            else:
                t0 = 0.0
        d = self.datas[i]
        idx = min(int(t0 / m_dt), m_len - 1)
        ref = {
            "joint_pos": md["joint_pos"][idx],
            "joint_vel": md["joint_vel"][idx],
            "body_pos": md["body_pos"][idx],
            "body_quat": md["body_quat"][idx],
            "body_lin": md["body_lin"][idx],
            "body_ang": md["body_ang"][idx],
        }
        ai = self.body_index[self.anchor_id]
        d.qpos[:] = self.default_qpos
        d.qpos[0:3] = ref["body_pos"][ai]
        d.qpos[3:7] = quat_unique(ref["body_quat"][ai])
        joint = ref["joint_pos"].copy()
        if self.joint_noise > 0:
            joint += self.rng.uniform(-self.joint_noise, self.joint_noise, size=self.nu)
        if self.soft_limits is not None:
            joint = np.clip(joint, self.soft_limits[:, 0], self.soft_limits[:, 1])
        d.qpos[7:7 + self.nu] = joint
        # 官方把参考的根速度/关节速度写进仿真
        d.qvel[:] = 0.0
        d.qvel[0:3] = ref["body_lin"][ai]
        d.qvel[3:6] = ref["body_ang"][ai]
        d.qvel[6:6 + self.nu] = ref["joint_vel"]
        mujoco.mj_forward(self.model, d)
        self.t[i] = t0
        self.last_action[i] = 0.0
        if self.act_delay_max > 0:
            self._act_ptr[i] = 0
            self._act_filled[i] = False
            self._act_lag[i] = 0

    def reset_all(self) -> None:
        self.t = np.zeros(self.nenv)
        self.last_action = np.zeros((self.nenv, self.nu))
        for i in range(self.nenv):
            self._reset_one(i)

    def reset_done(self, dones: np.ndarray) -> None:
        for i in np.nonzero(dones)[0]:
            self._reset_one(int(i))

    # ---------------- step ----------------
    def step(self, actions: np.ndarray):
        """actions: (nenv, nu) -> obs, rewards, dones, infos"""
        n = self.nenv
        rewards = np.zeros(n)
        dones = np.zeros(n, dtype=bool)
        terms = {k: np.zeros(n) for k in
                 ("root_pos", "root_ori", "body_pos", "body_ori",
                  "body_lin_vel", "body_ang_vel", "action_rate",
                  "joint_limit", "self_collision")}
        nan_env = np.zeros(n, dtype=bool)
        states = [None] * n
        refs = [None] * n

        # ---- 热路径常量提升：36 env × 10 子步 = 360 次循环，属性查找累积可观 ----
        model = self.model
        mj_step = mujoco.mj_step
        contact_force = mujoco.mj_contactForce
        kp, kd, effort, nu = self.kp, self.kd, self.effort, self.nu
        qpos_sl = slice(7, 7 + nu)
        qvel_sl = slice(6, 6 + nu)
        robot_mask = self.robot_geom_mask
        force_buf = self._force_buf
        tau_buf = self._tau_buf
        kd_buf = self._kd_buf
        # 自碰撞阈值平方：免掉 np.linalg.norm 的开平方与临时数组
        force_thresh_sq = 100.0

        for i, d in enumerate(self.datas):
            ref = self._ref_at(self.t[i], i)
            q_des = self.default_joint + actions[i] * ACTION_SCALE
            # 位置伺服（mjlab BuiltinPositionActuator 等效）：每 substep 重算力矩
            q = d.qpos[qpos_sl]
            qd = d.qvel[qvel_sl]
            self_hits = 0
            delay_on = self.act_delay_max > 0
            if delay_on:
                # 一次性采样本控制步 10 个子步的 lag（iid，与逐子步采样同分布）
                lags_step = self.rng.integers(0, self._act_len,
                                              size=(DECIMATION, len(self._act_group_ids)))
                # ---- 延迟查找整个控制步一次算完 ----
                # 原实现每子步做两次 fancy indexing（lag 查组 + 历史 gather），
                # 10 子步 × 36 环境 = 720 次/控制步，实测占 step 的 23%。
                # 两个观察让它能批量化：
                #   1. 10 次写入写的都是同一个 q_des，可以一次向量化写完
                #   2. 指针每子步 +1，所以 10 个槽位是 (p0+0..p0+9) % L，可预计算
                # 写入全部提前不改变语义：子步 k 读 (p0+k-lag)%L，而 lag>=0，
                # 所以读的槽位序号 <= 写入序号，提前写所有槽位后读到的一样。
                if not self._act_filled[i]:
                    self._act_hist[i, :, :] = q_des       # 官方 backfill 语义
                    self._act_filled[i] = True
                p0 = int(self._act_ptr[i])
                L = self._act_len
                ks = self._dec_arange                       # (DECIMATION,) 预分配
                # lag_k 按关节所属组展开：(DECIMATION, nu)，一次查完
                lags_all = lags_step[:, self._act_group]
                rows = (p0 + ks[:, None] - lags_all) % L      # (DECIMATION, nu)
                # 槽位在"子步 k 为止"是否已被写过：写槽子步 k' 满足
                # k' ≡ k-lag (mod L)，最小非负解是 (k-lag) % L，<= k 即已写。
                # **不能简单把所有槽位都写成 q_des**：环回绕时子步 k 读的槽位
                # 可能是子步 k+1 才写的，原实现在那一刻读到的是旧值。
                # （这条是等价测试抓出来的，见 scripts/verify_delay_equiv.py）
                written = ((ks[:, None] - lags_all) % L) <= ks[:, None]
                old_vals = self._act_hist[i][rows, self._nu_idx]      # 旧值
                targets = np.where(written, q_des, old_vals)          # (DECIMATION, nu)
                # 历史推进：10 个槽位全部写成 q_des（与原实现 10 次写入等价）
                self._act_hist[i, (p0 + ks) % L] = q_des
                self._act_ptr[i] = (p0 + DECIMATION) % L
            for k in range(DECIMATION):
                if delay_on:
                    target = targets[k]
                else:
                    target = q_des
                # PD：原地运算，避免每子步分配 3 个临时数组
                np.subtract(target, q, out=tau_buf)
                tau_buf *= kp
                np.multiply(qd, kd, out=kd_buf)
                tau_buf -= kd_buf
                tau_buf.clip(-effort, effort, out=tau_buf)
                d.ctrl[:] = tau_buf
                mj_step(model, d)
                q = d.qpos[qpos_sl]
                qd = d.qvel[qvel_sl]
                # 官方 history_length=4：只看最近 4 个物理子步
                if k >= DECIMATION - 4:
                    ncon = d.ncon
                    if ncon:
                        # 一次向量读拿全部 geom，别逐元素访问 _MjContactList
                        # （实测逐元素 8 个要 13.6us，向量读一次 2.7us）
                        g1 = d.contact.geom1[:ncon]
                        g2 = d.contact.geom2[:ncon]
                        both = robot_mask[g1] & robot_mask[g2]
                        for c in np.nonzero(both)[0]:
                            contact_force(model, d, int(c), force_buf)
                            if (force_buf[0] * force_buf[0]
                                    + force_buf[1] * force_buf[1]
                                    + force_buf[2] * force_buf[2]) > force_thresh_sq:
                                self_hits += 1
                                break
            self.t[i] += SIM_DT * DECIMATION

            if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
                nan_env[i] = True
                dones[i] = True
                continue

            st = self._robot_state(d, i)
            states[i] = st
            refs[i] = ref
            anchor_i = self.body_index[self.anchor_id]

            # ---- 参考帧重锚定（mjlab update_relative_body_poses）----
            delta_pos = st["anchor_pos"].copy()
            delta_pos[2] = ref["body_pos"][anchor_i][2]
            delta_ori = yaw_quat(quat_mul(st["anchor_quat"], quat_inv(ref["body_quat"][anchor_i])))
            idx = self.cmd_body_idx
            ref_pos_b = ref["body_pos"][idx] - ref["body_pos"][anchor_i]
            body_pos_rel = delta_pos + quat_apply_batch(delta_ori, ref_pos_b)
            body_quat_rel = quat_mul_batch(delta_ori, ref["body_quat"][idx])

            # ---- 奖励 ----
            e_root_pos = float(((ref["body_pos"][anchor_i] - st["anchor_pos"]) ** 2).sum())
            terms["root_pos"][i] = np.exp(-e_root_pos / R_STD["root_pos"] ** 2)
            e_root_ori = quat_error_magnitude(ref["body_quat"][anchor_i], st["anchor_quat"]) ** 2
            terms["root_ori"][i] = np.exp(-e_root_ori / R_STD["root_ori"] ** 2)

            e_bp = ((body_pos_rel - st["body_pos"][idx]) ** 2).sum(axis=-1).mean()
            terms["body_pos"][i] = np.exp(-e_bp / R_STD["body_pos"] ** 2)
            dots = (body_quat_rel * st["body_quat"][idx]).sum(axis=-1)
            dots = np.abs(dots).clip(0.0, 1.0)
            errs = 2.0 * np.arccos(dots)
            e_bo = float((errs * errs).mean())
            terms["body_ori"][i] = np.exp(-e_bo / R_STD["body_ori"] ** 2)
            e_lv = float(((ref["body_lin"][idx] - st["body_lin"][idx]) ** 2).sum(axis=-1).mean())
            terms["body_lin_vel"][i] = np.exp(-e_lv / R_STD["body_lin_vel"] ** 2)
            e_av = float(((ref["body_ang"][idx] - st["body_ang"][idx]) ** 2).sum(axis=-1).mean())
            terms["body_ang_vel"][i] = np.exp(-e_av / R_STD["body_ang_vel"] ** 2)

            terms["action_rate"][i] = float(((actions[i] - self.last_action[i]) ** 2).sum())
            if self.joint_ranges is not None:
                qj = d.qpos[7:7 + self.nu]
                lo_v = np.maximum(self.joint_ranges[:, 0] - qj, 0.0).sum()
                hi_v = np.maximum(qj - self.joint_ranges[:, 1], 0.0).sum()
                terms["joint_limit"][i] = float(lo_v + hi_v)
            # 与官方 self_collision_cost 一致：0-4 个子步命中，权重 -10
            terms["self_collision"][i] = float(self_hits)

            # ---- 终止（与 Q1 配置一致）----
            if self.t[i] >= EPISODE_S:
                dones[i] = True
            if abs(ref["body_pos"][anchor_i][2] - st["anchor_pos"][2]) > TERM_ANCHOR_POS_Z:
                dones[i] = True
            ref_g = gravity_from_quat(ref["body_quat"][anchor_i])
            _ori_diff = abs(ref_g[2] - st["gravity"][2])
            if _ori_diff > TERM_ANCHOR_ORI:
                dones[i] = True
            for j in self.ee_idx:
                if abs(st["body_pos"][j][2] - ref["body_pos"][j][2]) > TERM_EE_POS_Z:
                    dones[i] = True

        rewards = (0.5 * terms["root_pos"] + 0.5 * terms["root_ori"]
                   + terms["body_pos"] + terms["body_ori"]
                   + terms["body_lin_vel"] + terms["body_ang_vel"]
                   - 0.1 * terms["action_rate"]
                   - 10.0 * terms["joint_limit"]
                   - 10.0 * terms["self_collision"])
        # 超时终止不给零奖励覆盖：保持本步奖励；nan 环境奖励置零
        rewards[nan_env] = 0.0

        self.last_action = actions.copy()
        anchor_i = self.body_index[self.anchor_id]
        obs = np.zeros((n, OBS_DIM), dtype=np.float32)
        for i in range(n):
            if states[i] is not None:
                obs[i] = self._obs_row(i, states[i], refs[i], anchor_i, self.datas[i])

        # adaptive 采样：统计非超时终止所在 bin，并做 alpha 平滑
        if self.start_mode == "adaptive":
            for i in np.nonzero(dones)[0]:
                mid = int(self.cur_motion[i]) if self.lib is not None else 0
                if self.lib is not None:
                    self.motion_count[mid] += 1.0
                if self.t[i] >= EPISODE_S:
                    continue  # 超时不算失败
                step_idx = int(self.t[i] / (SIM_DT * DECIMATION))
                if self.lib is not None:
                    m_len = self._motion_data(mid)["len"]
                    bin_count = int(m_len // (1.0 / (SIM_DT * DECIMATION))) + 1
                    base = int(self.bin_offsets[mid])
                else:
                    m_len = self.m_len
                    bin_count = self.bin_count
                    base = 0
                b = min(int(step_idx * bin_count // max(m_len, 1)), bin_count - 1)
                self._cur_bin_failed[base + b] += 1.0
                if self.lib is not None:
                    self.motion_fail[mid] += 1.0
            self.bin_failed = (self.adaptive_alpha * self._cur_bin_failed
                               + (1.0 - self.adaptive_alpha) * self.bin_failed)
            self._cur_bin_failed[:] = 0.0

        # 终止环境即刻重置；重置后只补算这些环境的 obs
        for i in np.nonzero(dones)[0]:
            self._reset_one(int(i))
            st = self._robot_state(self.datas[i], int(i))
            ref = self._ref_at(self.t[i], i)
            obs[i] = self._obs_row(int(i), st, ref, anchor_i, self.datas[i])

        infos = {"terms": terms, "nan": nan_env}
        return obs, rewards, dones, infos

    def _obs_row(self, i: int, st: dict, ref: dict, anchor_i: int, d) -> np.ndarray:
        ref_gravity = gravity_from_quat(ref["body_quat"][anchor_i])
        obs = np.concatenate([
            ref["joint_pos"],                                # 22
            ref["joint_vel"],                                # 22
            ref_gravity,                                     # 3
            st["gravity"],                                   # 3
            d.qvel[3:6],                                     # 3 base ang vel
            d.qpos[7:7 + self.nu] - self.default_joint,      # 22
            d.qvel[6:6 + self.nu],                           # 22
            self.last_action[i],                             # 22
        ])
        if self.obs_noise:
            n = self.obs_noise_stds
            obs[44:47] += self.rng.normal(0.0, n[0], 3)     # 参考 anchor 系重力
            obs[47:50] += self.rng.normal(0.0, n[1], 3)     # 投影重力
            obs[50:53] += self.rng.normal(0.0, n[2], 3)     # 基座角速度
            obs[53:75] += self.rng.normal(0.0, n[3], 22)    # 关节位置
            obs[75:97] += self.rng.normal(0.0, n[4], 22)    # 关节速度
        return obs

    def _obs(self) -> np.ndarray:
        """全量观测（评估/调试用）。"""
        anchor_i = self.body_index[self.anchor_id]
        obs = np.zeros((self.nenv, OBS_DIM), dtype=np.float32)
        for i, d in enumerate(self.datas):
            st = self._robot_state(d, i)
            ref = self._ref_at(self.t[i], i)
            obs[i] = self._obs_row(i, st, ref, anchor_i, d)
        return obs


if __name__ == "__main__":
    import time
    env = Q1TrackingEnv(nenv=32)
    act = np.zeros((32, env.nu), dtype=np.float32)
    t0 = time.perf_counter()
    N = 20
    for _ in range(N):
        obs, r, d, info = env.step(act)
    dt = (time.perf_counter() - t0) / N
    print(f"obs dim: {obs.shape[1]}, reward[0]={r[0]:.3f}, done={d.sum()}")
    print("terms[0]:", {k: round(float(v[0]), 3) for k, v in info["terms"].items()})
    print(f"{dt*1000:.0f} ms/env-step @32 envs -> {32/dt:.0f} env-steps/s")