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

import mujoco
import numpy as np

from ..contracts import (
    ACT_DIM,
    ACTION_SCALE,
    BODY_NAMES,
    CONTROL_DT,
    DECIMATION,
    DEFAULT_JOINT_POS,
    EE_BODIES,
    EPISODE_S,
    OBS_DIM,
    REWARD_STD,
    REWARD_WEIGHTS,
    SIM_DT,
    TERM_ANCHOR_ORI,
    TERM_ANCHOR_POS_Z,
    TERM_EE_POS_Z,
)
from .math_utils import (
    gravity_from_quat,
    quat_apply_batch,
    quat_error_magnitude,
    quat_inv,
    quat_mul,
    quat_mul_batch,
    quat_unique,
    yaw_quat,
)
from .motion_library import MotionLibrary
from .q1_model import (
    ANCHOR_BODY,
    MOTION,
    XML,
    actuator_gains,
    build_q1_model,
)

# 兼容旧导入名；权威定义已迁移到 q1_ascend.contracts。
R_STD = REWARD_STD
NU = ACT_DIM


class Q1TrackingEnv:
    """单进程批量环境：nenv 个独立 MjData 同步步进，逐环境自动重置。"""

    def __init__(self, nenv: int, seed: int = 0, joint_noise: float = 0.1,
                 start_mode: str = "uniform", obs_noise: bool = False,
                 act_delay_max: int = 0, motion_library: str | None = None,
                 motion_file: str | None = None, auto_reset: bool = True,
                 post_device: str | None = None, physics_backend: str = "python",
                 cpp_threads: int = 8):
        if physics_backend not in {"python", "cpp"}:
            raise ValueError("physics_backend 必须为 python 或 cpp")
        if cpp_threads < 1:
            raise ValueError("cpp_threads 必须 >= 1")
        self.model = build_q1_model(XML)
        self.physics_backend = physics_backend
        self.cpp_threads = cpp_threads
        self.post_device = post_device
        self.motion_file = motion_file or MOTION
        self.auto_reset = bool(auto_reset)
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

        self.nu = ACT_DIM                  # 策略动作维度
        self.model_nu = m.nu               # 22 motor + 22 position actuator
        self.nq = m.nq                      # 29
        self.anchor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ANCHOR_BODY)
        self.terrain_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "terrain")
        self.all_body_ids = [i for i in range(1, m.nbody) if i != self.terrain_body_id]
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

        # 官方 BuiltinPositionActuator 的增益与 armature 已在 build_q1_model 中设置。
        g = np.array([actuator_gains(n) for n in hinge_names])
        self.kp, self.kd, self.effort = g[:, 0], g[:, 1], g[:, 2]
        self.pos_act_ids = np.array([
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in hinge_names
        ], dtype=np.int64)
        if np.any(self.pos_act_ids < 0):
            raise RuntimeError("position actuator 未完整创建")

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
        self.robot_geom_mask = (m.geom_bodyid != 0) & (m.geom_bodyid != self.terrain_body_id)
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
        self._dec_arange = np.arange(DECIMATION)
        self._vel_buf = np.zeros(6)
        if self.post_device is not None:
            import torch
            import torch_npu  # noqa: F401

            from ..kernels.native_ops import HAS_TRITON

            if not HAS_TRITON or not torch.npu.is_available():
                raise RuntimeError("post_device 需要可用的 Triton Ascend 与 NPU")
            if self.joint_ranges is None:
                raise RuntimeError("NPU 后处理需要关节限位")
            n = nenv
            shapes = {
                "ref_pos": (n, 14, 3), "ref_quat": (n, 14, 4),
                "ref_lin": (n, 14, 3), "ref_ang": (n, 14, 3),
                "robot_pos": (n, 14, 3), "robot_quat": (n, 14, 4),
                "robot_lin": (n, 14, 3), "robot_ang": (n, 14, 3),
                "ref_anchor_pos": (n, 3), "ref_anchor_quat": (n, 4),
                "anchor_pos": (n, 3), "anchor_quat": (n, 4),
                "joint_pos": (n, 22), "robot_joint_pos": (n, 22),
                "joint_vel": (n, 22), "robot_joint_vel": (n, 22),
                "base_ang_vel": (n, 3), "last_action": (n, 22),
                "actions": (n, 22), "self_hits": (n,), "nan_mask": (n,),
            }
            shapes["default_joint"] = (22,)
            shapes["joint_lower"] = (22,)
            shapes["joint_upper"] = (22,)

            def packed_views(shape_map, device):
                size = sum(int(np.prod(shape)) for shape in shape_map.values())
                buffer = torch.empty(size, dtype=torch.float32, device=device)
                views = {}
                offset = 0
                for name, shape in shape_map.items():
                    count = int(np.prod(shape))
                    views[name] = buffer[offset:offset + count].view(shape)
                    offset += count
                return buffer, views

            self._npu_packed_input, self._npu_inputs = packed_views(shapes, self.post_device)
            self._npu_cpu_input_buffer = np.empty(self._npu_packed_input.numel(), dtype=np.float32)
            self._npu_cpu_inputs = {}
            cpu_offset = 0
            for name, shape in shapes.items():
                count = int(np.prod(shape))
                self._npu_cpu_inputs[name] = self._npu_cpu_input_buffer[cpu_offset:cpu_offset + count].reshape(shape)
                cpu_offset += count
            self._npu_cpu_inputs["default_joint"][:] = self.default_joint
            self._npu_cpu_inputs["joint_lower"][:] = self.joint_ranges[:, 0]
            self._npu_cpu_inputs["joint_upper"][:] = self.joint_ranges[:, 1]
            self._npu_packed_input.copy_(torch.from_numpy(self._npu_cpu_input_buffer))

            output_shapes = {
                "terms": (n, 9),
                "reward": (n,),
                "obs": (n, OBS_DIM),
            }
            self._npu_packed_output, self._npu_outputs = packed_views(output_shapes, self.post_device)
            self._npu_cpu_output_buffer = np.empty(self._npu_packed_output.numel(), dtype=np.float32)
            self._npu_cpu_outputs = {}
            cpu_offset = 0
            for name, shape in output_shapes.items():
                count = int(np.prod(shape))
                self._npu_cpu_outputs[name] = self._npu_cpu_output_buffer[cpu_offset:cpu_offset + count].reshape(shape)
                cpu_offset += count
        self.reset_all()

    # ---------------- motion 初始化 ----------------
    def _init_single_motion(self) -> None:
        """单文件路径（对标/评估用）：Q1_MOTION 指向一个 mjlab npz。"""
        md = np.load(self.motion_file)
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

    def reference_at(self, i: int) -> dict:
        """返回第 i 个环境当前控制步的参考帧（公共评估接口）。"""
        return self._ref_at(self.t[i], i)

    def set_motion_file(self, path: str) -> None:
        """切换单动作参考文件并重置环境。"""
        if self.lib is not None:
            raise ValueError("多动作库模式不能切换单 motion 文件")
        self.motion_file = str(path)
        self._init_single_motion()
        self.reset_all()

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

    def relative_reference(self, i: int, st: dict | None = None,
                           ref: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """返回官方 MotionCommand 语义的重锚定参考 body 位姿。"""
        if st is None:
            st = self._robot_state(self.datas[i], i)
        if ref is None:
            ref = self.reference_at(i)
        anchor_i = self.body_index[self.anchor_id]
        delta_pos = st["anchor_pos"].copy()
        delta_pos[2] = ref["body_pos"][anchor_i][2]
        delta_ori = yaw_quat(quat_mul(st["anchor_quat"], quat_inv(ref["body_quat"][anchor_i])))
        idx = self.cmd_body_idx
        ref_pos_b = ref["body_pos"][idx] - ref["body_pos"][anchor_i]
        body_pos_rel = delta_pos + quat_apply_batch(delta_ori, ref_pos_b)
        body_quat_rel = quat_mul_batch(delta_ori, ref["body_quat"][idx])
        return body_pos_rel, body_quat_rel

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
        d.ctrl.fill(0.0)
        d.ctrl[self.pos_act_ids] = self.default_joint
        mujoco.mj_forward(self.model, d)
        # 官方 mjlab 在 reset 结束时会把 command 推进一个控制步；物理状态仍来自 t0。
        self.t[i] = t0 + CONTROL_DT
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

    def _control_targets(self, actions: np.ndarray, active_ids: np.ndarray) -> np.ndarray:
        """Build per-substep absolute actuator targets and advance delay history."""
        targets = np.empty((len(active_ids), DECIMATION, self.nu), dtype=np.float64)
        for row, i in enumerate(active_ids):
            q_des = self.default_joint + actions[i] * ACTION_SCALE
            if self.act_delay_max <= 0:
                targets[row] = q_des
                continue
            lags_step = self.rng.integers(
                0, self._act_len, size=(DECIMATION, len(self._act_group_ids))
            )
            if not self._act_filled[i]:
                self._act_hist[i, :, :] = q_des
                self._act_filled[i] = True
            p0 = int(self._act_ptr[i])
            length = self._act_len
            steps = self._dec_arange
            lags_all = lags_step[:, self._act_group]
            rows = (p0 + steps[:, None] - lags_all) % length
            written = ((steps[:, None] - lags_all) % length) <= steps[:, None]
            old_values = self._act_hist[i][rows, self._nu_idx]
            targets[row] = np.where(written, q_des, old_values)
            self._act_hist[i, (p0 + steps) % length] = q_des
            self._act_ptr[i] = (p0 + DECIMATION) % length
        return targets

    # ---------------- step ----------------
    def step(
        self,
        actions: np.ndarray,
        active_mask: np.ndarray | None = None,
        defer_postprocess: bool = False,
        npu_input_views: dict[str, np.ndarray] | None = None,
        reset_obs_out: np.ndarray | None = None,
        noise_out: np.ndarray | None = None,
    ):
        """actions: (nenv, nu) -> obs, rewards, dones, infos。

        active_mask=False 的环境保持物理/参考时间不变，返回零奖励、零终止和
        零奖励项；其观测为当前状态的无噪声观测。评估阶段用它跳过已结束环境。
        defer_postprocess 用于主进程集中 NPU 后处理：worker 只写 packed 输入。
        """
        if defer_postprocess and (
            npu_input_views is None or reset_obs_out is None or noise_out is None
        ):
            raise ValueError(
                "defer_postprocess 需要 npu_input_views、reset_obs_out 与 noise_out"
            )
        if defer_postprocess and self.post_device is not None:
            raise ValueError("defer_postprocess 不能与 worker NPU 后处理同时启用")
        n = self.nenv
        if active_mask is None:
            active_ids = np.arange(n)
            active = np.ones(n, dtype=bool)
        else:
            active = np.asarray(active_mask)
            if active.shape != (n,) or active.dtype != np.dtype(bool):
                raise ValueError(f"active_mask 必须为 ({n},) bool 数组")
            active_ids = np.nonzero(active)[0]
        anchor_i = self.body_index[self.anchor_id]
        rewards = np.zeros(n)
        dones = np.zeros(n, dtype=bool)
        timeouts = np.zeros(n, dtype=bool)
        terms = {k: np.zeros(n) for k in
                 ("root_pos", "root_ori", "body_pos", "body_ori",
                  "body_lin_vel", "body_ang_vel", "action_rate",
                  "joint_limit", "self_collision")}
        nan_env = np.zeros(n, dtype=bool)
        self_hits_all = np.zeros(n, dtype=np.float32)
        states = [None] * n
        refs = [None] * n

        # ---- 热路径常量提升 ----
        model = self.model
        mj_step = mujoco.mj_step
        contact_force = mujoco.mj_contactForce
        robot_mask = self.robot_geom_mask
        force_buf = self._force_buf
        force_thresh_sq = 100.0

        def finalize_env(i: int, self_hits: float) -> None:
            d = self.datas[i]
            self.t[i] += CONTROL_DT
            ref = self._ref_at(self.t[i], i)
            self_hits_all[i] = self_hits
            if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
                nan_env[i] = True
                dones[i] = True
                return
            st = self._robot_state(d, i)
            states[i] = st
            refs[i] = ref

            if not defer_postprocess and self.post_device is None:
                idx = self.cmd_body_idx
                body_pos_rel, body_quat_rel = self.relative_reference(i, st, ref)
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
                terms["self_collision"][i] = float(self_hits)

            if self.t[i] >= EPISODE_S:
                dones[i] = True
                timeouts[i] = True
            if abs(ref["body_pos"][anchor_i][2] - st["anchor_pos"][2]) > TERM_ANCHOR_POS_Z:
                dones[i] = True
            ref_g = gravity_from_quat(ref["body_quat"][anchor_i])
            gravity_dot = float(np.clip(np.dot(ref_g, st["gravity"]), -1.0, 1.0))
            if float(np.arccos(gravity_dot)) > TERM_ANCHOR_ORI:
                dones[i] = True
            for j in self.ee_idx:
                if abs(st["body_pos"][j][2] - ref["body_pos"][j][2]) > TERM_EE_POS_Z:
                    dones[i] = True

        if self.physics_backend == "cpp":
            if active_ids.size:
                from ..physics.rollout import step_control_batch_cpp

                targets = self._control_targets(actions, active_ids)
                result = step_control_batch_cpp(
                    model,
                    [self.datas[i] for i in active_ids],
                    targets,
                    self.pos_act_ids,
                    np.asarray(self.all_body_ids),
                    self.robot_geom_mask,
                    force_threshold_sq=force_thresh_sq,
                    threads=min(self.cpp_threads, len(active_ids)),
                )
                self_hits_all[active_ids] = result["self_hits"]
                for i in active_ids:
                    finalize_env(int(i), self_hits_all[i])
        else:
            targets = self._control_targets(actions, active_ids)
            for row, i in enumerate(active_ids):
                d = self.datas[i]
                self_hits = 0
                for k in range(DECIMATION):
                    d.ctrl.fill(0.0)
                    d.ctrl[self.pos_act_ids] = targets[row, k]
                    mj_step(model, d)
                    if k >= DECIMATION - 4:
                        ncon = d.ncon
                        if ncon:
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
                finalize_env(int(i), self_hits)

        if defer_postprocess:
            obs = np.zeros((n, OBS_DIM), dtype=np.float32)
            self._pack_npu_inputs(
                actions, states, refs, nan_env, self_hits_all, npu_input_views
            )
            if self.obs_noise:
                noise = self.obs_noise_stds
                for i in active_ids:
                    if states[i] is None:
                        continue
                    noise_out[i, 44:47] = self.rng.normal(0.0, noise[0], 3)
                    noise_out[i, 47:50] = self.rng.normal(0.0, noise[1], 3)
                    noise_out[i, 50:53] = self.rng.normal(0.0, noise[2], 3)
                    noise_out[i, 53:75] = self.rng.normal(0.0, noise[3], 22)
                    noise_out[i, 75:97] = self.rng.normal(0.0, noise[4], 22)
            self.last_action[active] = actions[active]
        elif self.post_device is not None:
            terms, rewards, obs = self._postprocess_npu(
                actions, states, refs, nan_env, self_hits_all
            )
            self.last_action[active] = actions[active]
        else:
            rewards = (
                REWARD_WEIGHTS["root_pos"] * terms["root_pos"]
                + REWARD_WEIGHTS["root_ori"] * terms["root_ori"]
                + REWARD_WEIGHTS["body_pos"] * terms["body_pos"]
                + REWARD_WEIGHTS["body_ori"] * terms["body_ori"]
                + REWARD_WEIGHTS["body_lin_vel"] * terms["body_lin_vel"]
                + REWARD_WEIGHTS["body_ang_vel"] * terms["body_ang_vel"]
                + REWARD_WEIGHTS["action_rate"] * terms["action_rate"]
                + REWARD_WEIGHTS["joint_limit"] * terms["joint_limit"]
                + REWARD_WEIGHTS["self_collision"] * terms["self_collision"]
            )
            # 与 mjlab RewardManager 一致：控制步奖励按 dt=0.02s 缩放。
            rewards *= CONTROL_DT
            rewards[nan_env] = 0.0
            self.last_action[active] = actions[active]
            obs = np.zeros((n, OBS_DIM), dtype=np.float32)
            for i in active_ids:
                if states[i] is not None:
                    self._obs_row(i, states[i], refs[i], anchor_i, self.datas[i], out=obs[i])

        inactive_ids = np.nonzero(~active)[0]
        rewards[inactive_ids] = 0.0
        for values in terms.values():
            values[inactive_ids] = 0.0
        for i in inactive_ids:
            st = self._robot_state(self.datas[i], i)
            ref = self._ref_at(self.t[i], i)
            self._obs_row(i, st, ref, anchor_i, self.datas[i], out=obs[i], add_noise=False)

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

        # 终止环境按配置重置；评估时可关闭以读取终止前状态。
        if self.auto_reset:
            for i in np.nonzero(dones)[0]:
                self._reset_one(int(i))
                st = self._robot_state(self.datas[i], int(i))
                ref = self._ref_at(self.t[i], i)
                target_obs = reset_obs_out if defer_postprocess else obs
                self._obs_row(int(i), st, ref, anchor_i, self.datas[i], out=target_obs[i])

        infos = {"terms": terms, "nan": nan_env, "time_outs": timeouts}
        return obs, rewards, dones, infos

    def _pack_npu_inputs(self, actions, states, refs, nan_env, self_hits, cpu):
        """Fill native_ops packed input views without launching an NPU kernel."""
        n = self.nenv
        for name in (
            "ref_pos", "ref_quat", "ref_lin", "ref_ang",
            "robot_pos", "robot_quat", "robot_lin", "robot_ang",
            "ref_anchor_pos", "ref_anchor_quat", "anchor_pos", "anchor_quat",
            "joint_pos", "robot_joint_pos", "joint_vel", "robot_joint_vel",
            "base_ang_vel", "last_action", "actions", "self_hits", "nan_mask",
        ):
            cpu[name].fill(0.0)
        cpu["nan_mask"][:] = nan_env
        idx = np.asarray(self.cmd_body_idx)
        anchor_i = self.body_index[self.anchor_id]
        for i in range(n):
            if states[i] is None:
                continue
            st = states[i]
            ref = refs[i]
            cpu["ref_pos"][i] = ref["body_pos"][idx]
            cpu["ref_quat"][i] = ref["body_quat"][idx]
            cpu["ref_lin"][i] = ref["body_lin"][idx]
            cpu["ref_ang"][i] = ref["body_ang"][idx]
            cpu["robot_pos"][i] = st["body_pos"][idx]
            cpu["robot_quat"][i] = st["body_quat"][idx]
            cpu["robot_lin"][i] = st["body_lin"][idx]
            cpu["robot_ang"][i] = st["body_ang"][idx]
            cpu["ref_anchor_pos"][i] = ref["body_pos"][anchor_i]
            cpu["ref_anchor_quat"][i] = ref["body_quat"][anchor_i]
            cpu["anchor_pos"][i] = st["anchor_pos"]
            cpu["anchor_quat"][i] = st["anchor_quat"]
            cpu["joint_pos"][i] = ref["joint_pos"]
            cpu["robot_joint_pos"][i] = self.datas[i].qpos[7:7 + self.nu]
            cpu["joint_vel"][i] = ref["joint_vel"]
            cpu["robot_joint_vel"][i] = self.datas[i].qvel[6:6 + self.nu]
            cpu["base_ang_vel"][i] = self.datas[i].qvel[3:6]
            cpu["last_action"][i] = self.last_action[i]
            cpu["actions"][i] = actions[i]
            cpu["self_hits"][i] = self_hits[i]

    def _postprocess_npu(self, actions, states, refs, nan_env, self_hits):
        import torch

        from ..kernels.native_ops import TERM_NAMES, native_step_ops_npu

        n = self.nenv
        cpu = self._npu_cpu_inputs
        self._pack_npu_inputs(actions, states, refs, nan_env, self_hits, cpu)

        # 常驻 staging + 单次 H2D；kernel 使用 packed buffer 上的连续视图。
        self._npu_packed_input.copy_(torch.from_numpy(self._npu_cpu_input_buffer))
        native_step_ops_npu(self._npu_inputs, out=self._npu_outputs)
        # 单次 D2H，再拆分 terms/reward/obs 视图。
        self._npu_cpu_output_buffer[:] = self._npu_packed_output.cpu().numpy()
        terms_array = self._npu_cpu_outputs["terms"]
        reward = self._npu_cpu_outputs["reward"].copy()
        obs = self._npu_cpu_outputs["obs"].copy()
        obs[nan_env] = 0.0
        if self.obs_noise:
            noise = self.obs_noise_stds
            for i in range(n):
                if states[i] is None:
                    continue
                obs[i, 44:47] += self.rng.normal(0.0, noise[0], 3)
                obs[i, 47:50] += self.rng.normal(0.0, noise[1], 3)
                obs[i, 50:53] += self.rng.normal(0.0, noise[2], 3)
                obs[i, 53:75] += self.rng.normal(0.0, noise[3], 22)
                obs[i, 75:97] += self.rng.normal(0.0, noise[4], 22)
        terms = {name: terms_array[:, index].copy() for index, name in enumerate(TERM_NAMES)}
        return terms, reward, obs

    def _obs_row(self, i: int, st: dict, ref: dict, anchor_i: int, d,
                 out: np.ndarray | None = None, add_noise: bool = True) -> np.ndarray:
        ref_gravity = gravity_from_quat(ref["body_quat"][anchor_i])
        if out is None:
            out = np.empty(OBS_DIM, dtype=np.float32)
        out[0:22] = ref["joint_pos"]
        out[22:44] = ref["joint_vel"]
        out[44:47] = ref_gravity
        out[47:50] = st["gravity"]
        out[50:53] = d.qvel[3:6]
        out[53:75] = d.qpos[7:7 + self.nu] - self.default_joint
        out[75:97] = d.qvel[6:6 + self.nu]
        out[97:119] = self.last_action[i]
        if self.obs_noise and add_noise:
            n = self.obs_noise_stds
            out[44:47] += self.rng.normal(0.0, n[0], 3)
            out[47:50] += self.rng.normal(0.0, n[1], 3)
            out[50:53] += self.rng.normal(0.0, n[2], 3)
            out[53:75] += self.rng.normal(0.0, n[3], 22)
            out[75:97] += self.rng.normal(0.0, n[4], 22)
        return out

    def close(self) -> None:
        """释放环境资源；当前原生 MuJoCo 对象由 GC 回收。"""

    def _obs(self) -> np.ndarray:
        """全量观测（评估/调试用）。"""
        anchor_i = self.body_index[self.anchor_id]
        obs = np.zeros((self.nenv, OBS_DIM), dtype=np.float32)
        for i, d in enumerate(self.datas):
            st = self._robot_state(d, i)
            ref = self._ref_at(self.t[i], i)
            self._obs_row(i, st, ref, anchor_i, d, out=obs[i])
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