"""Native Q1 环境后处理融合算子：重锚定、奖励与 119 维观测。"""

from __future__ import annotations

import numpy as np
import torch

from ..contracts import (
    CONTROL_DT,
    REWARD_STD,
    REWARD_WEIGHTS,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cann import libdevice

    HAS_TRITON = True
except (ImportError, OSError, RuntimeError):  # pragma: no cover
    HAS_TRITON = False


TERM_NAMES = (
    "root_pos", "root_ori", "body_pos", "body_ori",
    "body_lin_vel", "body_ang_vel", "action_rate",
    "joint_limit", "self_collision",
)


def native_input_shapes(n: int) -> dict[str, tuple[int, ...]]:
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
    return shapes


def native_output_shapes(n: int) -> dict[str, tuple[int, ...]]:
    return {"terms": (n, 9), "reward": (n,), "obs": (n, 119)}


def _quat_mul_np(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = qa
    bw, bx, by, bz = qb
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _quat_inv_np(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_apply_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qw = q[0]
    qv = q[1:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _gravity_np(q: np.ndarray) -> np.ndarray:
    return _quat_apply_np(_quat_inv_np(q), np.array([0.0, 0.0, -1.0]))


def native_step_ops_cpu(
    ref_pos: np.ndarray,
    ref_quat: np.ndarray,
    ref_lin: np.ndarray,
    ref_ang: np.ndarray,
    robot_pos: np.ndarray,
    robot_quat: np.ndarray,
    robot_lin: np.ndarray,
    robot_ang: np.ndarray,
    ref_anchor_pos: np.ndarray,
    ref_anchor_quat: np.ndarray,
    anchor_pos: np.ndarray,
    anchor_quat: np.ndarray,
    joint_pos: np.ndarray,
    robot_joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    robot_joint_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    last_action: np.ndarray,
    actions: np.ndarray,
    default_joint: np.ndarray,
    joint_lower: np.ndarray,
    joint_upper: np.ndarray,
    self_hits: np.ndarray,
    nan_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy 参考实现。"""
    n, b = ref_pos.shape[:2]
    terms = np.zeros((n, len(TERM_NAMES)), dtype=np.float32)
    obs = np.zeros((n, 119), dtype=np.float32)
    default_joint = np.asarray(default_joint)
    joint_lower = np.asarray(joint_lower)
    joint_upper = np.asarray(joint_upper)

    for i in range(n):
        delta_pos = anchor_pos[i].copy()
        delta_pos[2] = ref_anchor_pos[i, 2]
        delta_ori = _quat_mul_np(anchor_quat[i], _quat_inv_np(ref_anchor_quat[i]))
        w, x, y, z = delta_ori
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        delta_ori = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        ref_pos_rel = delta_pos + np.stack([
            _quat_apply_np(delta_ori, ref_pos[i, j] - ref_anchor_pos[i])
            for j in range(b)
        ])
        ref_quat_rel = np.stack([_quat_mul_np(delta_ori, ref_quat[i, j]) for j in range(b)])

        terms[i, 0] = np.exp(-np.sum((ref_anchor_pos[i] - anchor_pos[i]) ** 2) / REWARD_STD["root_pos"] ** 2)
        dot = abs(float(np.dot(ref_anchor_quat[i], anchor_quat[i])))
        terms[i, 1] = np.exp(-(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))) ** 2 / REWARD_STD["root_ori"] ** 2)
        terms[i, 2] = np.exp(-np.mean(np.sum((ref_pos_rel - robot_pos[i]) ** 2, axis=-1)) / REWARD_STD["body_pos"] ** 2)
        dots = np.abs(np.sum(ref_quat_rel * robot_quat[i], axis=-1)).clip(0.0, 1.0)
        terms[i, 3] = np.exp(-np.mean((2.0 * np.arccos(dots)) ** 2) / REWARD_STD["body_ori"] ** 2)
        terms[i, 4] = np.exp(-np.mean(np.sum((ref_lin[i] - robot_lin[i]) ** 2, axis=-1)) / REWARD_STD["body_lin_vel"] ** 2)
        terms[i, 5] = np.exp(-np.mean(np.sum((ref_ang[i] - robot_ang[i]) ** 2, axis=-1)) / REWARD_STD["body_ang_vel"] ** 2)
        terms[i, 6] = np.sum((actions[i] - last_action[i]) ** 2)
        terms[i, 7] = np.maximum(joint_lower - robot_joint_pos[i], 0.0).sum() + np.maximum(robot_joint_pos[i] - joint_upper, 0.0).sum()
        terms[i, 8] = self_hits[i]

        obs[i, 0:22] = joint_pos[i]
        obs[i, 22:44] = joint_vel[i]
        obs[i, 44:47] = _gravity_np(ref_anchor_quat[i])
        obs[i, 47:50] = _gravity_np(anchor_quat[i])
        obs[i, 50:53] = base_ang_vel[i]
        obs[i, 53:75] = robot_joint_pos[i] - default_joint
        obs[i, 75:97] = robot_joint_vel[i]
        obs[i, 97:119] = actions[i]

    reward = sum(REWARD_WEIGHTS[name] * terms[:, idx] for idx, name in enumerate(TERM_NAMES)) * CONTROL_DT
    reward[np.asarray(nan_mask).astype(bool)] = 0.0
    return terms, reward.astype(np.float32), obs


if HAS_TRITON:

    @triton.jit
    def _quat_mul(aw, ax, ay, az, bw, bx, by, bz):
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    @triton.jit
    def _quat_apply(qw, qx, qy, qz, vx, vy, vz):
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        return (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        )

    @triton.jit
    def _gravity(qw, qx, qy, qz):
        return _quat_apply(qw, -qx, -qy, -qz, 0.0, 0.0, -1.0)

    @triton.jit
    def _native_step_kernel(
        ref_pos_ptr, ref_quat_ptr, ref_lin_ptr, ref_ang_ptr,
        robot_pos_ptr, robot_quat_ptr, robot_lin_ptr, robot_ang_ptr,
        ref_anchor_pos_ptr, ref_anchor_quat_ptr,
        anchor_pos_ptr, anchor_quat_ptr,
        joint_pos_ptr, robot_joint_pos_ptr, joint_vel_ptr, robot_joint_vel_ptr, base_ang_vel_ptr,
        last_action_ptr, actions_ptr,
        default_joint_ptr, joint_lower_ptr, joint_upper_ptr,
        self_hits_ptr, nan_mask_ptr,
        terms_ptr, reward_ptr, obs_ptr,
        B: tl.constexpr, NU: tl.constexpr,
    ):
        env = tl.program_id(0)
        rap0 = tl.load(ref_anchor_pos_ptr + env * 3)
        rap1 = tl.load(ref_anchor_pos_ptr + env * 3 + 1)
        rap2 = tl.load(ref_anchor_pos_ptr + env * 3 + 2)
        raq0 = tl.load(ref_anchor_quat_ptr + env * 4)
        raq1 = tl.load(ref_anchor_quat_ptr + env * 4 + 1)
        raq2 = tl.load(ref_anchor_quat_ptr + env * 4 + 2)
        raq3 = tl.load(ref_anchor_quat_ptr + env * 4 + 3)
        ap0 = tl.load(anchor_pos_ptr + env * 3)
        ap1 = tl.load(anchor_pos_ptr + env * 3 + 1)
        ap2 = tl.load(anchor_pos_ptr + env * 3 + 2)
        aq0 = tl.load(anchor_quat_ptr + env * 4)
        aq1 = tl.load(anchor_quat_ptr + env * 4 + 1)
        aq2 = tl.load(anchor_quat_ptr + env * 4 + 2)
        aq3 = tl.load(anchor_quat_ptr + env * 4 + 3)

        dq0, dq1, dq2, dq3 = _quat_mul(aq0, aq1, aq2, aq3, raq0, -raq1, -raq2, -raq3)
        yaw = libdevice.atan2(2.0 * (dq0 * dq3 + dq1 * dq2),
                              1.0 - 2.0 * (dq2 * dq2 + dq3 * dq3))
        dqw = tl.cos(yaw * 0.5)
        dqz = tl.sin(yaw * 0.5)

        acc_bp = 0.0
        acc_bo = 0.0
        acc_bl = 0.0
        acc_ba = 0.0
        for body in tl.static_range(B):
            base3 = (env * B + body) * 3
            base4 = (env * B + body) * 4
            rp0 = tl.load(ref_pos_ptr + base3)
            rp1 = tl.load(ref_pos_ptr + base3 + 1)
            rp2 = tl.load(ref_pos_ptr + base3 + 2)
            rq0 = tl.load(ref_quat_ptr + base4)
            rq1 = tl.load(ref_quat_ptr + base4 + 1)
            rq2 = tl.load(ref_quat_ptr + base4 + 2)
            rq3 = tl.load(ref_quat_ptr + base4 + 3)
            qp0 = tl.load(robot_pos_ptr + base3)
            qp1 = tl.load(robot_pos_ptr + base3 + 1)
            qp2 = tl.load(robot_pos_ptr + base3 + 2)
            qq0 = tl.load(robot_quat_ptr + base4)
            qq1 = tl.load(robot_quat_ptr + base4 + 1)
            qq2 = tl.load(robot_quat_ptr + base4 + 2)
            qq3 = tl.load(robot_quat_ptr + base4 + 3)
            rl0 = tl.load(ref_lin_ptr + base3)
            rl1 = tl.load(ref_lin_ptr + base3 + 1)
            rl2 = tl.load(ref_lin_ptr + base3 + 2)
            ql0 = tl.load(robot_lin_ptr + base3)
            ql1 = tl.load(robot_lin_ptr + base3 + 1)
            ql2 = tl.load(robot_lin_ptr + base3 + 2)
            ra0 = tl.load(ref_ang_ptr + base3)
            ra1 = tl.load(ref_ang_ptr + base3 + 1)
            ra2 = tl.load(ref_ang_ptr + base3 + 2)
            qa0 = tl.load(robot_ang_ptr + base3)
            qa1 = tl.load(robot_ang_ptr + base3 + 1)
            qa2 = tl.load(robot_ang_ptr + base3 + 2)

            rot0, rot1, rot2 = _quat_apply(dqw, 0.0, 0.0, dqz,
                                          rp0 - rap0, rp1 - rap1, rp2 - rap2)
            relp0 = ap0 + rot0
            relp1 = ap1 + rot1
            relp2 = rap2 + rot2
            relq0, relq1, relq2, relq3 = _quat_mul(
                dqw, 0.0, 0.0, dqz, rq0, rq1, rq2, rq3
            )
            dp0 = relp0 - qp0
            dp1 = relp1 - qp1
            dp2 = relp2 - qp2
            acc_bp += dp0 * dp0 + dp1 * dp1 + dp2 * dp2
            dot = tl.abs(relq0 * qq0 + relq1 * qq1 + relq2 * qq2 + relq3 * qq3)
            dot = tl.minimum(tl.maximum(dot, 0.0), 1.0)
            ang = 2.0 * libdevice.acos(dot)
            acc_bo += ang * ang
            dl0 = rl0 - ql0
            dl1 = rl1 - ql1
            dl2 = rl2 - ql2
            acc_bl += dl0 * dl0 + dl1 * dl1 + dl2 * dl2
            da0 = ra0 - qa0
            da1 = ra1 - qa1
            da2 = ra2 - qa2
            acc_ba += da0 * da0 + da1 * da1 + da2 * da2

        root_dp0 = rap0 - ap0
        root_dp1 = rap1 - ap1
        root_dp2 = rap2 - ap2
        root_pos = tl.exp(-(root_dp0 * root_dp0 + root_dp1 * root_dp1 + root_dp2 * root_dp2) / (0.3 * 0.3))
        root_dot = tl.abs(raq0 * aq0 + raq1 * aq1 + raq2 * aq2 + raq3 * aq3)
        root_dot = tl.minimum(tl.maximum(root_dot, 0.0), 1.0)
        root_angle = 2.0 * libdevice.acos(root_dot)
        root_ori = tl.exp(-(root_angle * root_angle) / (0.4 * 0.4))
        body_pos = tl.exp(-(acc_bp / B) / (0.3 * 0.3))
        body_ori = tl.exp(-(acc_bo / B) / (0.4 * 0.4))
        body_lin = tl.exp(-(acc_bl / B) / (1.0 * 1.0))
        body_ang = tl.exp(-(acc_ba / B) / (3.14 * 3.14))

        action_rate = 0.0
        joint_limit = 0.0
        for joint in tl.static_range(NU):
            jp = tl.load(joint_pos_ptr + env * NU + joint)
            rjp = tl.load(robot_joint_pos_ptr + env * NU + joint)
            jv = tl.load(joint_vel_ptr + env * NU + joint)
            rjv = tl.load(robot_joint_vel_ptr + env * NU + joint)
            la = tl.load(last_action_ptr + env * NU + joint)
            ac = tl.load(actions_ptr + env * NU + joint)
            dj = tl.load(default_joint_ptr + joint)
            lo = tl.load(joint_lower_ptr + joint)
            hi = tl.load(joint_upper_ptr + joint)
            action_rate += (ac - la) * (ac - la)
            joint_limit += tl.maximum(lo - rjp, 0.0) + tl.maximum(rjp - hi, 0.0)
            tl.store(obs_ptr + env * 119 + joint, jp)
            tl.store(obs_ptr + env * 119 + 22 + joint, jv)
            tl.store(obs_ptr + env * 119 + 53 + joint, rjp - dj)
            tl.store(obs_ptr + env * 119 + 75 + joint, rjv)
            tl.store(obs_ptr + env * 119 + 97 + joint, ac)

        hits = tl.load(self_hits_ptr + env)
        tl.store(terms_ptr + env * 9, root_pos)
        tl.store(terms_ptr + env * 9 + 1, root_ori)
        tl.store(terms_ptr + env * 9 + 2, body_pos)
        tl.store(terms_ptr + env * 9 + 3, body_ori)
        tl.store(terms_ptr + env * 9 + 4, body_lin)
        tl.store(terms_ptr + env * 9 + 5, body_ang)
        tl.store(terms_ptr + env * 9 + 6, action_rate)
        tl.store(terms_ptr + env * 9 + 7, joint_limit)
        tl.store(terms_ptr + env * 9 + 8, hits)
        reward = (0.5 * root_pos + 0.5 * root_ori + body_pos + body_ori
                  + body_lin + body_ang - 0.1 * action_rate
                  - 10.0 * joint_limit - 10.0 * hits) * 0.02
        nan_mask = tl.load(nan_mask_ptr + env)
        reward = tl.where(nan_mask != 0, 0.0, reward)
        tl.store(reward_ptr + env, reward)

        rg0, rg1, rg2 = _gravity(raq0, raq1, raq2, raq3)
        qg0, qg1, qg2 = _gravity(aq0, aq1, aq2, aq3)
        tl.store(obs_ptr + env * 119 + 44, rg0)
        tl.store(obs_ptr + env * 119 + 45, rg1)
        tl.store(obs_ptr + env * 119 + 46, rg2)
        tl.store(obs_ptr + env * 119 + 47, qg0)
        tl.store(obs_ptr + env * 119 + 48, qg1)
        tl.store(obs_ptr + env * 119 + 49, qg2)
        tl.store(obs_ptr + env * 119 + 50, tl.load(base_ang_vel_ptr + env * 3))
        tl.store(obs_ptr + env * 119 + 51, tl.load(base_ang_vel_ptr + env * 3 + 1))
        tl.store(obs_ptr + env * 119 + 52, tl.load(base_ang_vel_ptr + env * 3 + 2))


def native_step_ops_npu(
    inputs: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    if not HAS_TRITON:
        raise RuntimeError("triton 未安装")
    first = inputs["ref_pos"]
    n, b = first.shape[:2]
    if b != 14:
        raise ValueError(f"native_step kernel 仅支持 14 body，实际 {b}")
    if out is None:
        out = {
            "terms": torch.empty((n, 9), dtype=torch.float32, device=first.device),
            "reward": torch.empty((n,), dtype=torch.float32, device=first.device),
            "obs": torch.empty((n, 119), dtype=torch.float32, device=first.device),
        }
    _native_step_kernel[(n,)](
        inputs["ref_pos"], inputs["ref_quat"], inputs["ref_lin"], inputs["ref_ang"],
        inputs["robot_pos"], inputs["robot_quat"], inputs["robot_lin"], inputs["robot_ang"],
        inputs["ref_anchor_pos"], inputs["ref_anchor_quat"],
        inputs["anchor_pos"], inputs["anchor_quat"],
        inputs["joint_pos"], inputs["robot_joint_pos"], inputs["joint_vel"],
        inputs["robot_joint_vel"], inputs["base_ang_vel"],
        inputs["last_action"], inputs["actions"],
        inputs["default_joint"], inputs["joint_lower"], inputs["joint_upper"],
        inputs["self_hits"], inputs["nan_mask"],
        out["terms"], out["reward"], out["obs"],
        B=b, NU=22,
    )
    return out


def _random_inputs(n: int, b: int = 14, device: str = "npu:0") -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(0)
    def arr(shape):
        return torch.as_tensor(rng.standard_normal(shape).astype(np.float32), device=device)
    quat = arr((n, b, 4))
    quat = quat / quat.norm(dim=-1, keepdim=True)
    anchor_quat = arr((n, 4))
    anchor_quat = anchor_quat / anchor_quat.norm(dim=-1, keepdim=True)
    ref_anchor_quat = arr((n, 4))
    ref_anchor_quat = ref_anchor_quat / ref_anchor_quat.norm(dim=-1, keepdim=True)
    return {
        "ref_pos": arr((n, b, 3)), "ref_quat": quat,
        "ref_lin": arr((n, b, 3)), "ref_ang": arr((n, b, 3)),
        "robot_pos": arr((n, b, 3)), "robot_quat": quat + 0.01,
        "robot_lin": arr((n, b, 3)), "robot_ang": arr((n, b, 3)),
        "ref_anchor_pos": arr((n, 3)), "ref_anchor_quat": ref_anchor_quat,
        "anchor_pos": arr((n, 3)), "anchor_quat": anchor_quat,
        "joint_pos": arr((n, 22)), "robot_joint_pos": arr((n, 22)),
        "joint_vel": arr((n, 22)), "robot_joint_vel": arr((n, 22)),
        "base_ang_vel": arr((n, 3)), "last_action": arr((n, 22)),
        "actions": arr((n, 22)),
        "default_joint": torch.zeros(22, device=device),
        "joint_lower": torch.full((22,), -1.0, device=device),
        "joint_upper": torch.full((22,), 1.0, device=device),
        "self_hits": torch.randint(0, 5, (n,), device=device).float(),
        "nan_mask": torch.zeros(n, device=device),
    }


def benchmark_native_ops(n: int = 64, iters: int = 100) -> dict:
    import time

    inputs = _random_inputs(n)
    cpu_inputs = {key: value.cpu().numpy() for key, value in inputs.items()}
    cpu_terms, cpu_reward, cpu_obs = native_step_ops_cpu(**cpu_inputs)
    npu_outputs = native_step_ops_npu(inputs)
    torch.npu.synchronize()
    errors = {
        "terms": float(np.abs(cpu_terms - npu_outputs["terms"].cpu().numpy()).max()),
        "reward": float(np.abs(cpu_reward - npu_outputs["reward"].cpu().numpy()).max()),
        "obs": float(np.abs(cpu_obs - npu_outputs["obs"].cpu().numpy()).max()),
    }

    start = time.perf_counter()
    for _ in range(iters):
        native_step_ops_cpu(**cpu_inputs)
    cpu_ms = (time.perf_counter() - start) * 1000 / iters

    start = time.perf_counter()
    for _ in range(iters):
        native_step_ops_npu(inputs)
    torch.npu.synchronize()
    npu_ms = (time.perf_counter() - start) * 1000 / iters
    return {**errors, "cpu_ms": cpu_ms, "npu_ms": npu_ms, "speedup": cpu_ms / npu_ms}


if __name__ == "__main__":
    print(benchmark_native_ops())
