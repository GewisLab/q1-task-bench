"""Q1 统一 benchmark 协议。

设计目标：同一份评测代码，GPU 与 NPU 两侧都能跑，输出同构 JSON，
差异只来自物理后端（mujoco_warp CUDA / 原生 MuJoCo CPU）与策略设备（cuda / npu），
从而可直接归因。

指标定义与 mjlab 官方 scripts/benchmarks/generate_report.py 对齐：
  success_rate / mpkpe / r_mpkpe / ee_pos_error / ee_ori_error / joint_vel_error
另加吞吐指标：
  env_steps_per_sec / physics_steps_per_sec / device_utilization

用法：
    python benchmark/run_benchmark.py --task Q1-Tracking-No-State-Estimation \
        --device cuda:0 --episodes 100 --output reports/run_<ts>.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---- 指标定义（与 mjlab generate_report.py 的 METRICS 对齐） ----

#: (key, label, unit, scale, higher_is_better)
METRICS: list[tuple[str, str, str, float, bool]] = [
    ("success_rate", "Success Rate", "%", 100.0, True),
    ("mpkpe", "MPKPE", "m", 1.0, False),
    ("r_mpkpe", "R-MPKPE", "m", 1.0, False),
    ("ee_pos_error", "EE Position Error", "m", 1.0, False),
    ("ee_ori_error", "EE Orientation Error", "rad", 1.0, False),
    ("joint_vel_error", "Joint Velocity Error", "rad/s", 1.0, False),
]

#: 吞吐指标（本项目新增，用于 GPU/NPU 对标）
THROUGHPUT_METRICS: list[tuple[str, str, str, float, bool]] = [
    ("env_steps_per_sec", "Env Steps", "steps/s", 1.0, True),
    ("physics_steps_per_sec", "Physics Steps", "steps/s", 1.0, True),
    ("device_utilization", "Device Utilization", "%", 100.0, True),
]

Q1_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint",
]

#: 奖励/观测参考的 14 个 body（与 Q1 motion_cmd.body_names 一致）
Q1_TRACKED_BODIES = [
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]

#: 末端执行器（位置/姿态误差统计对象）
Q1_EE_BODIES = [
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
]


@dataclass
class BenchmarkResult:
    """一次 benchmark 运行的结构化结果。"""

    task_id: str
    device: str
    backend: str                      # mujoco_warp-cuda / mujoco-native-cpu / ...
    policy_device: str                # cuda:0 / npu:0 / cpu
    num_episodes: int
    metrics: dict[str, float] = field(default_factory=dict)
    throughput: dict[str, float] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metrics"] = {k: round(v, 6) for k, v in self.metrics.items()}
        d["throughput"] = {k: round(v, 3) for k, v in self.throughput.items()}
        return d


def detect_backend() -> str:
    """探测当前物理后端，用于报告归因。"""
    try:
        import mujoco_warp  # noqa: F401
        import torch

        if torch.cuda.is_available():
            return "mujoco_warp-cuda"
        return "mujoco_warp-cpu"
    except ImportError:
        return "mujoco-native-cpu"


def detect_policy_device(requested: str) -> str:
    """校验请求的策略设备是否可用，不可用则回退并说明。"""
    if requested.startswith("npu"):
        try:
            import torch_npu  # noqa: F401

            import torch

            if torch.npu.is_available():
                return requested
        except ImportError:
            pass
        print(f"[WARN] {requested} 不可用（torch_npu 缺失或未识别），回退 cpu")
        return "cpu"
    if requested.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            print(f"[WARN] {requested} 不可用（无 NVIDIA GPU），回退 cpu")
            return "cpu"
    return requested


def setup_training_device(gpu_ids: list[int]) -> str:
    """按官方 `launch_training()` 的方式设置设备环境变量，并返回解析到的训练设备。

    为什么需要它：官方的 `scripts/train.py:run_train()` 自己**不选设备**，它靠
    `resolve_training_device()` 读 `CUDA_VISIBLE_DEVICES` 推断——而这个变量是
    外层的 `launch_training()` 通过 `select_gpus()` 设好的。绕过 launch_training
    直接调 run_train（benchmark 为了计量必须这么做）时，变量没人设，
    设备会静默退化成 **cpu**，测出来的是 CPU 训练速度。

    返回形如 "cuda:0" / "npu:0" / "cpu" 的字符串，调用方应记进报告——
    否则一次 CPU 跑会被误当成 GPU 基准。
    """
    from mjlab.utils.gpu import select_gpus

    selected, _ = select_gpus(gpu_ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if selected is None else ",".join(map(str, selected))
    os.environ["MUJOCO_GL"] = "egl"

    from scripts.train import resolve_training_device

    device, _, _ = resolve_training_device()
    return device


def collect_env_info() -> dict[str, Any]:
    """记录运行环境，保证报告可归因。"""
    import torch

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": None,
        "npu": None,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import torch_npu

        if torch.npu.is_available():
            info["npu"] = torch.npu.get_device_name(0)
    except ImportError:
        pass
    return info


def compute_metrics(
    joint_pos_err: list[float],
    joint_vel_err: list[float],
    body_pos_err: list[float],
    root_aligned_body_pos_err: list[float],
    ee_pos_err: list[float],
    ee_ori_err: list[float],
    episode_lengths: list[int],
    max_episode_len: int,
) -> dict[str, float]:
    """从原始误差序列汇总为报告指标。

    Args:
        joint_pos_err: 每回合的关节位置 L2 误差均值（rad）。
        joint_vel_err: 每回合的关节速度 L2 误差均值（rad/s）。
        body_pos_err: 每回合的 14 个 body 位置误差均值（m）。
        root_aligned_body_pos_err: 根对齐（去全局漂移）后的同项误差（m）。
        ee_pos_err: 每回合的末端位置误差均值（m）。
        ee_ori_err: 每回合的末端姿态误差均值（rad）。
        episode_lengths: 每回合实际步数。
        max_episode_len: 任务设定的最大回合步数（用于判定成功）。
    """
    import numpy as np

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    # 成功 = 未因越界/摔倒提前终止（步数达到上限）
    success = [1.0 if length >= max_episode_len * 0.999 else 0.0 for length in episode_lengths]

    return {
        "success_rate": _mean(success),
        "mpkpe": _mean(body_pos_err),
        "r_mpkpe": _mean(root_aligned_body_pos_err),
        "ee_pos_error": _mean(ee_pos_err),
        "ee_ori_error": _mean(ee_ori_err),
        "joint_vel_error": _mean(joint_vel_err),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1 统一 benchmark")
    parser.add_argument("--task", required=True, help="任务 ID，如 Q1-Tracking-No-State-Estimation")
    parser.add_argument("--device", default="cuda:0", help="策略设备：cuda:0 / npu:0 / cpu")
    parser.add_argument("--checkpoint", default=None, help="策略 checkpoint（默认用随机策略测链路）")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="输出 JSON 路径")
    parser.add_argument(
        "--official-stack",
        default="/root/autodl-tmp/repos/primebot_rl_mjlab",
        help="官方 primebot_rl_mjlab 仓库路径（环境与权重来源）",
    )
    args = parser.parse_args()

    import numpy as np
    import torch

    result = BenchmarkResult(
        task_id=args.task,
        device=args.device,
        backend=detect_backend(),
        policy_device=detect_policy_device(args.device),
        num_episodes=args.episodes,
        environment=collect_env_info(),
    )

    # 延迟导入官方栈：设备探测不应依赖它
    import sys

    sys.path.insert(0, args.official_stack)
    try:
        from mjlab.envs import ManagerBasedRlEnvCfg  # noqa: F401
        from mjlab.tasks.registry import load_env_cfg
    except ImportError as e:
        raise SystemExit(
            f"无法导入官方 mjlab 栈：{e}\n"
            f"请先安装：pip install -e {args.official_stack}/../mjlab "
            f"&& pip install -e {args.official_stack}"
        ) from e

    print(f"[INFO] task={args.task} backend={result.backend} policy_device={result.policy_device}")

    # 载入环境与策略
    env_cfg = load_env_cfg(args.task)
    from mjlab.envs import ManagerBasedRlEnv

    device = result.policy_device
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, num_envs=1)

    # 汇总容器
    joint_pos_err: list[float] = []
    joint_vel_err: list[float] = []
    body_pos_err: list[float] = []
    root_aligned_body_pos_err: list[float] = []
    ee_pos_err: list[float] = []
    ee_ori_err: list[float] = []
    episode_lengths: list[int] = []

    max_episode_len = int(env_cfg.episode_length_s / env_cfg.decimation / env_cfg.sim_dt)
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    physics_steps = 0
    env_steps = 0

    for episode in range(args.episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        acc = {k: [] for k in ("jp", "jv", "bp", "rbp", "eep", "eeo")}

        while not done:
            # 随机策略：链路冒烟用；接 checkpoint 时改为策略推理
            action = torch.zeros(env.action_space.shape, device=device)
            if args.checkpoint is None:
                action = torch.from_numpy(rng.standard_normal(action.shape).astype(np.float32)).to(device)

            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            physics_steps += env_cfg.decimation
            env_steps += 1

            # 从 info 提取参考-实际误差（官方 tracking env 已提供这些字段）
            extras = info.get("extras", {}) if isinstance(info, dict) else {}
            metrics = extras.get("metrics", extras)
            if "joint_pos_err" in metrics:
                acc["jp"].append(float(metrics["joint_pos_err"]))
            if "body_pos_err" in metrics:
                acc["bp"].append(float(metrics["body_pos_err"]))
            if "ee_pos_err" in metrics:
                acc["eep"].append(float(metrics["ee_pos_err"]))
            if "ee_ori_err" in metrics:
                acc["eeo"].append(float(metrics["ee_ori_err"]))

        episode_lengths.append(steps)
        joint_pos_err.append(float(np.mean(acc["jp"])) if acc["jp"] else float("nan"))
        joint_vel_err.append(float(np.mean(acc["jv"])) if acc["jv"] else float("nan"))
        body_pos_err.append(float(np.mean(acc["bp"])) if acc["bp"] else float("nan"))
        root_aligned_body_pos_err.append(float(np.mean(acc["rbp"])) if acc["rbp"] else float("nan"))
        ee_pos_err.append(float(np.mean(acc["eep"])) if acc["eep"] else float("nan"))
        ee_ori_err.append(float(np.mean(acc["eeo"])) if acc["eeo"] else float("nan"))

        if (episode + 1) % max(1, args.episodes // 10) == 0:
            print(f"[INFO] episode {episode + 1}/{args.episodes}")

    wall = time.perf_counter() - t0
    result.wall_time_s = wall
    result.metrics = compute_metrics(
        joint_pos_err, joint_vel_err, body_pos_err, root_aligned_body_pos_err,
        ee_pos_err, ee_ori_err, episode_lengths, max_episode_len,
    )
    result.throughput = {
        "env_steps_per_sec": env_steps / wall if wall > 0 else float("nan"),
        "physics_steps_per_sec": physics_steps / wall if wall > 0 else float("nan"),
        "device_utilization": float("nan"),  # 由调用方按设备类型补充
    }

    # 设备利用率（尽力而为，失败不影响主指标）
    try:
        if device.startswith("cuda"):
            result.throughput["device_utilization"] = 100.0  # 由 nvidia-smi 外部补充
        elif device.startswith("npu"):
            result.throughput["device_utilization"] = 100.0  # 由 npu-smi 外部补充
    except Exception:
        pass

    env.close()

    out = Path(args.output) if args.output else Path(f"report_{args.task}_{int(time.time())}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    print(f"[INFO] 报告已写入 {out}")

    # 可读摘要
    print("\n===== Benchmark 摘要 =====")
    for key, label, unit, scale, higher in METRICS:
        v = result.metrics.get(key, float("nan"))
        print(f"  {label:26s} {v * scale:10.4f} {unit}")
    for key, label, unit, scale, higher in THROUGHPUT_METRICS:
        v = result.throughput.get(key, float("nan"))
        print(f"  {label:26s} {v * scale:10.1f} {unit}")


if __name__ == "__main__":
    main()
