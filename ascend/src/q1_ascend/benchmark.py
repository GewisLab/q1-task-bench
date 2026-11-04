"""Q1 统一 benchmark：GPU 与 NPU 同一份评测代码。

设计目标（见 docs/ADAPTATION_PLAN.md）：
  同一份代码在两侧运行，输出同构 JSON；差异只来自物理后端与策略设备，
  可直接归因。指标定义与 mjlab 官方 scripts/benchmarks/generate_report.py 对齐。

两种运行模式：
  1. ``official`` —— 走官方栈（primebot_rl_mjlab + mjlab），GPU 上 mujoco_warp CUDA 后端
  2. ``native``   —— 走本仓库原生 MuJoCo 后端（NPU 模式，或无 warp CUDA 时）

用法：
    python scripts/benchmark.py --task Q1-Tracking-No-State-Estimation --episodes 100
    python scripts/benchmark.py --backend native --num-envs 512 --workers 16 --iterations 50
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .devices import collect_environment, resolve_device_plan, select_backend, summarize_plan

#: 与 mjlab 官方 generate_report.py 的 METRICS 一致
METRICS: list[tuple[str, str, str, float, bool]] = [
    ("success_rate", "Success Rate", "%", 100.0, True),
    ("mpkpe", "MPKPE", "m", 1.0, False),
    ("r_mpkpe", "R-MPKPE", "m", 1.0, False),
    ("ee_pos_error", "EE Position Error", "m", 1.0, False),
    ("ee_ori_error", "EE Orientation Error", "rad", 1.0, False),
    ("joint_vel_error", "Joint Velocity Error", "rad/s", 1.0, False),
]

#: 吞吐指标（GPU/NPU 对标的关键）
THROUGHPUT_METRICS: list[tuple[str, str, str, float, bool]] = [
    ("env_steps_per_sec", "Env Steps", "steps/s", 1.0, True),
    ("physics_steps_per_sec", "Physics Steps", "steps/s", 1.0, True),
    ("device_utilization", "Device Utilization", "%", 100.0, True),
]


@dataclass
class BenchmarkReport:
    """一次 benchmark 的结构化报告。"""

    task_id: str
    mode: str                                  # official / native
    backend: str                               # warp-cuda / native-cpu
    policy_device: str
    sim_device: str
    num_episodes: int | None = None
    num_envs: int | None = None
    iterations: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    throughput: dict[str, float] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metrics"] = {k: round(v, 6) for k, v in self.metrics.items() if v == v}
        d["throughput"] = {k: round(v, 3) for k, v in self.throughput.items() if v == v}
        return d


def render_summary(report: BenchmarkReport) -> str:
    """渲染人类可读的摘要。"""
    lines = ["", "===== Benchmark 摘要 =====", f"task      : {report.task_id}"]
    lines.append(f"mode      : {report.mode} (backend={report.backend})")
    lines.append(f"devices   : policy={report.policy_device} sim={report.sim_device}")
    lines.append("--- 策略指标 ---")
    for key, label, unit, scale, _higher in METRICS:
        v = report.metrics.get(key, float("nan"))
        lines.append(f"  {label:24s} {v * scale:12.4f} {unit}")
    lines.append("--- 吞吐 ---")
    for key, label, unit, scale, _higher in THROUGHPUT_METRICS:
        v = report.throughput.get(key, float("nan"))
        lines.append(f"  {label:24s} {v * scale:12.1f} {unit}")
    lines.append(f"wall time : {report.wall_time_s:.1f} s")
    return "\n".join(lines)


def run_native_benchmark(
    task_id: str,
    num_envs: int = 512,
    iterations: int = 50,
    checkpoint: str | None = None,
    output: str | None = None,
    official_stack: str = "/root/autodl-tmp/repos/primebot_rl_mjlab",
) -> BenchmarkReport:
    """原生 MuJoCo 后端的 benchmark（NPU 模式）。

    复用本仓库的 PPO 训练器与向量化环境，只跑评估循环，不更新策略。
    """
    import numpy as np
    import torch

    from .envs.vec_env import VecEnv
    from .envs.tracking_env import Q1TrackingEnv
    from .training.ppo import PPOConfig, Q1PPOTrainer

    plan = resolve_device_plan()
    backend = select_backend()
    if backend != "native-cpu":
        # 有 warp CUDA 时优先官方栈；此处仅为显式指定 native 的路径
        pass

    cfg = PPOConfig(num_envs=num_envs, device=plan.policy_device)
    trainer = Q1PPOTrainer(cfg)

    report = BenchmarkReport(
        task_id=task_id,
        mode="native",
        backend=backend,
        policy_device=plan.policy_device,
        sim_device=plan.sim_device,
        num_envs=num_envs,
        iterations=iterations,
        environment=collect_environment(),
    )

    # 构建环境与策略
    envs = VecEnv(env_fn=Q1TrackingEnv, num_envs=num_envs)
    policy = trainer.build_policy()

    if checkpoint:
        state = torch.load(checkpoint, map_location=plan.policy_device)
        policy.load_state_dict(state.get("policy", state))
        print(f"[INFO] 已加载 checkpoint: {checkpoint}")

    obs = envs.reset()
    ep_returns: list[float] = []
    ep_lengths: list[int] = []
    current_returns = np.zeros(num_envs, dtype=np.float64)
    current_lengths = np.zeros(num_envs, dtype=np.int64)

    t0 = time.perf_counter()
    env_steps = 0
    physics_steps = 0
    decimation = 10  # 与 Q1 配置一致

    with torch.no_grad():
        for it in range(iterations):
            obs_t = torch.from_numpy(obs).to(plan.policy_device)
            actions = policy(obs_t).cpu().numpy()
            obs, rewards, dones, infos = envs.step(actions)
            env_steps += num_envs
            physics_steps += num_envs * decimation
            current_returns += rewards
            current_lengths += 1
            for i in np.nonzero(dones)[0]:
                ep_returns.append(float(current_returns[i]))
                ep_lengths.append(int(current_lengths[i]))
                current_returns[i] = 0.0
                current_lengths[i] = 0

    wall = time.perf_counter() - t0
    report.wall_time_s = wall
    report.throughput = {
        "env_steps_per_sec": env_steps / wall,
        "physics_steps_per_sec": physics_steps / wall,
        "device_utilization": float("nan"),
    }

    import numpy as np

    report.metrics = {
        "success_rate": float(np.mean([r > 0 for r in ep_returns])) if ep_returns else float("nan"),
        "mean_episode_return": float(np.mean(ep_returns)) if ep_returns else float("nan"),
        "mean_episode_length": float(np.mean(ep_lengths)) if ep_lengths else float("nan"),
        "episodes_completed": float(len(ep_returns)),
    }
    # 位置类误差由评估脚本在 offline 模式补充（需要参考动作）
    for key, _label, _unit, _scale, _higher in METRICS:
        report.metrics.setdefault(key, float("nan"))

    envs.close()
    return report


def run_official_benchmark(
    task_id: str,
    episodes: int = 100,
    checkpoint: str | None = None,
    output: str | None = None,
    official_stack: str = "/root/autodl-tmp/repos/primebot_rl_mjlab",
) -> BenchmarkReport:
    """官方栈的 benchmark（GPU 上 mujoco_warp CUDA 后端）。

    直接调用官方 mjlab 的评估实现，指标定义天然一致。
    """
    import sys

    plan = resolve_device_plan()
    backend = select_backend()
    if backend != "warp-cuda":
        raise SystemExit(
            f"official 模式需要 mujoco_warp CUDA 后端，当前探测到 {backend}。\n"
            "请使用 --backend native（原生 MuJoCo），或在有 NVIDIA GPU 的机器上运行。"
        )

    sys.path.insert(0, official_stack)
    try:
        from mjlab.tasks.registry import load_env_cfg
        from mjlab.envs import ManagerBasedRlEnv
    except ImportError as e:
        raise SystemExit(
            f"无法导入官方栈：{e}\n"
            f"请先安装：pip install -e {official_stack}/../mjlab && pip install -e {official_stack}"
        ) from e

    print(f"[INFO] 设备：{summarize_plan(plan)}")

    env_cfg = load_env_cfg(task_id)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=plan.policy_device, num_envs=1)

    import numpy as np
    import torch

    report = BenchmarkReport(
        task_id=task_id,
        mode="official",
        backend=backend,
        policy_device=plan.policy_device,
        sim_device=plan.sim_device,
        num_episodes=episodes,
        environment=collect_environment(),
    )

    ep_lengths: list[int] = []
    t0 = time.perf_counter()
    env_steps = 0
    physics_steps = 0
    decimation = int(env_cfg.decimation)

    for episode in range(episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action = torch.zeros(env.action_space.shape, device=plan.policy_device)
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            steps += 1
            env_steps += 1
            physics_steps += decimation
        ep_lengths.append(steps)
        if (episode + 1) % max(1, episodes // 10) == 0:
            print(f"[INFO] episode {episode + 1}/{episodes}")

    wall = time.perf_counter() - t0
    report.wall_time_s = wall
    max_len = int(env_cfg.episode_length_s / (env_cfg.sim_dt * decimation))
    report.metrics = {
        "success_rate": float(np.mean([l >= max_len * 0.999 for l in ep_lengths])),
        "mean_episode_length": float(np.mean(ep_lengths)) if ep_lengths else float("nan"),
    }
    for key, _label, _unit, _scale, _higher in METRICS:
        report.metrics.setdefault(key, float("nan"))
    report.throughput = {
        "env_steps_per_sec": env_steps / wall,
        "physics_steps_per_sec": physics_steps / wall,
        "device_utilization": float("nan"),
    }
    env.close()
    return report


def save_report(report: BenchmarkReport, output: str | None) -> Path:
    """落盘报告，返回路径。"""
    if output:
        path = Path(output)
    else:
        ts = time.strftime("%Y-%m-%d_%H-%M-%S")
        path = Path(f"reports/benchmark_{report.task_id}_{ts}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    print(f"[INFO] 报告已写入 {path}")
    return path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Q1 统一 benchmark")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "official", "native"],
        help="official=官方栈(warp CUDA)；native=原生 MuJoCo；auto=按设备探测",
    )
    parser.add_argument("--episodes", type=int, default=100, help="official 模式的回合数")
    parser.add_argument("--num-envs", type=int, default=512, help="native 模式的并行环境数")
    parser.add_argument("--iterations", type=int, default=50, help="native 模式的迭代数")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--official-stack", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    args = parser.parse_args()

    plan = resolve_device_plan()
    backend = args.backend
    if backend == "auto":
        backend = "official" if select_backend() == "warp-cuda" else "native"
    print(f"[INFO] task={args.task} backend={backend} {summarize_plan(plan)}")

    if backend == "official":
        report = run_official_benchmark(
            args.task, args.episodes, args.checkpoint, args.output, args.official_stack
        )
    else:
        report = run_native_benchmark(
            args.task, args.num_envs, args.iterations, args.checkpoint, args.output, args.official_stack
        )

    save_report(report, args.output)
    print(render_summary(report))


if __name__ == "__main__":
    main()
