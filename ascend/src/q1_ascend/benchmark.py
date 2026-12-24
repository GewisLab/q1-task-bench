"""Q1 GPU/NPU 同构 benchmark：官方栈与 native 栈共用报告 schema。"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .contracts import REPORT_SCHEMA
from .devices import (
    collect_environment,
    resolve_device_plan,
    select_backend,
    summarize_plan,
)

METRICS: list[tuple[str, str, str, float, bool]] = [
    ("success_rate", "Success Rate", "%", 100.0, True),
    ("mpkpe", "MPKPE", "m", 1.0, False),
    ("r_mpkpe", "R-MPKPE", "m", 1.0, False),
    ("ee_pos_error", "EE Position Error", "m", 1.0, False),
    ("ee_ori_error", "EE Orientation Error", "rad", 1.0, False),
    ("joint_vel_error", "Joint Velocity Error", "rad/s", 1.0, False),
]

THROUGHPUT_METRICS: list[tuple[str, str, str, float, bool]] = [
    ("env_steps_per_sec", "Env Steps", "steps/s", 1.0, True),
    ("physics_steps_per_sec", "Physics Steps", "steps/s", 1.0, True),
    ("device_utilization", "Device Utilization", "%", 100.0, True),
]


@dataclass
class BenchmarkReport:
    task_id: str
    mode: str
    backend: str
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
        data = asdict(self)
        data["schema"] = REPORT_SCHEMA
        data["metrics"] = {k: round(v, 6) for k, v in self.metrics.items() if math.isfinite(v)}
        data["throughput"] = {k: round(v, 3) for k, v in self.throughput.items() if math.isfinite(v)}
        return data


def render_summary(report: BenchmarkReport) -> str:
    lines = ["", "===== Benchmark 摘要 =====", f"task      : {report.task_id}"]
    lines.append(f"mode      : {report.mode} (backend={report.backend})")
    lines.append(f"devices   : policy={report.policy_device} sim={report.sim_device}")
    lines.append("--- 策略指标 ---")
    for key, label, unit, scale, _higher in METRICS:
        value = report.metrics.get(key, float("nan"))
        lines.append(f"  {label:24s} {value * scale:12.4f} {unit}")
    lines.append("--- 吞吐 ---")
    for key, label, unit, scale, _higher in THROUGHPUT_METRICS:
        value = report.throughput.get(key, float("nan"))
        lines.append(f"  {label:24s} {value * scale:12.1f} {unit}")
    lines.append(f"wall time : {report.wall_time_s:.1f} s")
    return "\n".join(lines)


def run_native_benchmark(
    task_id: str,
    num_envs: int = 512,
    iterations: int = 50,
    checkpoint: str | None = None,
    output: str | None = None,
    official_stack: str | None = None,
    device: str | None = None,
    motion_file: str | None = None,
    quality_episodes: int = 16,
    post_devices: list[str] | None = None,
) -> BenchmarkReport:
    import numpy as np
    import torch

    from .envs.vec_env import MultiProcessVecEnv
    from .runtime.evaluation import evaluate_policy
    from .runtime.policy import DeterministicPolicy

    if checkpoint is None:
        raise ValueError("native benchmark 必须提供 --checkpoint")
    plan = resolve_device_plan(explicit=device)
    policy = DeterministicPolicy.from_checkpoint(checkpoint, device=plan.policy_device)
    workers = max(1, min(32, num_envs // 16))
    envs = MultiProcessVecEnv(
        num_envs=num_envs,
        num_workers=workers,
        seed=0,
        obs_noise=False,
        act_delay_max=0,
        start_mode="start",
        motion_file=motion_file,
        post_devices=post_devices,
    )
    report = BenchmarkReport(
        task_id=task_id,
        mode="native",
        backend="native-cpu",
        policy_device=plan.policy_device,
        sim_device="cpu",
        num_envs=num_envs,
        iterations=iterations,
        environment=collect_environment(),
        extra={"checkpoint": str(checkpoint), "motion_file": motion_file, "post_devices": post_devices},
    )
    returns = np.zeros(num_envs, dtype=np.float64)
    lengths = np.zeros(num_envs, dtype=np.int64)
    finished_returns: list[float] = []
    finished_lengths: list[int] = []
    try:
        obs = envs.reset()

        def rollout_step():
            policy_start = time.perf_counter()
            obs_t = torch.as_tensor(obs, device=plan.policy_device, dtype=torch.float32)
            actions = policy(obs_t).cpu().numpy()
            policy_s = time.perf_counter() - policy_start
            env_start = time.perf_counter()
            result = envs.step(actions)
            env_s = time.perf_counter() - env_start
            return result, policy_s, env_s

        with torch.inference_mode():
            for _ in range(min(3, iterations)):
                rollout_step()
            start = time.perf_counter()
            env_steps = 0
            policy_s_total = 0.0
            env_s_total = 0.0
            for _ in range(iterations):
                (obs, rewards, dones, _infos), policy_s, env_s = rollout_step()
                policy_s_total += policy_s
                env_s_total += env_s
                env_steps += num_envs
                returns += rewards
                lengths += 1
                for i in np.nonzero(dones)[0]:
                    finished_returns.append(float(returns[i]))
                    finished_lengths.append(int(lengths[i]))
                    returns[i] = 0.0
                    lengths[i] = 0
        wall = time.perf_counter() - start
    finally:
        envs.close()

    report.extra["timing"] = {
        "policy_s": policy_s_total,
        "env_s": env_s_total,
        "warmup_steps": min(3, iterations),
    }
    if plan.policy_device.startswith("npu"):
        report.extra["npu_memory_allocated_mb"] = float(torch.npu.memory_allocated(plan.policy_device)) / (1024 * 1024)
        report.extra["npu_memory_reserved_mb"] = float(torch.npu.memory_reserved(plan.policy_device)) / (1024 * 1024)

    report.wall_time_s = wall
    episodes_started = num_envs + len(finished_lengths)
    episodes_completed = len(finished_lengths)
    report.metrics = {
        "success_rate": float(np.mean([n >= 500 for n in finished_lengths])) if finished_lengths else 0.0,
        "mean_episode_return": float(np.mean(finished_returns)) if finished_returns else float("nan"),
        "mean_episode_length": float(np.mean(finished_lengths)) if finished_lengths else float("nan"),
        "episodes_started": float(episodes_started),
        "episodes_completed": float(episodes_completed),
        "episodes_unfinished": float(episodes_started - episodes_completed),
    }
    report.throughput = {
        "env_steps_per_sec": env_steps / wall,
        "physics_steps_per_sec": env_steps * 10 / wall,
        "device_utilization": float("nan"),
    }

    quality_count = max(1, min(quality_episodes, num_envs))
    quality = evaluate_policy(
        checkpoint=checkpoint,
        motion_file=motion_file,
        episodes=quality_count,
        device=plan.policy_device,
        max_steps=500,
    )
    for key in ("success_rate", "mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"):
        report.metrics[key] = quality.summary[key]
    report.metrics["mean_episode_return"] = quality.summary["mean_return"]
    report.metrics["mean_episode_length"] = quality.summary["mean_steps"]
    report.extra["quality_episodes"] = quality_count
    return report


def run_mjlab_benchmark(
    task_id: str,
    num_envs: int = 64,
    iterations: int = 50,
    checkpoint: str | None = None,
    device: str | None = None,
    motion_file: str | None = None,
    sim_device: str = "cpu",
    official_stack: str | None = None,
    quality_episodes: int = 16,
) -> BenchmarkReport:
    import numpy as np
    import torch

    from .envs.mjlab_env import MjlabVecEnv
    from .runtime.evaluation import evaluate_policy
    from .runtime.policy import DeterministicPolicy

    if checkpoint is None:
        raise ValueError("mjlab benchmark 必须提供 --checkpoint")
    plan = resolve_device_plan(explicit=device)
    policy = DeterministicPolicy.from_checkpoint(checkpoint, device=plan.policy_device)
    env = MjlabVecEnv(
        num_envs=num_envs,
        device=sim_device,
        motion_file=motion_file,
        seed=0,
        start_mode="start",
        obs_noise=False,
        act_delay_max=0,
        official_stack=official_stack,
        task_id=task_id,
    )
    report = BenchmarkReport(
        task_id=task_id,
        mode="mjlab",
        backend="warp-cuda" if sim_device.startswith("cuda") else "warp-cpu",
        policy_device=plan.policy_device,
        sim_device=sim_device,
        num_envs=num_envs,
        iterations=iterations,
        environment=collect_environment(),
        extra={"checkpoint": str(checkpoint), "motion_file": motion_file},
    )
    returns = np.zeros(num_envs, dtype=np.float64)
    lengths = np.zeros(num_envs, dtype=np.int64)
    finished_returns: list[float] = []
    finished_lengths: list[int] = []
    try:
        obs = env.reset()

        def rollout_step():
            policy_start = time.perf_counter()
            obs_t = torch.as_tensor(obs, device=plan.policy_device, dtype=torch.float32)
            actions = policy(obs_t).cpu().numpy()
            policy_s = time.perf_counter() - policy_start
            env_start = time.perf_counter()
            result = env.step(actions)
            env_s = time.perf_counter() - env_start
            return result, policy_s, env_s

        with torch.inference_mode():
            for _ in range(min(3, iterations)):
                rollout_step()
            start = time.perf_counter()
            env_steps = 0
            policy_s_total = 0.0
            env_s_total = 0.0
            for _ in range(iterations):
                (obs, rewards, dones, _), policy_s, env_s = rollout_step()
                policy_s_total += policy_s
                env_s_total += env_s
                env_steps += num_envs
                returns += rewards
                lengths += 1
                for i in np.nonzero(dones)[0]:
                    finished_returns.append(float(returns[i]))
                    finished_lengths.append(int(lengths[i]))
                    returns[i] = 0.0
                    lengths[i] = 0
        wall = time.perf_counter() - start
    finally:
        env.close()

    report.extra["timing"] = {
        "policy_s": policy_s_total,
        "env_s": env_s_total,
        "warmup_steps": min(3, iterations),
    }

    started = num_envs + len(finished_lengths)
    report.wall_time_s = wall
    report.metrics = {
        "episodes_started": float(started),
        "episodes_completed": float(len(finished_lengths)),
        "episodes_unfinished": float(started - len(finished_lengths)),
    }
    report.throughput = {
        "env_steps_per_sec": env_steps / wall,
        "physics_steps_per_sec": env_steps * 10 / wall,
        "device_utilization": float("nan"),
    }
    quality_count = max(1, min(quality_episodes, num_envs))
    quality = evaluate_policy(
        checkpoint=checkpoint,
        motion_file=motion_file,
        episodes=quality_count,
        device=plan.policy_device,
        max_steps=500,
        backend="mjlab",
        sim_device=sim_device,
        official_stack=official_stack,
    )
    for key in ("success_rate", "mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error"):
        report.metrics[key] = quality.summary[key]
    report.metrics["mean_episode_return"] = quality.summary["mean_return"]
    report.metrics["mean_episode_length"] = quality.summary["mean_steps"]
    report.extra["quality_episodes"] = quality_count
    return report


def run_official_benchmark(
    task_id: str,
    episodes: int = 100,
    checkpoint: str | None = None,
    output: str | None = None,
    official_stack: str = "/workspace/q1/repos/primebot_rl_mjlab",
    device: str = "cpu",
    motion_file: str | None = None,
) -> BenchmarkReport:
    if checkpoint is None:
        raise ValueError("official benchmark 必须提供官方 rsl_rl checkpoint")
    import sys
    from dataclasses import asdict

    import numpy as np
    import torch

    sys.path.insert(0, official_stack)
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from src.tasks.tracking.mdp.metrics import (
        compute_ee_orientation_error,
        compute_ee_position_error,
        compute_joint_velocity_error,
        compute_mpkpe,
        compute_root_relative_mpkpe,
    )

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)
    if motion_file is not None:
        env_cfg.commands["motion"].motion_file = motion_file
    env_cfg.scene.num_envs = 1
    env_cfg.sim.nconmax = max(512, env_cfg.sim.nconmax)
    env_cfg.sim.njmax = max(1000, env_cfg.sim.njmax)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    report = BenchmarkReport(
        task_id=task_id,
        mode="official",
        backend="warp-cuda" if device.startswith("cuda") else "warp-cpu",
        policy_device=device,
        sim_device=device,
        num_episodes=episodes,
        environment=collect_environment(),
        extra={"checkpoint": str(checkpoint), "motion_file": motion_file},
    )
    lengths: list[int] = []
    quality = {
        name: []
        for name in ("mpkpe", "r_mpkpe", "ee_pos_error", "ee_ori_error", "joint_vel_error")
    }
    ee_names = tuple(env_cfg.terminations["ee_body_pos"].params["body_names"])
    start = time.perf_counter()
    try:
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            steps = 0
            while not done:
                with torch.inference_mode():
                    action = policy(obs)
                obs, _reward, terminated, truncated, _info = env.step(action)
                command = env.unwrapped.command_manager.get_term("motion")
                quality["mpkpe"].append(float(compute_mpkpe(command)[0]))
                quality["r_mpkpe"].append(float(compute_root_relative_mpkpe(command)[0]))
                quality["ee_pos_error"].append(float(compute_ee_position_error(command, ee_names)[0]))
                quality["ee_ori_error"].append(float(compute_ee_orientation_error(command, ee_names)[0]))
                quality["joint_vel_error"].append(float(compute_joint_velocity_error(command)[0]))
                done = bool(terminated or truncated)
                steps += 1
            lengths.append(steps)
    finally:
        env.close()
    report.wall_time_s = time.perf_counter() - start
    report.metrics = {
        "success_rate": float(np.mean([n >= 500 for n in lengths])),
        "mean_episode_length": float(np.mean(lengths)),
        "episodes_completed": float(len(lengths)),
        **{name: float(np.mean(values)) for name, values in quality.items()},
    }
    report.throughput = {
        "env_steps_per_sec": float(sum(lengths)) / report.wall_time_s,
        "physics_steps_per_sec": float(sum(lengths) * env_cfg.decimation) / report.wall_time_s,
        "device_utilization": float("nan"),
    }
    return report


def save_report(report: BenchmarkReport, output: str | None) -> Path:
    path = Path(output) if output else Path(
        f"reports/benchmark_{report.task_id}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    print(f"[INFO] 报告已写入 {path}")
    return path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Q1 统一 benchmark")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--backend", default="auto", choices=["auto", "official", "native", "mjlab"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--quality-episodes", type=int, default=16)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--official-stack", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--motion-file", default=None)
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--post-devices", default=None,
                        help="native 后处理设备列表，如 npu:0 或 npu:0,npu:1")
    args = parser.parse_args()

    plan = resolve_device_plan(explicit=args.device)
    backend = args.backend
    if backend == "auto":
        backend = "official" if select_backend() == "warp-cuda" else "native"
    print(f"[INFO] task={args.task} backend={backend} {summarize_plan(plan)}")
    if backend == "official":
        report = run_official_benchmark(
            args.task, args.episodes, args.checkpoint, args.output,
            args.official_stack, plan.policy_device, args.motion_file,
        )
    elif backend == "mjlab":
        report = run_mjlab_benchmark(
            args.task, args.num_envs, args.iterations, args.checkpoint,
            plan.policy_device, args.motion_file, args.sim_device,
            args.official_stack, args.quality_episodes,
        )
    else:
        report = run_native_benchmark(
            args.task, args.num_envs, args.iterations, args.checkpoint,
            args.output, args.official_stack, plan.policy_device, args.motion_file,
            args.quality_episodes, args.post_devices.split(",") if args.post_devices else None,
        )
    save_report(report, args.output)
    print(render_summary(report))


if __name__ == "__main__":
    main()
