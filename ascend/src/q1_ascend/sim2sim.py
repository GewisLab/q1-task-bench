"""Q1 sim2sim：在仿真中回放训练好的策略，验证 checkpoint 可用性。

链路：checkpoint → 策略网络 → MuJoCo 仿真 → 关节指令 → 可视化/记录

支持两种模式：
  1. ``official`` —— 官方栈（mjlab）环境，GPU mujoco_warp CUDA 后端
  2. ``native``   —— 本仓库原生 MuJoCo 后端（NPU 机器）

导出 ONNX 也在这里：策略网络 → ONNX（供真机部署与 sim2real 对比）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .devices import collect_environment, resolve_device_plan, select_backend, summarize_plan


def export_onnx(policy, output: str, obs_dim: int, device: str = "cpu") -> str:
    """把策略网络导出为 ONNX（真机部署格式）。

    Args:
        policy: 策略网络（torch.nn.Module）。
        output: 输出 .onnx 路径。
        obs_dim: 观测维度（Q1 tracking 为 119）。
        device: 导出时使用的设备（CPU 上导出兼容性最好）。
    """
    import torch

    policy = policy.to(device).eval()
    dummy = torch.randn(1, obs_dim, device=device)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        policy,
        dummy,
        str(out_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
    )
    print(f"[INFO] ONNX 已导出：{out_path}")
    return str(out_path)


def run_native_sim2sim(
    checkpoint: str,
    num_envs: int = 1,
    steps: int = 500,
    record: str | None = None,
    motion_file: str | None = None,
) -> dict:
    """原生 MuJoCo 后端回放策略。"""
    import numpy as np
    import torch

    from .envs.tracking_env import Q1TrackingEnv
    from .training.ppo import Q1PPOTrainer

    plan = resolve_device_plan()
    print(f"[INFO] 设备：{summarize_plan(plan)}")

    trainer = Q1PPOTrainer()
    policy = trainer.build_policy().to(plan.policy_device)
    state = torch.load(checkpoint, map_location=plan.policy_device)
    policy.load_state_dict(state.get("policy", state))
    policy.eval()

    env = Q1TrackingEnv(motion_file=motion_file)
    obs = env.reset()

    traj: list[dict] = []
    with torch.no_grad():
        for step in range(steps):
            obs_t = torch.from_numpy(obs).unsqueeze(0).to(plan.policy_device)
            action = policy(obs_t).squeeze(0).cpu().numpy()
            obs, reward, done, info = env.step(action)
            traj.append({"step": step, "reward": float(reward), "action": action.tolist()})
            if done:
                obs = env.reset()
                print(f"[INFO] step {step}: episode 结束，已重置")

    result = {
        "checkpoint": str(checkpoint),
        "steps": steps,
        "mean_reward": float(np.mean([t["reward"] for t in traj])),
        "environment": collect_environment(),
        "backend": select_backend(),
    }
    if record:
        import json

        Path(record).parent.mkdir(parents=True, exist_ok=True)
        Path(record).write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"[INFO] 记录已写入 {record}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1 sim2sim：策略回放与 ONNX 导出")
    parser.add_argument("--checkpoint", required=True, help="策略 checkpoint (.pt)")
    parser.add_argument("--backend", default="auto", choices=["auto", "official", "native"])
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--motion-file", default=None, help="参考动作 npz（默认环境变量 Q1_MOTION）")
    parser.add_argument("--record", default=None, help="回放记录输出路径 (json)")
    parser.add_argument("--export-onnx", default=None, help="导出 ONNX 路径（如 policy.onnx）")
    parser.add_argument("--obs-dim", type=int, default=119, help="观测维度（Q1 tracking=119）")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "official" if select_backend() == "warp-cuda" else "native"

    if args.export_onnx:
        import torch

        from .training.ppo import Q1PPOTrainer

        trainer = Q1PPOTrainer()
        policy = trainer.build_policy()
        state = torch.load(args.checkpoint, map_location="cpu")
        policy.load_state_dict(state.get("policy", state))
        export_onnx(policy, args.export_onnx, args.obs_dim)
        return

    if backend == "native":
        result = run_native_sim2sim(args.checkpoint, args.num_envs, args.steps, args.record, args.motion_file)
        print(f"[INFO] 平均奖励：{result['mean_reward']:.3f}")
    else:
        raise SystemExit(
            "official 模式的 sim2sim 请使用官方脚本：\n"
            "  python primebot_rl_mjlab/scripts/play.py --task Q1-Tracking-No-State-Estimation "
            "--checkpoint <ckpt>"
        )


if __name__ == "__main__":
    main()
