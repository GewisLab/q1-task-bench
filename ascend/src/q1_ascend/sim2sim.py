"""Q1 sim2sim 与 ONNX 导出入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .devices import (
    collect_environment,
    resolve_device_plan,
    select_backend,
    summarize_plan,
)
from .runtime.evaluation import evaluate_policy
from .runtime.policy import DeterministicPolicy, export_policy_onnx


def run_native_sim2sim(
    checkpoint: str,
    num_envs: int = 1,
    steps: int = 500,
    record: str | None = None,
    motion_file: str | None = None,
    device: str | None = None,
    backend: str = "native",
    sim_device: str = "cpu",
    official_stack: str | None = None,
    graph_mode: str = "eager",
) -> dict:
    plan = resolve_device_plan(explicit=device)
    print(f"[INFO] 设备：{summarize_plan(plan)}")
    result = evaluate_policy(
        checkpoint=checkpoint,
        motion_file=motion_file,
        episodes=num_envs,
        device=plan.policy_device,
        max_steps=steps,
        record_trajectory=record is not None,
        backend=backend,
        sim_device=sim_device,
        official_stack=official_stack,
        graph_mode=graph_mode,
    )
    payload = {
        "checkpoint": str(checkpoint),
        "steps": result.summary["mean_steps"],
        "mean_reward": result.summary["mean_return"],
        "summary": result.summary,
        "episodes": result.episodes,
        "environment": collect_environment(),
        "backend": backend,
    }
    if record:
        path = Path(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        if result.trajectory is not None:
            import numpy as np

            np.savez_compressed(path.with_suffix(".traj.npz"), qpos=result.trajectory)
        print(f"[INFO] 记录已写入 {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1 sim2sim：策略回放与 ONNX 导出")
    parser.add_argument("--checkpoint", required=True, help="策略 checkpoint (.pt)")
    parser.add_argument("--backend", default="auto", choices=["auto", "official", "native", "mjlab"])
    parser.add_argument("--sim-device", default="cpu")
    parser.add_argument("--official-stack", default=None)
    parser.add_argument("--graph-mode", choices=["eager", "torchair"], default="eager")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--motion-file", default=None, help="参考动作 npz（默认环境变量 Q1_MOTION）")
    parser.add_argument("--record", default=None, help="回放记录输出路径 (json)")
    parser.add_argument("--export-onnx", default=None, help="导出 ONNX 路径（如 policy.onnx）")
    parser.add_argument("--device", default=None, help="策略设备，如 npu:0 / cpu")
    args = parser.parse_args()

    backend = args.backend
    if backend == "auto":
        backend = "mjlab" if select_backend() == "warp-cuda" else "native"
    elif backend == "official":
        backend = "mjlab"

    if args.export_onnx:
        plan = resolve_device_plan(explicit=args.device)
        policy = DeterministicPolicy.from_checkpoint(
            args.checkpoint, device=plan.policy_device
        )
        output = export_policy_onnx(policy, args.export_onnx)
        print(f"[INFO] ONNX 已导出：{output}")
        return

    result = run_native_sim2sim(
        args.checkpoint,
        args.num_envs,
        args.steps,
        args.record,
        args.motion_file,
        args.device,
        backend,
        args.sim_device,
        args.official_stack,
        args.graph_mode,
    )
    print(f"[INFO] 平均奖励：{result['mean_reward']:.6f}")


if __name__ == "__main__":
    main()
