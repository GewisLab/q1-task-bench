#!/usr/bin/env python3
"""Q1 统一 benchmark 入口（分派器）。

用法：
    python benchmark/run_benchmark.py <子命令> [该子命令的参数...]

子命令：
    throughput   训练吞吐（env-steps/s、显存峰值、墙钟）——差分计时
    eval         策略质量（episode 长度、成功率、官方 error_* 跟踪误差）
    deploy       真机部署（ONNX 数值对账 + 推理延迟 + 内存峰值）
    verify-sync  同步优化补丁的数值等价性验证
    sweep        num_envs × 官方/fork 吞吐矩阵
    gpu-precision GPU 全量精度与性能采集

设计原则（见 benchmark/protocol.py）：
  - 同一份协议，GPU 与 NPU 都能跑；
  - 指标与 mjlab 官方口径对齐，不自定义；
  - 报告含环境信息（torch/GPU/NPU/后端），保证可归因；
  - 每个子命令都是独立可复现的脚本，本入口只负责分派与说明，
    **不重复实现**任何测量逻辑。

历史：本文件早期是 protocol.main() 的薄封装，但那条路径对 tracking 任务
**跑不通**——只 import 了 mjlab.tasks 没 import src.tasks（任务未注册，
KeyError），且没设 motion 文件、指标键名与实际 extras 结构不符。
现已改为分派器；protocol.py 的辅助函数（setup_training_device /
detect_backend / detect_policy_device / collect_env_info / compute_metrics /
BenchmarkResult）仍被各专项脚本复用，保留不动。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent

# 子命令 → (脚本, 说明)
COMMANDS = {
    "throughput": ("train_benchmark.py",
                   "训练吞吐：官方栈 vs 优化栈，env-steps/s + 显存峰值 + 墙钟"),
    "eval": ("eval_policy.py",
             "策略质量：episode 长度 / 成功率 / 官方 error_* 跟踪误差（固定 seed）"),
    "deploy": ("inference_benchmark.py",
               "真机部署：ONNX↔torch 数值对账 + 推理延迟 + 内存峰值（两 phase）"),
    "verify-sync": ("verify_delay_sync_removal.py",
                    "同步优化补丁的数值等价性：喂给 sim 的输入是否逐位相同"),
    "sweep": ("sweep_num_envs.py",
              "吞吐矩阵：num_envs × 官方/fork，摸缩放曲线"),
    "gpu-precision": ("gpu_precision.py",
                      "GPU 全量精度：逐 episode、reset/dynamics、PPO/ONNX、性能"),
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(__doc__)
        print("可用子命令：")
        for name, (_script, desc) in COMMANDS.items():
            print(f"  {name:<12} {desc}")
        print("\n示例：")
        print("  # 吞吐对比（官方 vs 打了同步补丁的 fork）")
        print("  python benchmark/run_benchmark.py throughput --motion-file <npz> \\")
        print("      --num-envs 4096 --fork /root/autodl-tmp/repos/forks/mjlab-opt")
        print()
        print("  # 策略质量评测")
        print("  python benchmark/run_benchmark.py eval --checkpoint <run_dir> \\")
        print("      --motion-file <npz> --episodes 200 --seed 0")
        print()
        print("  # 真机部署对账（两 phase，环境不同）")
        print("  python benchmark/run_benchmark.py deploy --phase reference \\")
        print("      --checkpoint <run_dir> --motion-file <npz>")
        print("  /root/autodl-tmp/venvs/q1-deploy/bin/python \\")
        print("      benchmark/run_benchmark.py deploy --phase onnx --reference <npz>")
        return 0 if len(sys.argv) >= 2 else 1

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"[ERROR] 未知子命令: {cmd}", file=sys.stderr)
        print(f"可用：{', '.join(COMMANDS)}", file=sys.stderr)
        return 2

    script = BENCH_DIR / COMMANDS[cmd][0]
    if not script.is_file():
        print(f"[ERROR] 找不到脚本 {script}", file=sys.stderr)
        return 2

    # 透传其余参数。deploy 子命令可能需要在另一个解释器下跑（见其 docstring），
    # 所以这里用 sys.executable 而不是写死某个 python。
    full = [sys.executable, str(script), *sys.argv[2:]]
    print(f"[INFO] $ {' '.join(full[:3])} …")
    return subprocess.run(full, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
