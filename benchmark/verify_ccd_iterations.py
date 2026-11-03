#!/usr/bin/env python3
"""测试调小 ccd_iterations 是否数值等价（潜在的 49% GPU 时间优化）。

GPU kernel profile 显示：CCD 相关 kernel 占 2048 envs 下总 CUDA 时间的 **48.7%**
（另加 _site_local_to_global 9.6%），是绝对大头。而 Q1 配置里
`cfg.sim.mujoco.ccd_iterations = 500` 是一个相当高的上限。

如果 CCD 在本模型上远少于 500 次迭代就收敛，那么把上限调小：
  - 数值上**完全等价**（收敛行为不变，只是放宽了永远不会用到的余量）；
  - GPU 时间显著下降。

这与调小 njmax 不同——那个只能猜"永远不会触达"，这个可以直接逐位验证：
同样的初始状态、同样的动作序列，跑 N 步后对比 qpos/qvel 是否 `torch.equal`。

判据：若逐位相同 → 安全，可作为优化；若不同 → 说明 500 是真需要的，放弃。

用法：
    python benchmark/verify_ccd_iterations.py --motion-file <q1_getUp.npz> \
        --num-envs 1024 --steps 100 --candidates 500 100 50 20
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import setup_training_device  # noqa: E402


def build_env(args, ccd_iters: int, device: str):
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    cfg.env.sim.mujoco.ccd_iterations = ccd_iters

    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    return ManagerBasedRlEnv(cfg=cfg.env, device=device), cfg


def rollout(env, device: str, steps: int, seed: int) -> tuple:
    """固定种子的确定性动作序列，返回 (qpos, qvel) 轨迹末尾快照。"""
    import torch

    n_act = env.action_manager.total_action_dim
    gen = torch.Generator(device="cpu").manual_seed(seed)
    env.reset()
    for i in range(steps):
        # 用固定种子生成动作，保证两个配置的动作序列完全一致
        a = torch.randn(env.num_envs, n_act, generator=gen).to(device) * 0.3
        env.step(a)
    return env.sim.data.qpos.clone(), env.sim.data.qvel.clone()


def main() -> int:
    parser = argparse.ArgumentParser(description="ccd_iterations 数值等价性测试")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--candidates", type=int, nargs="+", default=[500, 100, 50, 20])
    args = parser.parse_args()

    # 必须先把仓库根加进 sys.path：setup_training_device() 内部要 import
    # scripts.train（它复刻官方的设备解析逻辑），晚了会 ModuleNotFoundError。
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    device = setup_training_device([args.gpu])
    print(f"[INFO] 设备 {device}；{args.num_envs} envs；{args.steps} 步；"
          f"动作种子 {args.seed}\n")

    baseline_iters = max(args.candidates)
    env_ref, _ = build_env(args, baseline_iters, device)
    qpos_ref, qvel_ref = rollout(env_ref, device, args.steps, args.seed)
    print(f"基准 ccd_iterations={baseline_iters}: qpos{tuple(qpos_ref.shape)}")
    env_ref.close()

    print()
    print("=" * 74)
    print(f" ccd_iterations 数值等价性（基准 {baseline_iters}，逐位 torch.equal）")
    print("=" * 74)
    print(f" {'ccd_iterations':>14}{'qpos 相同':>12}{'qvel 相同':>12}{'最大差':>14}")
    print("-" * 74)
    results = {}
    for cand in args.candidates:
        if cand == baseline_iters:
            continue
        env, _ = build_env(args, cand, device)
        qpos, qvel = rollout(env, device, args.steps, args.seed)
        env.close()
        same_q = torch.equal(qpos, qpos_ref)
        same_v = torch.equal(qvel, qvel_ref)
        diff = max((qpos - qpos_ref).abs().max().item(),
                   (qvel - qvel_ref).abs().max().item())
        results[cand] = {"qpos_equal": same_q, "qvel_equal": same_v, "max_diff": diff}
        print(f" {cand:>14}{'✅ 相同' if same_q else '❌ 不同':>12}"
              f"{'✅ 相同' if same_v else '❌ 不同':>12}{diff:>14.3e}")
    print("=" * 74)
    safe = [c for c, r in results.items() if r["qpos_equal"] and r["qvel_equal"]]
    if safe:
        print(f" 判定：ccd_iterations 可安全降到 {min(safe)}（数值逐位等价）")
        print(f"       CCD 占 GPU 时间约 49%，值得实测提速。")
    else:
        print(" 判定：所有候选值都改变了结果 → 500 是本模型真需要的，放弃该优化。")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    import torch  # noqa: F401
    raise SystemExit(main())
