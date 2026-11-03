#!/usr/bin/env python3
"""统一策略质量评测协议：加载 checkpoint，跑 N 个 episode，报告跟踪误差与存活时长。

对应 `/loop` 计划第 3 项"按统一 benchmark 协议产出详细对比报告"。
在此之前只有两类 benchmark：训练吞吐（`train_benchmark.py`）和推理部署
（`inference_benchmark.py`）——**没有能回答"这个策略到底好不好"的**，
于是"训练效果对比"根本无从产出。本脚本补这一块。

评什么（全部取自任务自身的指标，不自定义）：

  * **episode 长度**：随机起始后能撑多久。跟踪任务 episode 上限 10s=500 控制步，
    撑满说明没摔倒/没跑偏。
  * **成功率**：撑到上限（time_out）的比例。这是最直观的"策略是否可用"。
  * **跟踪误差**：`Metrics/motion/error_*`（anchor/body 的位置、旋转、线速度、
    角速度、关节位置/速度），官方定义的跟踪质量指标。
  * **终止构成**：time_out vs 提前终止的比例。

为什么这样设计：

  * **固定种子**：同 seed 下评测才可比。策略本身有随机性（动作由观测决定，
    但 episode 起始由 RSI 随机采样），不固定 seed 的话两次评测的差异分不清是
    策略变了还是采样变了。
  * **多 env 并行**：评测要的是统计量，512 个 env 同时跑比串行跑 512 个 episode
    快一个量级，且 episode 之间相互独立。
  * **误差按重置 env 数加权**：mjlab 的 MetricsManager 在 reset 时把
    `episode_sums / step_count` 对**本次重置的 env** 取均值后塞进 extras['log']，
    是批均值而非逐 env 值。按每批重置的 env 数加权累加，才能得到正确的总体均值。
  * **直接用官方 inference policy**：`runner.get_inference_policy()`，
    与 play.py 同一条路径，不自己搭前向。

用法：
    python benchmark/eval_policy.py --checkpoint <run_dir或.pt> \
        --motion-file <npz> --episodes 200 --num-envs 512 --seed 0 \
        --output reports/eval_<name>.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/repos/primebot_rl_mjlab")

# 跟踪任务 episode 上限：10s / (0.002s × 10) = 500 控制步
MAX_EPISODE_STEPS = 500


def resolve_checkpoint(s: str) -> Path:
    p = Path(s)
    if p.is_file():
        return p
    # 目录：按**迭代数数值**取最新。sorted()[-1] 是字典序，会把 model_500
    # 排到 model_1000 后面（见 inference_benchmark.py 的同款坑）。
    pts = list(p.glob("model_*.pt"))
    if not pts:
        raise FileNotFoundError(f"{p} 下没有 model_*.pt")

    def _iter(q: Path) -> int:
        import re

        m = re.search(r"model_(\d+)\.pt$", q.name)
        return int(m.group(1)) if m else -1

    return max(pts, key=_iter)


def main() -> int:
    p = argparse.ArgumentParser(description="统一策略质量评测协议")
    p.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    p.add_argument("--checkpoint", required=True, help="run 目录或 model_*.pt")
    p.add_argument("--motion-file", required=True)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--episodes", type=int, default=200,
                   help="要采集的完成 episode 数")
    p.add_argument("--max-steps", type=int, default=20000, help="安全上限")
    p.add_argument("--seed", type=int, default=0, help="固定 seed 保证可比")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    import os
    from dataclasses import asdict, replace

    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "src"))
    import torch

    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_runner_cls
    from scripts.train import TrainConfig

    from src.tasks.tracking.mdp import MotionCommandCfg

    pt = resolve_checkpoint(args.checkpoint)
    motion = str(Path(args.motion_file).resolve())

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    print("=" * 78)
    print(" 统一策略质量评测协议")
    print("=" * 78)
    print(f"  checkpoint : {pt.name}（{pt.parent.name}）")
    print(f"  motion     : {Path(motion).name}")
    print(f"  设备/并行  : {device} / {args.num_envs} envs")
    print(f"  目标       : {args.episodes} 个完成 episode，seed={args.seed}")
    print("=" * 78)

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=motion, video=False, gpu_ids=[])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    cfg.agent.logger = "tensorboard"
    mc = cfg.env.commands.get("motion")
    if isinstance(mc, MotionCommandCfg):
        mc.motion_file = motion

    raw = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    env = RslRlVecEnvWrapper(raw, clip_actions=cfg.agent.clip_actions)

    runner_cls = load_runner_cls(args.task)
    runner = runner_cls(env, asdict(cfg.agent), device=device)
    runner.load(str(pt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    policy.eval()

    # 注意 RslRlVecEnvWrapper 的返回与裸 env 不同：
    #   reset() -> (TensorDict, extras)                   2 元组
    #   step()  -> (TensorDict, rew, dones, extras)       4 元素，且 dones 已把
    #              terminated|truncated 合并；time_outs 仅在非有限时域时才放进 extras。
    # 所以"是否撑到上限"不能用 extras 判断，直接用 env.max_episode_length 比。
    obs, _ = env.reset()
    n_act = raw.action_manager.total_action_dim
    max_len = int(env.max_episode_length)

    ep_len = torch.zeros(args.num_envs, dtype=torch.long, device=device)
    lengths: list[int] = []
    timeouts = 0
    early = 0
    # 误差累加器：按每批重置的 env 数加权
    err_sum: dict[str, float] = {}
    err_cnt: dict[str, int] = {}
    err_batch: dict[str, list[float]] = {}

    t0 = time.perf_counter()
    step = 0
    with torch.no_grad():
        while len(lengths) < args.episodes and step < args.max_steps:
            act = policy(obs)
            obs, _rew, dones, extras = env.step(act)
            ep_len += 1

            n_done = int(dones.sum())
            if n_done:
                # episode 长度与终止构成（逐 env 精确）
                for e in dones.nonzero(as_tuple=True)[0].tolist():
                    L = int(ep_len[e])
                    lengths.append(L)
                    ep_len[e] = 0
                    # 撑到 episode 上限 = 成功；否则是提前失败
                    if L >= max_len:
                        timeouts += 1
                    else:
                        early += 1

                # 跟踪误差：extras['log'] 是"本次重置 env 的批均值"，按数量加权
                log = extras.get("log", {}) if isinstance(extras, dict) else {}
                for k, v in log.items():
                    if not k.startswith("Metrics/motion/"):
                        continue
                    val = float(v)
                    err_sum[k] = err_sum.get(k, 0.0) + val * n_done
                    err_cnt[k] = err_cnt.get(k, 0) + n_done
                    err_batch.setdefault(k, []).append(val)
            step += 1

    wall = time.perf_counter() - t0
    env.close()

    if not lengths:
        print("[ERROR] 没有采到任何完成 episode", file=sys.stderr)
        return 1

    lt = sorted(lengths)
    n = len(lt)

    def pct(q: float) -> float:
        return lt[min(n - 1, int(q * n))]

    print()
    print("=" * 78)
    print(f" 评测结果 — {n} 个 episode，{step} 步，墙钟 {wall:.1f}s")
    print("=" * 78)
    print(f"  {'episode 长度（控制步）':<34}{'均值':>10}{'std':>10}{'P10':>8}{'P50':>8}{'P90':>8}")
    print("-" * 78)
    import statistics

    mean_l = statistics.fmean(lengths)
    std_l = statistics.pstdev(lengths) if n > 1 else 0.0
    print(f"  {'':<34}{mean_l:>10.1f}{std_l:>10.1f}{pct(0.10):>8}{pct(0.50):>8}{pct(0.90):>8}")
    print(f"  {'（上限 ' + str(max_len) + ' 步）':<34}{'':>10}{'':>10}{'':>8}{'':>8}{'':>8}")
    print("-" * 78)
    succ = timeouts / n * 100
    print(f"  成功率（撑到上限）      {succ:>8.1f}%   （{timeouts}/{n}）")
    print(f"  提前终止                {early / n * 100:>8.1f}%   （{early}/{n}）")
    print("-" * 78)
    print(f"  {'跟踪误差（episode 均值）':<34}{'均值':>12}{'批间std':>12}")
    print("-" * 78)
    errs = {}
    for k in sorted(err_sum):
        m = err_sum[k] / err_cnt[k]
        b = err_batch[k]
        s = statistics.pstdev(b) if len(b) > 1 else 0.0
        errs[k] = {"mean": m, "batch_std": s}
        print(f"  {k.replace('Metrics/motion/', ''):<34}{m:>12.5f}{s:>12.5f}")
    print("=" * 78)
    print("  注：误差越小越好；episode 长度越大越好。同 seed 下不同 checkpoint 才可比。")
    print("=" * 78)

    payload = {
        "checkpoint": str(pt), "motion": motion, "task": args.task,
        "device": device, "num_envs": args.num_envs, "seed": args.seed,
        "episodes": n, "steps": step, "wall_s": round(wall, 1),
        "episode_length": {
            "mean": mean_l, "std": std_l,
            "p10": pct(0.10), "p50": pct(0.50), "p90": pct(0.90),
            "max": lt[-1], "cap": max_len,
        },
        "success_rate": timeouts / n,
        "timeouts": timeouts, "early_terminations": early,
        "tracking_errors": errs,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\n报告已写入 {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
