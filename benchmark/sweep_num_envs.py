#!/usr/bin/env python3
"""玩具实验矩阵：扫 num_envs × 官方/fork，摸吞吐缩放曲线并找最优配置。

回答的问题：
  1. 官方栈在不同并行度下的吞吐与显存（作为对照基准）；
  2. 打了同步补丁的 fork 在同样配置下快多少；
  3. 哪个 num_envs 档位性价比最高（吞吐/显存、以及每 env 的效率）。

注意：迭代耗时随训练进度变化（早期约 4.4s、收敛后约 2.3s @4096 envs），
所以所有配置用**同 iteration 数**对比，且都处于训练早期。

用法：
    python benchmark/sweep_num_envs.py --motion-file <q1_getUp.npz> \
        --envs 512 1024 2048 4096 --iters 12 --repeat 2 \
        [--fork /root/autodl-tmp/repos/forks/mjlab-opt] \
        [--output reports/sweep_<ts>.json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/repos/primebot_rl_mjlab")
PY = "/root/miniconda3/envs/q1-official/bin/python"

RE_REWARD = re.compile(r"Mean reward:\s*([-\d.eE+]+)")
RE_ITERTIME = re.compile(r"Iteration time:\s*([\d.]+)s")


def run_once(tag: str, fork_src: str | None, num_envs: int, args) -> dict:
    env = dict(os.environ)
    if fork_src:
        env["PYTHONPATH"] = fork_src
    else:
        env.pop("PYTHONPATH", None)

    cmd = [
        PY, "scripts/train.py", args.task,
        "--agent.max-iterations", str(args.iters),
        "--env.scene.num-envs", str(num_envs),
        "--agent.logger", "tensorboard",
        "--motion-file", args.motion_file,
        "--agent.experiment-name", f"sweep_{tag}",
    ]
    print(f"── [{tag}] {num_envs} envs × {args.iters} iters …", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-2500:] + "\n" + proc.stderr[-1500:] + "\n")
        raise RuntimeError(f"[{tag}] 失败（退出码 {proc.returncode}）")

    text = proc.stdout.replace("\r", "\n")
    iter_times = [float(m) for m in RE_ITERTIME.findall(text)]
    rewards = [float(m) for m in RE_REWARD.findall(text)]
    # 末尾几次迭代耗时更稳（避开启动）
    tail = iter_times[-3:] or iter_times
    med = statistics.median(tail) if tail else 0.0
    return {
        "tag": tag, "num_envs": num_envs, "fork": fork_src is not None,
        "wall_s": round(wall, 2),
        "iter_time_median_s": med,
        "env_steps_per_sec": round(num_envs * 24 / med, 1) if med else 0.0,
        "rewards": rewards,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="num_envs × 官方/fork 玩具实验矩阵")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--envs", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--fork", default="/root/autodl-tmp/repos/forks/mjlab-opt")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    fork_src = str(Path(args.fork).resolve() / "src")
    if not Path(fork_src, "mjlab", "__init__.py").is_file():
        print(f"[ERROR] fork 路径不对: {fork_src}", file=sys.stderr)
        return 2

    rows = []
    for n in args.envs:
        for label, src in (("official", None), ("fork", fork_src)):
            runs = [run_once(f"{label}{n}_r{i}", src, n, args) for i in range(args.repeat)]
            med = statistics.median(r["iter_time_median_s"] for r in runs)
            rows.append({
                "num_envs": n, "stack": label,
                "iter_time_median_s": round(med, 4),
                "env_steps_per_sec": round(n * 24 / med, 1) if med else 0.0,
                "steps_per_sec_per_env": round(24 / med, 2) if med else 0.0,
                "wall_median_s": round(statistics.median(r["wall_s"] for r in runs), 2),
                "runs": runs,
            })

    print()
    print("=" * 88)
    print(f" 玩具实验矩阵 — {args.iters} iters × {args.repeat} 次重复取中位"
          f"（均为训练早期，同 iteration 数）")
    print("=" * 88)
    print(f" {'envs':>6} {'栈':>10} {'迭代耗时':>10} {'吞吐':>14} {'每env效率':>10}")
    print("-" * 88)
    for r in rows:
        print(f" {r['num_envs']:>6} {r['stack']:>10} {r['iter_time_median_s']:>8.3f}s "
              f"{r['env_steps_per_sec']:>11,.0f}/s {r['steps_per_sec_per_env']:>8.2f}")
    print("-" * 88)

    # 每个 envs 档位的提速
    print(" 补丁提速：")
    for n in args.envs:
        o = next((r for r in rows if r["num_envs"] == n and r["stack"] == "official"), None)
        f = next((r for r in rows if r["num_envs"] == n and r["stack"] == "fork"), None)
        if o and f and o["iter_time_median_s"]:
            print(f"   {n:>5} envs: {o['iter_time_median_s']:.3f}s → "
                  f"{f['iter_time_median_s']:.3f}s  "
                  f"({(1 - f['iter_time_median_s'] / o['iter_time_median_s']) * 100:+.1f}%)")
    print("=" * 88)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2))
        print(f"\n报告已写入 {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
