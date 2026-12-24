"""加载 checkpoint，确定性跑 Q1 tracking 并输出指标与轨迹。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from q1_ascend.runtime.evaluation import evaluate_policy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", "--checkpoint", required=True)
    ap.add_argument("--motion", default=None, help="覆盖 Q1_MOTION 环境变量指向的动作文件")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stochastic", action="store_true", help="按策略分布采样动作（默认取均值）")
    ap.add_argument("--steps", type=int, default=None, help="最大控制步数")
    ap.add_argument("--backend", choices=["native", "mjlab"], default="native")
    ap.add_argument("--sim-device", default="cpu")
    ap.add_argument("--official-stack", default=None)
    ap.add_argument("--graph-mode", choices=["eager", "torchair"], default="eager")
    args = ap.parse_args()

    result = evaluate_policy(
        checkpoint=args.ckpt,
        motion_file=args.motion,
        episodes=args.episodes,
        device=args.device,
        stochastic=args.stochastic,
        max_steps=args.steps,
        record_trajectory=True,
        backend=args.backend,
        sim_device=args.sim_device,
        official_stack=args.official_stack,
        graph_mode=args.graph_mode,
    )
    out = Path(args.out or str(Path(args.ckpt).with_suffix(".eval.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "ckpt": str(args.ckpt),
                "device": args.device,
                "summary": result.summary,
                "results": result.episodes,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if result.trajectory is not None:
        import numpy as np

        np.savez_compressed(out.with_suffix(".traj.npz"), qpos=result.trajectory)
    print(json.dumps(result.summary, indent=2, ensure_ascii=False))
    print(f"[DONE] eval written: {out}")


if __name__ == "__main__":
    main()
