"""SuperMimic 训练入口（Q1 版）。

官方 `train.py` 只 import `mjlab.tasks` 和 `supermimic.tasks`，任务列表里
没有 Q1。这个包装器先把 Q1 任务注册上，再调官方的 main——不 fork 上游，
上游更新直接受益。

用法（与官方 train.py 完全相同，只是任务 ID 换成 Q1）：
    python3 supermimic_train_q1.py SuperMimic-GenCoord-Q1 \\
        --num-envs 4096 --motion-file <npz> --device npu:0 \\
        --runner.max-iterations 20000

依赖的上游 clone（不常驻，用前现拉）：
    /workspace/q1-ascend/upstream/{supermimic,mjlab,primebot_rl_mjlab}
PYTHONPATH 由 scripts/supermimic_q1_smoke.sh 或下面的 _ensure_path 设置。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path("/workspace/q1-ascend")


def _ensure_path() -> None:
    here = Path(__file__).resolve().parent
    candidates = [
        _ROOT / "gewislab/q1-task-bench/supermimic",
        _ROOT / "upstream/supermimic/src",
        _ROOT / "upstream/mjlab/src",
        _ROOT / "upstream/primebot_rl_mjlab",
    ]
    for p in candidates:
        s = str(p)
        if p.is_dir() and s not in sys.path:
            sys.path.insert(0, s)
    if not (_ROOT / "upstream/supermimic").is_dir():
        raise SystemExit(
            "缺少上游 clone。先拉：\n"
            "  git clone https://github.com/HybridRobotics/supermimic.git "
            "/workspace/q1-ascend/upstream/supermimic\n"
            "  git clone https://github.com/HybridRobotics/mjlab_research.git "
            "/workspace/q1-ascend/upstream/mjlab_research\n"
            "  git clone https://atomgit.com/PrimebotTech/mjlab.git "
            "/workspace/q1-ascend/upstream/mjlab\n"
            "  git clone https://atomgit.com/PrimebotTech/primebot_rl_mjlab.git "
            "/workspace/q1-ascend/upstream/primebot_rl_mjlab")


_ensure_path()

import mjlab.tasks  # noqa: E402,F401
import src.tasks  # noqa: E402,F401  注册 Q1 tracking
import supermimic.tasks  # noqa: E402,F401

import q1_env_cfgs  # noqa: E402,F401  注册 SuperMimic-GenCoord/MaxCoord-Q1
from motion_loader_adapter import (  # noqa: E402
    install_optimizer_fallback,
    install_packed_motion_support,
)

# 给 PrimebotTech 的 MotionLoader 补上 SuperMimic 要的接口
# （motion_ends / root_*_w / fk / body_state，外加打包目录多动作支持）
install_packed_motion_support()
# torch 2.7.1 没有 optim.Muon，fused Adam 也只在 CUDA 上有 —— 等价降级
install_optimizer_fallback()

if __name__ == "__main__":
    from supermimic.scripts.train import main

    main()
