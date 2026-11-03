#!/usr/bin/env python3
"""拆解官方训练循环的时间去向（定位优化对象，不改官方仓库）。

与 `train_benchmark.py` 的分工：那个给总吞吐数字；这个把每次迭代的时间拆成
策略推理 / 环境步进 / PPO 更新三段，回答"该优化哪一段"。

做法：在**类级别**给官方类的方法包一层计时器，然后照常调用官方的
`scripts/train.py:run_train()`。因为补丁打在类上，run_train 内部实例化出来的
对象自动带上计时，测的就是官方真实链路，仓库里一个字节都不用改。

钩子点（对应 rsl_rl `OnPolicyRunner.learn()` 的循环体）：
  - `RslRlVecEnvWrapper.step`  → 环境：物理 + 观测 + 奖励 + reset
  - `PPO.act`                  → 策略推理（rollout 内）
  - `PPO.update`               → PPO 学习更新

用法：
    python benchmark/profile_train.py --task Q1-Tracking-No-State-Estimation \
        --motion-file <q1_getUp.npz> --num-envs 512 --max-iterations 20 \
        [--repo /root/autodl-tmp/repos/primebot_rl_mjlab] [--deep]

--deep 会继续往环境内部拆（观测管理器 / 奖励管理器 / 仿真 step），
环境段占比高时再用。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import collect_env_info, setup_training_device  # noqa: E402


@dataclass
class Timers:
    """累计各段墙钟时间与调用次数。

    注意 CUDA 是异步的：包在 kernel launch 外面的 perf_counter 量到的是**发射
    时间**，不是执行时间。真正的 GPU 工作量会在下一个同步点显现出来。因此本表
    的正确读法是"哪一段里发生了同步/等待"，而不是"哪一段占了 GPU"。
    要精确到 GPU 时间需要 CUDA event 或 nsys，那是后续工作。
    """

    sections: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    #: 每段的嵌套深度（0 = 顶层）。顶层段才计入合计，避免内外层重复计数。
    depths: dict[str, int] = field(default_factory=dict)
    _depth: int = 0

    def add(self, name: str, dt: float) -> None:
        self.sections[name] = self.sections.get(name, 0.0) + dt
        self.counts[name] = self.counts.get(name, 0) + 1

    def report(self, iters: int, num_envs: int, steps_per_env: int) -> str:
        # 只把顶层段计入合计；嵌套段（深度>0）单列，否则父子相加大于一
        top = {k: v for k, v in self.sections.items() if self.depths.get(k, 0) == 0}
        total = sum(top.values())
        lines = []
        lines.append("=" * 72)
        lines.append(f" 训练循环时间拆解 — {iters} iterations × "
                     f"{num_envs} envs × {steps_per_env} steps/env")
        lines.append("=" * 72)
        lines.append(f" {'段':<30}{'总时间':>10}{'占总计':>9}{'次数':>7}{'每次':>11}")
        lines.append("-" * 72)
        for name, sec in sorted(self.sections.items(), key=lambda kv: -kv[1]):
            n = self.counts[name]
            per = sec / n if n else 0.0
            unit = "ms" if per < 1 else "s"
            per_disp = per * 1000 if unit == "ms" else per
            nested = "  ↳嵌套" if self.depths.get(name, 0) > 0 else ""
            share = sec / total * 100 if total else 0.0
            lines.append(f" {name:<30}{sec:>8.2f}s{share:>8.1f}%"
                         f"{n:>7}{per_disp:>8.2f}{unit:>3}{nested}")
        lines.append("-" * 72)
        lines.append(f" {'顶层合计':<30}{total:>8.2f}s{100.0:>8.1f}%")
        per_iter = total / iters if iters else 0.0
        lines.append(f" 每次迭代 {per_iter:.3f}s；"
                     f"吞吐 {num_envs * steps_per_env * iters / total:,.0f} env-steps/s")
        lines.append("=" * 72)
        return "\n".join(lines)


TIMERS = Timers()


def _wrap(cls, method: str, label: str | None = None):
    """给类方法包一层计时器（保持签名与返回值不变）。

    进入时记录当前嵌套深度，深度 0 的段才是顶层段——合计只累加顶层，
    否则 `RslRlVecEnvWrapper.step` 和它内部调用的 `ManagerBasedRlEnv.step`
    会被重复计数（实测二者都约 46.8s，直接相加会把总量夸大一倍）。
    """
    label = label or f"{cls.__name__}.{method}"
    original = getattr(cls, method)

    def timed(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        depth = TIMERS._depth
        TIMERS.depths.setdefault(label, depth)
        TIMERS._depth += 1
        t0 = time.perf_counter()
        try:
            return original(self, *args, **kwargs)
        finally:
            TIMERS._depth -= 1
            TIMERS.add(label, time.perf_counter() - t0)

    setattr(cls, method, timed)


def _wrap_module_fn(module, name: str, label: str):
    """给模块级函数包计时器（补丁打在模块命名空间上，调用方无需改动）。"""
    original = getattr(module, name)

    def timed(*args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        depth = TIMERS._depth
        TIMERS.depths.setdefault(label, depth)
        TIMERS._depth += 1
        t0 = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            TIMERS._depth -= 1
            TIMERS.add(label, time.perf_counter() - t0)

    setattr(module, name, timed)


def install_hooks(deep: bool) -> None:
    """在导入官方模块后打补丁。"""
    from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
    from rsl_rl.algorithms import PPO

    _wrap(RslRlVecEnvWrapper, "step")
    _wrap(PPO, "act")
    _wrap(PPO, "update")

    if not deep:
        return

    # 往环境内部拆。钩子名按官方 ManagerBasedRlEnv.step() 的真实调用序来
    # （mjlab/src/mjlab/envs/manager_based_rl_env.py:405-430）：
    #   process_action → [decimation×10: apply_action / write_data_to_sim /
    #                    sim.step / scene.update] → termination.compute → 观测
    # 注意 decimation=10，所以 Simulation.step 每个 env step 被调 10 次。
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.observation_manager import ObservationManager
    from mjlab.managers.reward_manager import RewardManager
    from mjlab.managers.termination_manager import TerminationManager
    from mjlab.managers.action_manager import ActionManager

    _wrap(ManagerBasedRlEnv, "step", "env.step(总)")
    _wrap(ActionManager, "process_action", "  动作 process_action")
    _wrap(ActionManager, "apply_action", "  动作 apply_action ×dec")
    _wrap(ObservationManager, "compute", "  观测管理器")
    _wrap(RewardManager, "compute", "  奖励管理器")
    _wrap(TerminationManager, "compute", "  终止判定")
    try:
        from mjlab.sim.sim import Simulation
        from mjlab.scene.scene import Scene
        _wrap(Simulation, "step", "  仿真 physics step ×dec")
        _wrap(Scene, "write_data_to_sim", "  scene.write_data_to_sim ×dec")
        _wrap(Scene, "update", "  scene.update ×dec")
    except ImportError:
        print("[WARN] 拿不到 Simulation/Scene 类，跳过物理段拆解", file=sys.stderr)

    # rollout 循环里 env.step 之外的部分（rsl_rl OnPolicyRunner.learn 循环体）。
    # check_nan 尤其可疑：它对每个观测组做 isnan().any() 再 if 判断，
    # 0 维 CUDA 张量取布尔值会强制同步——等于每步一个全局屏障。
    try:
        import rsl_rl.runners.on_policy_runner as _opr
        _wrap_module_fn(_opr, "check_nan", "  check_nan(每步同步点)")
    except (ImportError, AttributeError) as exc:
        print(f"[WARN] 钩不住 check_nan: {exc}", file=sys.stderr)
    try:
        from rsl_rl.utils.logger import Logger
        _wrap(Logger, "process_env_step", "  logger.process_env_step")
    except ImportError:
        pass
    _wrap(PPO, "process_env_step", "  PPO.process_env_step")


def run_child(args: argparse.Namespace) -> int:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from dataclasses import replace

    from scripts.train import TrainConfig, run_train

    install_hooks(args.deep)

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.agent.max_iterations = args.max_iterations
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    cfg.agent.resume = False
    cfg.agent.logger = args.logger
    cfg.agent.experiment_name = args.experiment_name

    # 设备环境变量必须由我们设，否则 run_train 会静默退化到 cpu
    device = setup_training_device([args.gpu])
    if not device.startswith("cuda") and not args.allow_cpu:
        raise SystemExit(f"训练设备解析为 {device!r}，不是 cuda；确认要测 CPU 请加 --allow-cpu")

    from datetime import datetime
    log_dir = repo / "logs" / "rsl_rl" / args.experiment_name / (
        datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_prof{args.max_iterations}")
    log_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    run_train(args.task, cfg, log_dir)
    wall = time.perf_counter() - t0

    steps_per_env = int(cfg.agent.num_steps_per_env)
    payload = {
        "wall_time_s": round(wall, 3),
        "max_iterations": args.max_iterations,
        "num_envs": args.num_envs,
        "steps_per_env": steps_per_env,
        "task": args.task,
        "device": device,
        "sections": {k: round(v, 4) for k, v in TIMERS.sections.items()},
        "counts": TIMERS.counts,
    }
    print("PROFILE_JSON " + json.dumps(payload), flush=True)
    print(TIMERS.report(args.max_iterations, args.num_envs, steps_per_env), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="官方训练循环时间拆解")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--logger", default="tensorboard", choices=("tensorboard", "wandb"))
    parser.add_argument("--experiment-name", default="q1_tracking_prof")
    parser.add_argument("--deep", action="store_true", help="继续往环境内部拆")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    payload = run_child(args)
    payload["logger"] = args.logger

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
