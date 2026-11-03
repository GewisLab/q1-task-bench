#!/usr/bin/env python3
"""在 `scene.write_data_to_sim()` 内部逐级计时，定位 CPU 开销（对准 robot entity）。

前两轮的结论与一处修正：

- micro_bench_write_ctrl.py 证明整次调用 CPU 绑定、约 3.9 ms，而裸写入 0.028 ms；
- 但本脚本早期版本用 `next(iter(scene._entities.values()))` 取 entity，拿到的是
  **terrain**（不带执行器），于是误判"_delayed_groups 只有 1 组、循环开销可排除"。
  实测：场景里 terrain 不驱动，**robot** 才是，且 robot 的 4 个
  `DelayedActuatorCfg` 全部走 **custom actuator** 分支（`_custom_actuators=4`），
  `_index_groups`/`_delayed_groups` 都是 0。

所以 `_apply_actuator_controls()` 的真实形态是：

    self._builtin_group.apply_controls(self._data)   # 空转，两组都为 0
    for act in self._custom_actuators:               # 4 个，各带一套 delay
      command = act.get_command(self._data)
      command = act.apply_delay(command)             # 每个 act 自己的 delay buffer
      self._data.write_ctrl(act.compute(command), act.ctrl_ids)

每项同时记墙钟与 CPU 时间，避免把 GPU 争用误判成 Python 开销。

用法：
    python benchmark/micro_bench_delay_chain.py --motion-file <q1_getUp.npz> \
        --num-envs 512 [--iters 300]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from protocol import setup_training_device  # noqa: E402


def timed(fn, iters: int) -> tuple[float, float]:
    """返回 (墙钟/次, CPU/次)，毫秒。"""
    import torch

    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    w0, c0 = time.perf_counter(), time.process_time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return ((time.perf_counter() - w0) / iters * 1000,
            (time.process_time() - c0) / iters * 1000)


def main() -> int:
    parser = argparse.ArgumentParser(description="write_data_to_sim 链路的逐级计时")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    import torch
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

    device = setup_training_device([args.gpu])
    print(f"[INFO] 设备 {device}；{args.num_envs} envs；每项 {args.iters} 次\n")

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[args.gpu])
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = 0
    cfg.agent.seed = 0

    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    scene = env.scene

    # 必须取**被驱动的** entity：场景里还有 terrain（不带执行器）。
    actuated = {n: e for n, e in scene._entities.items() if e.is_actuated}
    if not actuated:
        print("[ERROR] 场景里没有被驱动的 entity", file=sys.stderr)
        return 2
    print("[结构] 场景 entities: " + ", ".join(
        f"{n}(actuated={e.is_actuated})" for n, e in scene._entities.items()))
    ent_name, ent = next(iter(actuated.items()))
    data = ent.data
    customs = list(ent._custom_actuators)
    print(f"[结构] 取 {ent_name!r}: _index_groups={len(ent._builtin_group._index_groups)}, "
          f"_delayed_groups={len(ent._builtin_group._delayed_groups)}, "
          f"_custom_actuators={len(customs)}")
    print(f"[结构] custom 执行器: "
          f"{[type(a).__name__ for a in customs]}")
    for a in customs:
        extra = ""
        if hasattr(a, "delay_min_lag"):
            extra = f", lag=[{a.delay_min_lag},{a.delay_max_lag}]"
        print(f"         - {type(a).__name__}{extra}, ctrl_ids{tuple(a.ctrl_ids.shape)}")
    print()

    rows: list[tuple[str, object]] = [
        ("① scene.write_data_to_sim() 整条", lambda: scene.write_data_to_sim()),
        ("② ent.write_data_to_sim()", lambda: ent.write_data_to_sim()),
        ("③ _apply_actuator_controls()", lambda: ent._apply_actuator_controls()),
        ("④ builtin_group.apply_controls()（应为空转）",
         lambda: ent._builtin_group.apply_controls(data)),
    ]

    def loop_customs():
        for act in customs:
            command = act.get_command(data)
            command = act.apply_delay(command)
            data.write_ctrl(act.compute(command), act.ctrl_ids)

    rows.append(("⑤ 4 个 custom actuator 的循环体", loop_customs))

    if customs:
        a0 = customs[0]

        def one_get_command():
            return a0.get_command(data)

        def one_apply_delay():
            return a0.apply_delay(one_get_command())

        def one_compute():
            return a0.compute(one_apply_delay())

        def one_full():
            data.write_ctrl(one_compute(), a0.ctrl_ids)

        rows.append(("   ⑥ 单个 act.get_command()", one_get_command))
        rows.append(("   ⑦ 单个 act.apply_delay()", one_apply_delay))
        rows.append(("   ⑧ 单个 act.compute()", one_compute))
        rows.append(("   ⑨ 单个 act 完整一趟", one_full))

    print("=" * 80)
    print(f" write_data_to_sim 链路逐级计时（{args.num_envs} envs，robot entity）")
    print("=" * 80)
    print(f" {'层级':<46}{'墙钟':>9}{'CPU':>9}")
    print("-" * 80)
    results = {}
    for label, fn in rows:
        wall, cpu = timed(fn, args.iters)
        results[label] = (wall, cpu)
        flag = "  CPU 绑定" if cpu > wall * 0.7 else "  在等 GPU"
        print(f" {label:<46}{wall:>7.3f}ms{cpu:>7.3f}ms{flag}")
    print("-" * 80)

    whole = results["① scene.write_data_to_sim() 整条"][0]
    print(f"\n 整条 {whole:.3f} ms（其中裸写入约 0.028 ms）")
    if "⑤ 4 个 custom actuator 的循环体" in results:
        loop = results["⑤ 4 个 custom actuator 的循环体"][0]
        print(f" 4 个 custom 循环体占 {loop:.3f} ms，即整条的 {loop / whole * 100:.0f}%")
        if "   ⑨ 单个 act 完整一趟" in results:
            one = results["   ⑨ 单个 act 完整一趟"][0]
            print(f" 单个 act 一趟 {one:.3f} ms × 4 = {one * 4:.3f} ms")
    if "   ⑥ 单个 act.get_command()" in results and "   ⑦ 单个 act.apply_delay()" in results:
        gc = results["   ⑥ 单个 act.get_command()"][0]
        ad = results["   ⑦ 单个 act.apply_delay()"][0] - gc
        cp = results["   ⑧ 单个 act.compute()"][0] - results["   ⑦ 单个 act.apply_delay()"][0]
        print(f" 单个 act 内部分布: get_command {gc:.3f} / apply_delay {ad:.3f} / "
              f"compute {cp:.3f} ms")
    print("=" * 80)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
