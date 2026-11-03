#!/usr/bin/env python3
"""验证"去掉 delay buffer 的两个同步点"是否数值等价、能省多少。

背景（前几轮实测）：`DelayedActuator.compute()` 0.787 ms × 4 个执行器 =
3.15 ms，占 `scene.write_data_to_sim()` 的 86%、整个训练迭代的约 26%。
其内部 `CircularBuffer` 有两处强制 GPU→CPU 同步：

  append():    is_first_push = self._num_pushes == 0
               if torch.any(is_first_push): ...      # 同步点 1
  __getitem__: if torch.all(valid == 0):             # 同步点 2
                   return self._buffer[self._pointer]

本脚本用 monkey-patch 给出去掉这两处同步的版本，然后：
  1. **数值等价**：同 seed、同 RNG 流下，逐位对比优化前后写进 sim 的 ctrl；
  2. **提速**：对比墙钟与 CPU 时间。

等价性论证（改动前必须成立，否则优化无效）：
  - 同步点 1：`torch.any(_num_pushes == 0)` 为真仅当有 env 刚被 reset
    （`reset()` 会把对应位置 0，需要 backfill）。无 reset 时它恒为 False，
    分支体不会执行——所以"无 reset 时跳过该检查"结果完全相同。
    脚本通过对比 reset 前后两段来覆盖这两种情况。
  - 同步点 2：全 0 时 `idx = (pointer - 0) % max_len = pointer`，
    `self._buffer[idx, all_indices]` 与 `self._buffer[pointer]` 取到同样的值，
    两条路径等价；且 lag 均匀取 0..10、512 envs 时全 0 概率约 (1/11)^512 ≈ 0，
    该分支几乎不会命中，却每次都付同步的代价。

不改安装、不建 fork——patch 只在本进程内生效，验证通过后再决定怎么交付。

用法：
    python benchmark/verify_delay_sync_removal.py --motion-file <q1_getUp.npz> \
        --num-envs 512 [--iters 200] [--with-reset]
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


def main() -> int:
    parser = argparse.ArgumentParser(description="验证去掉 delay buffer 同步点的等价性")
    parser.add_argument("--repo", default="/root/autodl-tmp/repos/primebot_rl_mjlab")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--with-reset", action="store_true",
                        help="额外测一段刚发生过 reset 的情况（同步点 1 的真正语义）")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / "src"))
    os.chdir(repo)

    import torch
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.buffers.circular_buffer import CircularBuffer
    from scripts.train import TrainConfig

    device = setup_training_device([args.gpu])
    print(f"[INFO] 设备 {device}；{args.num_envs} envs\n")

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
    ent = next(e for e in env.scene._entities.values() if e.is_actuated)
    data = ent.data

    orig_append = CircularBuffer.append
    orig_getitem = CircularBuffer.__getitem__

    def run_chain(n: int, reset_at: int | None = None):
        """跑 n 次 write_data_to_sim，返回每次写进 sim 的 ctrl 快照。"""
        snaps = []
        for i in range(n):
            if reset_at is not None and i == reset_at:
                # 触发一次 reset：让 _num_pushes 归零，同步点 1 的分支体会执行
                ent.reset(torch.arange(args.num_envs, device=device))
            env.scene.write_data_to_sim()
            snaps.append(data.data.ctrl.clone())
        return snaps

    def bench(n: int):
        for _ in range(20):
            env.scene.write_data_to_sim()
        torch.cuda.synchronize()
        w0, c0 = time.perf_counter(), time.process_time()
        for _ in range(n):
            env.scene.write_data_to_sim()
        torch.cuda.synchronize()
        return ((time.perf_counter() - w0) / n * 1000,
                (time.process_time() - c0) / n * 1000)

    print("=" * 76)
    print(" ① 官方原版")
    print("=" * 76)
    base_wall, base_cpu = bench(args.iters)
    print(f"  write_data_to_sim: 墙钟 {base_wall:.3f} ms / CPU {base_cpu:.3f} ms")
    ref = run_chain(30)
    if args.with_reset:
        ref_reset = run_chain(30, reset_at=10)
    print(f"  已采集 {len(ref)} 个 ctrl 快照作为基准"
          + (f"（另含一段带 reset 的 {len(ref_reset)} 个）" if args.with_reset else ""))

    # ---------- 安装优化版 ----------
    def fast_append(self, d: torch.Tensor) -> None:
        if d.shape[0] != self._batch_size:
            raise ValueError(f"Expected batch size {self._batch_size}, got {d.shape[0]}")
        d = d.to(self._device)
        if self._buffer is None:
            self._pointer = -1
            self._buffer = torch.empty((self._max_len, *d.shape), dtype=d.dtype,
                                       device=self._device)
        self._pointer = (self._pointer + 1) % self._max_len
        self._buffer[self._pointer] = d
        # 同步点 1 移除：仅当确实可能有 env 处于"刚 reset、需要 backfill"状态时才检查。
        # reset() 会把 _num_pushes 对应位置 0；用 Python 侧标志跟踪，无 reset 时
        # 完全跳过 any()——此时 any() 本来也恒为 False，结果完全相同。
        # 标志在本次检查后清除，下次 reset 时由 tracked_reset 重新置位。
        # （env 建在打补丁之前，已有实例没有该属性，用 getattr 兜底为 True。）
        if getattr(self, "_maybe_first_push", True):
            is_first_push = self._num_pushes == 0
            if torch.any(is_first_push):
                self._buffer[:, is_first_push] = d[is_first_push]
            self._maybe_first_push = False
        self._num_pushes += 1

    def fast_getitem(self, key):
        if self._buffer is None:
            raise RuntimeError("Buffer not initialized. Call append() first.")
        if isinstance(key, int):
            key = torch.full((self._batch_size,), key, dtype=torch.long, device=self._device)
        else:
            if key.ndim == 0:
                key = key.expand(self._batch_size)
            key = key.to(device=self._device, dtype=torch.long)
        if key.numel() != self._batch_size:
            raise ValueError(f"Expected batch size {self._batch_size}, got {key.numel()}")
        pushes = self._num_pushes.clamp_min(1)
        valid = torch.minimum(key, pushes - 1).clamp_min(0)
        # 同步点 2 移除：不再用 torch.all(valid == 0) 走捷径。全 0 时
        # idx = (pointer - 0) % max_len = pointer，gather 结果与捷径完全相同。
        idx = torch.remainder(self._pointer - valid, self._max_len)
        return self._buffer[idx, self._all_indices]

    # _maybe_first_push：由 reset() 置位。包一层 reset 来跟踪。
    orig_reset = CircularBuffer.reset

    def tracked_reset(self, *args, **kwargs):
        self._maybe_first_push = True
        return orig_reset(self, *args, **kwargs)

    def init_flag(self):
        if not hasattr(self, "_maybe_first_push"):
            object.__setattr__(self, "_maybe_first_push", True)

    CircularBuffer.append = fast_append
    CircularBuffer.__getitem__ = fast_getitem
    CircularBuffer.reset = tracked_reset
    orig_init = CircularBuffer.__init__

    def init_with_flag(self, *a, **kw):
        orig_init(self, *a, **kw)
        object.__setattr__(self, "_maybe_first_push", True)

    CircularBuffer.__init__ = init_with_flag

    print()
    print("=" * 76)
    print(" ② 优化版（移除两个同步点）")
    print("=" * 76)
    fast_wall, fast_cpu = bench(args.iters)
    print(f"  write_data_to_sim: 墙钟 {fast_wall:.3f} ms / CPU {fast_cpu:.3f} ms")
    got = run_chain(30)
    got_reset = run_chain(30, reset_at=10) if args.with_reset else None

    # ---------- 对比 ----------
    print()
    print("=" * 76)
    print(" ③ 数值等价性对比（逐位）")
    print("=" * 76)
    ok = True
    for i, (a, b) in enumerate(zip(ref, got)):
        if not torch.equal(a, b):
            d = (a - b).abs().max().item()
            print(f"  [FAIL] 第 {i} 次快照不一致，最大差 {d}")
            ok = False
            break
    if ok:
        print(f"  [OK] {len(ref)} 个快照全部逐位相同（torch.equal）")
    if args.with_reset and got_reset is not None:
        ok2 = all(torch.equal(a, b) for a, b in zip(ref_reset, got_reset))
        print(f"  [{'OK' if ok2 else 'FAIL'}] 带 reset 的 {len(ref_reset)} 个快照"
              f"{'全部逐位相同' if ok2 else '不一致'}")
        ok = ok and ok2

    print()
    print(f"  墙钟 {base_wall:.3f} → {fast_wall:.3f} ms"
          f"（{(1 - fast_wall / base_wall) * 100:+.1f}%）")
    print(f"  CPU  {base_cpu:.3f} → {fast_cpu:.3f} ms"
          f"（{(1 - fast_cpu / base_cpu) * 100:+.1f}%）")
    if ok:
        print("\n  判定：数值等价 ✓ —— 该优化可以在不改变任何结果的前提下去做")
    else:
        print("\n  判定：数值不一致 ✗ —— 该优化方案不成立，需重新设计")
    print("=" * 76)

    # 还原，避免影响后续
    CircularBuffer.append = orig_append
    CircularBuffer.__getitem__ = orig_getitem
    CircularBuffer.reset = orig_reset
    CircularBuffer.__init__ = orig_init
    env.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
