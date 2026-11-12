"""训练质量哨兵：抓"指标劣化但不退出"的情况。

guardian 的崩溃重启只管进程退出。但训练可能 KL 爆炸、ep_len 塌陷、出 NaN
而进程照样跑——那种 silently degraded 的状态更危险，跑满 30001 迭代也是废的。
每小时由 hourly_guardian 调一次，发现异常就写进 guardian_hourly.status。

判据（都在官方配置的合理范围外）：
  approx_kl   > 0.05    官方 desired_kl=0.01，超 5 倍算漂移
  ep_len      相对近 200 迭代的峰值回落 > 60%   策略塌陷
  NaN/inf     任何指标    数值爆了
  entropy     相对初期回落 > 80%   策略坍缩成确定性
退出码 0 = 健康，1 = 有异常（便于 guardian 记录）
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

KL_MAX = 0.05
LEN_DROP = 0.60
ENT_DROP = 0.80


def latest_run(logdir: Path) -> Path | None:
    runs = sorted(logdir.glob("*/train.csv"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def main() -> int:
    logdir = Path("/workspace/q1-ascend/logs/training")
    f = latest_run(logdir)
    if f is None:
        print("[health] 没有训练日志")
        return 0
    rows = list(csv.DictReader(open(f)))
    if len(rows) < 20:
        print(f"[health] 样本太少（{len(rows)}），跳过")
        return 0

    def col(k):
        out = []
        for r in rows:
            try:
                v = float(r[k])
                if math.isfinite(v):
                    out.append(v)
            except (ValueError, KeyError):
                pass
        return out

    problems = []
    for k in ("mean_rew", "mean_ep_ret", "mean_ep_len", "approx_kl", "entropy"):
        bad = [r.get(k) for r in rows
               if r.get(k) and not _finite(r[k])]
        if bad:
            problems.append(f"{k} 出现 NaN/inf（{len(bad)} 处）")

    kl = col("approx_kl")
    if kl and kl[-1] > KL_MAX:
        problems.append(f"approx_kl 末值 {kl[-1]:.4f} > {KL_MAX}（目标 0.01，策略在漂）")

    ln = col("mean_ep_len")
    if len(ln) >= 200:
        peak = max(ln[-200:])
        if peak > 1e-6 and ln[-1] < peak * (1 - LEN_DROP):
            problems.append(
                f"ep_len 从近 200 迭代峰值 {peak:.1f} 掉到 {ln[-1]:.1f}"
                f"（回落 {(1 - ln[-1] / peak) * 100:.0f}%，策略塌陷）")

    ent = col("entropy")
    if len(ent) >= 50 and ent[0] > 1e-6:
        drop = 1 - ent[-1] / ent[0]
        if drop > ENT_DROP:
            problems.append(
                f"entropy 从 {ent[0]:.2f} 掉到 {ent[-1]:.2f}"
                f"（降 {drop * 100:.0f}%，策略坍缩）")

    print(f"[health] {f.parent.name}：{len(rows)} 迭代，"
          f"ep_ret {col('mean_ep_ret')[-1]:.1f}，ep_len {ln[-1]:.1f}，"
          f"kl {kl[-1]:.4f}，entropy {ent[-1]:.2f}")
    if problems:
        print("[health][WARN] " + "；".join(problems))
        return 1
    print("[health] 健康")
    return 0


def _finite(s: str) -> bool:
    try:
        return math.isfinite(float(s))
    except (ValueError, TypeError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
