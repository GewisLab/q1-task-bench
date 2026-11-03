#!/usr/bin/env python3
"""真机/边缘部署 benchmark：ONNX 推理延迟、内存峰值、与 torch 的数值对账。

对应 `/loop` 计划第 4 项"推理与边缘部署（ONNX 导出、推理延迟、内存占用峰值，
目标是真机/边缘计算可跑）"。

分两个 phase，因为运行环境不同（这是有意的，见下）：

  phase=reference   在 q1-official 环境跑（有 torch + mjlab）
                    → 建 env 做真实 rollout 采集**真实 obs**，
                      用官方 `as_onnx()` 模块跑出 torch 参考动作，存 ground truth。
  phase=onnx        在 q1-deploy venv 跑（只有 onnxruntime + numpy，**故意不带 torch**）
                    → 加载 policy.onnx，同一批 obs 跑推理，
                      与 ground truth 对账，并测延迟与内存。

为什么要分两个环境：真机上不会装 torch。把对账和延迟测量放在一个只有
onnxruntime 的干净 venv 里，测出来的数字才是部署侧的真实数字；
如果和训练环境混在一起，测到的可能是 torch/onnxruntime 混用的结果。

对账判据（对应"精度必须与官方严格一致"）：
  - torch 参考动作 vs onnxruntime 动作，逐元素比 max abs diff；
  - 允许 fp32 累加顺序差异导致的极小偏差（ONNX 的 MatMul/Gemm 与 torch 不完全同序），
    所以判据是"max abs diff < tol"而不是 torch.equal；tol 默认 1e-5，
    同时报告 bit-exact 比例，让"有多一致"是数字而不是形容词。

延迟判据：Q1 控制周期 20ms（decimation 10 × timestep 0.002s）。
策略推理只是其中一环，但它是**每控制周期必做**的一环，
所以报告 batch=1（真机单实例）的 P50/P99 延迟，以及它占 20ms 预算的比例。

用法：
  # 1) 参考（q1-official 环境）
  python benchmark/inference_benchmark.py --phase reference \
      --checkpoint <run_dir> --motion-file src/assets/motions/q1/q1_getUp.npz \
      --output /root/autodl-tmp/artifacts/deploy_ref.npz

  # 2) 对账 + 延迟（q1-deploy venv）
  /root/autodl-tmp/venvs/q1-deploy/bin/python benchmark/inference_benchmark.py \
      --phase onnx --policy <run_dir>/policy.onnx \
      --reference /root/autodl-tmp/artifacts/deploy_ref.npz
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/repos/primebot_rl_mjlab")
PY_OFFICIAL = "/root/miniconda3/envs/q1-official/bin/python"

# Q1 控制周期：decimation 10 × timestep 0.002s = 20ms
CONTROL_PERIOD_MS = 20.0


# ---------------------------------------------------------------------------
# phase=reference：真实 obs + torch 参考动作
# ---------------------------------------------------------------------------
def phase_reference(args) -> int:
    import numpy as np
    import torch
    from dataclasses import asdict, replace

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "src"))
    import os

    os.chdir(REPO)
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from scripts.train import TrainConfig

    ckpt_dir = Path(args.checkpoint).resolve()
    # checkpoint 必须按**迭代数数值**取最新。用 sorted()[-1] 是错的：
    # model_0 / model_1000 / model_500 的字典序把 model_500 排到最后，
    # 于是拿到 model_500 的权重去对 model_1000 导出的 ONNX，差出 1.5 浑然不觉。
    pts = list(ckpt_dir.glob("model_*.pt"))
    if not pts:
        raise FileNotFoundError(f"{ckpt_dir} 下没有 model_*.pt")

    def _iter_of(p: Path) -> int:
        m = re.search(r"model_(\d+)\.pt$", p.name)
        return int(m.group(1)) if m else -1

    pt = max(pts, key=_iter_of)
    print(f"[INFO] checkpoint: {pt.name}（数值序最新；目录内共 {len(pts)} 个）")

    cfg = TrainConfig.from_task(args.task)
    cfg = replace(cfg, motion_file=str(Path(args.motion_file).resolve()),
                  video=False, gpu_ids=[])
    # CPU 设备：策略只是 MLP，设备不影响数值；且完全不与正在跑的 4096-env 训练抢 GPU。
    cfg.env.scene.num_envs = args.num_envs
    cfg.env.seed = args.seed
    cfg.agent.seed = args.seed
    cfg.agent.logger = "tensorboard"

    from src.tasks.tracking.mdp import MotionCommandCfg
    motion_cmd = cfg.env.commands.get("motion")
    if isinstance(motion_cmd, MotionCommandCfg):
        motion_cmd.motion_file = str(Path(args.motion_file).resolve())

    device = "cpu"
    print(f"[INFO] 建 env（device={device}, {args.num_envs} envs）采真实 obs…")
    raw_env = ManagerBasedRlEnv(cfg=cfg.env, device=device)
    # 按官方 play.py/train.py 的同一套包装：runner 需要 VecEnv
    from mjlab.rl import RslRlVecEnvWrapper

    env = RslRlVecEnvWrapper(raw_env, clip_actions=cfg.agent.clip_actions)
    obs = env.reset()

    # 采集真实 obs：跑几步，保存**原始 TensorDict**（不猜组名，见下面）
    n_act = raw_env.action_manager.total_action_dim
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    obs_dicts = []
    for _ in range(args.collect_steps):
        a = torch.randn(env.num_envs, n_act, generator=gen).to(device) * 0.3
        out = env.step(a)
        obs = out[0] if isinstance(out, tuple) else out
        obs_dicts.append({k: v.detach().clone() for k, v in obs.items()})

    # 用官方 runner 加载 checkpoint，拿到和导出 ONNX 时完全相同的模块。
    # 这一串照抄官方 play.py:158-161，不自己发明加载方式。
    from mjlab.tasks.registry import load_runner_cls
    from src.tasks.tracking.rl.runner import MotionTrackingOnPolicyRunner

    runner_cls = load_runner_cls(args.task) or MotionTrackingOnPolicyRunner
    runner = runner_cls(env, asdict(cfg.agent), device=device)
    runner.load(str(pt), load_cfg={"actor": True}, strict=True, map_location=device)
    # as_onnx() 正是 export_policy_to_onnx() 内部用的模块（obs_normalizer+mlp+
    # deterministic_output），所以对账比的是同一个函数，不是"另一个等价实现"。
    onnx_model = runner.alg.get_policy().as_onnx(verbose=False)
    onnx_model.to("cpu").eval()

    # actor 输入怎么拼，必须问策略自己：MLPModel.obs_groups 是**已解析**的组名列表，
    # 官方 forward 就是 torch.cat([obs[g] for g in self.obs_groups], -1)。
    # 不猜 "policy"/"actor" 这类键名——猜错就是静默拿错观测。
    policy = runner.alg.get_policy()
    groups = list(policy.obs_groups)
    print(f"[INFO] actor 观测组 {groups}；"
          f"逐维核对：{[int(od[g].shape[-1]) for g in groups for od in obs_dicts[:1]]}")

    def to_actor_obs(od):
        return torch.cat([od[g] for g in groups], dim=-1)

    obs_np = torch.cat([to_actor_obs(od) for od in obs_dicts], dim=0).numpy()
    print(f"[INFO] 采集 obs {obs_np.shape}"
          f"（min {obs_np.min():.3f} / max {obs_np.max():.3f}）")

    # 只取前 N 个样本做对账（够了，且文件小）
    n = min(args.max_samples, obs_np.shape[0])
    obs_sel = obs_np[:n]
    with torch.no_grad():
        act = onnx_model(torch.from_numpy(obs_sel)).numpy()

    env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # 自己从选定 checkpoint 重新导出一份 ONNX。这样"torch 参考"和"ONNX 被测对象"
    # 必然来自同一份权重，不依赖磁盘上那个 policy.onnx 恰好也是这次导出的。
    # （官方 save() 每次存 checkpoint 都会重导 policy.onnx，但若目录里有多个
    #   checkpoint，磁盘上那份永远只对应最后一个——靠猜就会错，见文件头注释。）
    onnx_path = args.output.with_name("policy_ref.onnx")
    runner.export_policy_to_onnx(str(onnx_path.parent), onnx_path.name)
    print(f"[INFO] 已从 {pt.name} 重新导出 {onnx_path}")

    np.savez(args.output, obs=obs_sel, actions_torch=act,
             checkpoint=str(pt), task=args.task,
             policy_onnx=str(onnx_path))
    print(f"[INFO] 参考动作 {act.shape}；ground truth 已写入 {args.output}")

    # 记录观测统计，供 phase=onnx  sanity check 分布没跑偏
    stats = {
        "obs_shape": list(obs_np.shape), "n_samples": int(n),
        "obs_min": float(obs_np.min()), "obs_max": float(obs_np.max()),
        "obs_mean": float(obs_np.mean()), "obs_std": float(obs_np.std()),
        "actions_min": float(act.min()), "actions_max": float(act.max()),
    }
    print(json.dumps(stats, indent=2))
    return 0




# ---------------------------------------------------------------------------
# phase=onnx：对账 + 延迟 + 内存（只依赖 onnxruntime/numpy）
# ---------------------------------------------------------------------------
def phase_onnx(args) -> int:
    import numpy as np
    import onnxruntime as ort

    ref = np.load(args.reference, allow_pickle=True)
    obs, act_torch = ref["obs"], ref["actions_torch"]
    print(f"[INFO] ground truth: obs {obs.shape}, actions {act_torch.shape}")
    print(f"[INFO] 来自 checkpoint: {str(ref['checkpoint'])}")

    # 默认测参考阶段**自己重新导出**的那份，保证与 torch 参考同源。
    # 想验证磁盘上官方的 policy.onnx，用 --policy 显式指定。
    if args.policy is None:
        args.policy = str(ref["policy_onnx"])
    print(f"[INFO] 被测 ONNX: {args.policy}")

    # ---- 图结构 ----
    import onnx

    model = onnx.load(args.policy)
    n_params = sum(int(np.prod(t.dims)) for t in model.graph.initializer)
    size_kb = Path(args.policy).stat().st_size / 1024
    print(f"[INFO] policy.onnx: {size_kb:.0f} KB, {n_params:,} 参数, "
          f"opset {model.opset_import[0].version}")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(args.policy), so,
                                providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_shape = sess.get_inputs()[0].shape
    # 官方导出用了 dynamic_axes={} → batch 维是**静态 1**。这对真机（单实例）
    # 恰好正确，但也意味着这个文件不能做批量推理。必须按模型声明的形状喂数据。
    static_batch = in_shape[0] if isinstance(in_shape[0], int) and in_shape[0] > 0 else None
    print(f"[INFO] onnxruntime {ort.__version__}；输入 {in_name}{in_shape}"
          f" → 输出 {out_name}{sess.get_outputs()[0].shape}")
    if static_batch == 1:
        print("[INFO] batch 维静态=1（官方 dynamic_axes={}）：真机单实例推理的正确选择，"
              "但该文件不能批量推理；大批量吞吐需另导动态 batch 版本。")

    # ---- 数值对账 ----
    obs_f = np.ascontiguousarray(obs.astype(np.float32))
    if static_batch == 1:
        acts = [sess.run([out_name], {in_name: obs_f[i:i + 1]})[0] for i in range(len(obs_f))]
        act_ort = np.concatenate(acts, axis=0)
    else:
        act_ort = sess.run([out_name], {in_name: obs_f})[0]
    diff = np.abs(act_ort - act_torch)
    max_diff = float(diff.max())
    bit_exact = float((act_ort == act_torch).mean())
    print()
    print("=" * 74)
    print(" 数值对账（torch as_onnx vs onnxruntime）")
    print("=" * 74)
    print(f"  {'max abs diff':<34}{max_diff:>14.3e}")
    print(f"  {'mean abs diff':<34}{diff.mean():>14.3e}")
    print(f"  {'bit-exact 比例':<34}{bit_exact * 100:>13.2f}%")
    print(f"  {'判据 tol':<34}{args.tol:>14.1e}")
    verdict = "✅ 一致" if max_diff < args.tol else "❌ 超出容差"
    print(f"  判定：{verdict}")
    print("=" * 74)
    ok = max_diff < args.tol

    # ---- 延迟 ----
    print()
    print("=" * 74)
    print(f" 推理延迟（控制周期预算 {CONTROL_PERIOD_MS:.0f} ms）")
    print("=" * 74)
    print(f"  {'batch':>8}{'P50 ms':>12}{'P99 ms':>12}{'占20ms预算':>14}")
    print("-" * 74)
    lat = {}
    for b in args.batches:
        if static_batch is not None and b != static_batch:
            print(f"  {b:>8}{'—':>12}{'—':>12}{'跳过（模型静态 batch={static_batch}）':>14}")
            continue
        x = np.ascontiguousarray(obs[:b].astype(np.float32))
        # 预热
        for _ in range(args.warmup):
            sess.run([out_name], {in_name: x})
        ts = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            sess.run([out_name], {in_name: x})
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts = np.array(ts)
        p50, p99 = float(np.percentile(ts, 50)), float(np.percentile(ts, 99))
        lat[b] = {"p50_ms": p50, "p99_ms": p99,
                  "budget_pct": p99 / CONTROL_PERIOD_MS * 100}
        print(f"  {b:>8}{p50:>10.4f}{p99:>12.4f}{p99 / CONTROL_PERIOD_MS * 100:>13.2f}%")
    print("=" * 74)

    # ---- 内存 ----
    import psutil

    rss_gb = psutil.Process().memory_info().rss / 1024 ** 3
    print()
    print("=" * 74)
    print(" 内存占用")
    print("=" * 74)
    print(f"  进程峰值 RSS        {rss_gb * 1024:>10.1f} MB")
    print(f"  onnx 模型文件       {size_kb:>10.1f} KB")
    print(f"  参数量              {n_params:>10,}")
    print(f"  参考：整包 venv     ~{_venv_size_gb():.2f} GB（含 onnxruntime/numpy）")
    print("=" * 74)

    payload = {
        "policy": str(args.policy), "onnxruntime": ort.__version__,
        "model_size_kb": round(size_kb, 1), "n_params": n_params,
        "opset": model.opset_import[0].version,
        "max_abs_diff": max_diff, "mean_abs_diff": float(diff.mean()),
        "bit_exact_ratio": bit_exact, "tol": args.tol, "ok": ok,
        "latency": {str(k): v for k, v in lat.items()},
        "control_period_ms": CONTROL_PERIOD_MS,
        "peak_rss_mb": round(rss_gb * 1024, 1),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\n报告已写入 {args.output}")
    return 0 if ok else 1


def _venv_size_gb() -> float:
    """venv 占用（GB）。注意 du -sh 的单位后缀必须解析，否则 236M 会被当成 236G。"""
    import subprocess

    try:
        out = subprocess.run(["du", "-sh", "/root/autodl-tmp/venvs/q1-deploy"],
                             capture_output=True, text=True, timeout=60).stdout
        if not out:
            return 0.0
        tok = out.split()[0]          # du -sh 形如 "236M"，单位粘在数字后面
        num, unit = tok[:-1], tok[-1].upper()
        return float(num) * {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}.get(unit, 1.0)
    except Exception:  # noqa: BLE001
        return 0.0


def main() -> int:
    p = argparse.ArgumentParser(description="真机/边缘部署 benchmark")
    p.add_argument("--phase", choices=["reference", "onnx"], required=True)
    # reference
    p.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    p.add_argument("--checkpoint", help="run 目录（含 model_*.pt）")
    p.add_argument("--motion-file", default="src/assets/motions/q1/q1_getUp.npz")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--collect-steps", type=int, default=40)
    p.add_argument("--max-samples", type=int, default=2048)
    p.add_argument("--seed", type=int, default=7)
    # onnx
    p.add_argument("--policy", help="policy.onnx 路径；缺省用 reference 阶段重新导出的那份")
    p.add_argument("--reference", help="phase=reference 产出的 npz")
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 64, 4096])
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    if args.phase == "reference":
        if not args.checkpoint:
            p.error("--phase reference 需要 --checkpoint")
        return phase_reference(args)
    if not args.reference:
        p.error("--phase onnx 需要 --reference（--policy 缺省用 reference 阶段重新导出的那份）")
    return phase_onnx(args)


if __name__ == "__main__":
    raise SystemExit(main())
