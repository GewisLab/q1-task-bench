"""加载训练好的 checkpoint，确定性策略跑整集，输出跟踪指标与轨迹。

用法：
  python3 scripts/evaluate.py --ckpt logs/training/<run>/model_best.pt \
      [--motion src/assets/motions/q1/q1_getUp.npz] [--episodes 3]

输出：每集的 return、长度、anchor 位置/朝向误差均值，以及轨迹 npz 路径。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from q1_ascend.envs.tracking_env import (EPISODE_S, OBS_DIM, Q1TrackingEnv, quat_error_magnitude)
from q1_ascend.training.ppo import ActorCritic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion", default=None, help="覆盖 Q1_MOTION 环境变量指向的动作文件")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--stochastic", action="store_true", help="按策略分布采样动作（默认取均值）")
    args = ap.parse_args()

    if args.motion:
        os.environ["Q1_MOTION"] = args.motion

    device = args.device
    try:
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            device = "cpu"
    except Exception:
        device = "cpu"

    ckpt = torch.load(args.ckpt, map_location="cpu")
    net = ActorCritic(OBS_DIM, 22)
    net.load_state_dict(ckpt["model"])
    net.to(device).eval()

    # 训练时用了经验观测归一化，评估必须用同一套统计量
    nd = ckpt.get("normalizer")
    if nd is None:
        raise SystemExit("checkpoint 缺少 normalizer 统计量（训练时未保存），无法正确评估")
    mean = nd["mean"].to(device)
    var = nd["var"].to(device)
    eps = 1e-8

    def norm(obs_np):
        o = torch.as_tensor(obs_np, device=device)
        return (o - mean) / torch.sqrt(var + eps)
    print(f"[INFO] loaded {args.ckpt} (iter {ckpt.get('iter')}) on {device}", flush=True)

    # 评估与官方 play 模式一致：从动作首帧开始、无关节扰动
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0.0, start_mode="start")
    # 关闭噪声：obs 本身就是确定性的（我们没注入噪声）

    n_ep = args.episodes
    results = []
    traj = None
    for ep in range(n_ep):
        env.reset_all()
        ret, steps = 0.0, 0
        pos_errs, ori_errs = [], []
        qpos_log = []
        done = False
        while not done and steps < int(EPISODE_S / 0.02) + 5:
            obs = env._obs()
            with torch.inference_mode():
                mu, _ = net(norm(obs))
                if args.stochastic:
                    std = net.log_std.exp().expand_as(mu)
                    mu = mu + std * torch.randn_like(mu)
            act = mu.clamp(-5, 5).cpu().numpy()
            obs, rew, done_arr, info = env.step(act)
            done = bool(done_arr[0])
            ret += float(rew[0])
            steps += 1
            # 跟踪误差（anchor）
            d = env.datas[0]
            ref = env._motion_at(env.t[0])
            ai = env.body_index[env.anchor_id]
            pos_errs.append(float(np.linalg.norm(d.xpos[ai] - ref["body_pos"][ai])))
            ori_errs.append(float(quat_error_magnitude(d.xquat[ai], ref["body_quat"][ai])))
            qpos_log.append(d.qpos.copy())
        results.append({"episode": ep, "return": ret, "steps": steps,
                        "mean_anchor_pos_err": float(np.mean(pos_errs)),
                        "mean_anchor_ori_err": float(np.mean(ori_errs))})
        print(f"[ep {ep}] return={ret:.1f} steps={steps} "
              f"pos_err={np.mean(pos_errs):.3f} ori_err={np.mean(ori_errs):.3f}", flush=True)
        if traj is None:
            traj = np.stack(qpos_log)

    out = Path(args.out or os.path.join(os.path.dirname(args.ckpt), "eval.json"))
    summary = {
        "episodes": len(results),
        "mean_return": float(np.mean([r["return"] for r in results])),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "mean_anchor_pos_err": float(np.mean([r["mean_anchor_pos_err"] for r in results])),
        "mean_anchor_ori_err": float(np.mean([r["mean_anchor_ori_err"] for r in results])),
        "stochastic": bool(args.stochastic),
    }
    out.write_text(json.dumps({"ckpt": str(args.ckpt), "device": device,
                               "summary": summary, "results": results},
                              indent=2, ensure_ascii=False))
    if traj is not None:
        np.savez_compressed(out.with_suffix(".traj.npz"), qpos=traj)
    print(f"[DONE] eval written: {out}", flush=True)


if __name__ == "__main__":
    main()