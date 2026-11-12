"""按数据集分开评估策略：看泛化到不到位，别只看总均值。

总均值会骗人：17,371 段里 BioMotionLab 占 3547 段，均值被它主导。
分开看才能回答"适配度行不行"——如果某几个数据集显著差，是泛化问题；
如果全都差不多且都在涨，只是训练深度不够。

用法：
    python3 eval_per_dataset.py <ckpt> <lib> [--per-dataset 12] [--episodes 24]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("lib")
    ap.add_argument("--per-dataset", type=int, default=12,
                    help="每个数据集抽几个动作")
    ap.add_argument("--episodes", type=int, default=24, help="每个动作跑几个回合")
    ap.add_argument("--steps", type=int, default=500)
    args = ap.parse_args()

    import torch

    from q1_ascend.envs.motion_library import MotionLibrary
    from q1_ascend.envs.tracking_env import Q1TrackingEnv
    from q1_ascend.training.ppo import ActorCritic, EmpiricalNormalizer

    lib = MotionLibrary(args.lib)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, nm in enumerate(lib.names):
        groups[nm.split("__")[0]].append(i)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hidden = tuple(ck.get("cfg", {}).get("hidden") or (1024, 512, 256))

    rng = np.random.default_rng(0)
    print(f"{'数据集':<26}{'动作数':>7}{'回合':>7}{'ep_len均值':>11}"
          f"{'ep_len中位':>11}{'成功率':>9}{'关节RMSE(mm)':>13}")
    print("-" * 88)

    all_len, all_succ, all_rmse = [], [], []
    for ds in sorted(groups):
        idxs = rng.choice(groups[ds], size=min(args.per_dataset, len(groups[ds])),
                          replace=False)
        lens, succ, rmses = [], [], []
        for mid in idxs:
            env = Q1TrackingEnv(nenv=1, seed=0, start_mode="uniform",
                                motion_library=args.lib)
            env._reset_one(0, mid=int(mid))
            obs_dim = env._obs().shape[1]
            net = ActorCritic(obs_dim, env.nu, hidden)
            net.load_state_dict(ck["model"])
            net.eval()
            norm = EmpiricalNormalizer(obs_dim, "cpu")
            if "normalizer" in ck:
                nd = ck["normalizer"]
                norm.mean = nd["mean"]
                norm.var = nd["var"]
                norm.count = float(nd["count"])

            for ep in range(args.episodes):
                env._reset_one(0, mid=int(mid))
                if ep > 0:
                    # 随机起始，别总从首帧起
                    t = float(rng.uniform(0, max(0.0, env._motion_data(int(mid))["orig_len"] - 1)
                                          / env._motion_data(int(mid))["fps"]))
                    env._reset_one(0, t0=t, mid=int(mid))
                err = []
                for _ in range(args.steps):
                    with torch.no_grad():
                        o = torch.from_numpy(env._obs().astype(np.float32))
                        o = (o - norm.mean) / np.sqrt(norm.var + 1e-8)
                        a = net.actor(o).numpy()
                    ref = env._ref_at(env.t[0], 0)
                    err.append(float(np.sqrt(np.mean(
                        (env.datas[0].qpos[7:7 + env.nu] - ref["joint_pos"]) ** 2))))
                    _, _, done, _ = env.step(a.astype(np.float32))
                    if bool(done[0]):
                        break
                lens.append(env.t[0] / 0.02)
                succ.append(1.0 if env.t[0] >= 10.0 else 0.0)
                rmses.append(float(np.mean(err)) if err else float("nan"))
            del env

        L = np.array(lens)
        print(f"{ds:<26}{len(idxs):>7}{len(lens):>7}{L.mean():>11.1f}"
              f"{np.median(L):>11.1f}{np.mean(succ) * 100:>8.0f}%"
              f"{np.nanmean(rmses) * 1000:>13.1f}")
        all_len += lens
        all_succ += succ
        all_rmse += rmses

    L = np.array(all_len)
    print("-" * 88)
    print(f"{'合计':<26}{'':>7}{len(L):>7}{L.mean():>11.1f}{np.median(L):>11.1f}"
          f"{np.mean(all_succ) * 100:>8.0f}%{np.nanmean(all_rmse) * 1000:>13.1f}")
    print("\n参考：官方单动作收敛基线 ep_len=350（10s 满回合），"
          "ep_len 中位数按数据集看分布比看均值有意义")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
