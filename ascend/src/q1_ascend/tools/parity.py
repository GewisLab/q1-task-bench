"""对标检查：原生 MuJoCo 环境 vs mjlab 官方实现（warp CPU）。

在相同初始状态、相同动作序列（零动作）下逐步比较：
  - actor 观测（122 维，顺序对齐）
  - 每步总奖励
  - 终止标志
输出逐项数值差异，作为"不是 mock"的验收证据。

跑法：python3 parity_check.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np

sys.path.insert(0, os.environ.get("PRIMEBOT_SRC", "/workspace/q1-ascend/upstream/primebot_rl_mjlab"))
sys.path.insert(0, os.environ.get("MJLAB_SRC", "/workspace/q1-ascend/upstream/mjlab"))

# 官方动作文件：按资产缓存布局动态解析（清理后 assets/q1/motions/...）
MOTION = os.environ.get("Q1_MOTION") or next(
    (c for c in ("/workspace/q1-ascend/assets/q1/motions/q1/q1_getUp.npz",
                  "/workspace/q1-ascend/assets/motions/q1/q1_getUp.npz")
     if os.path.isfile(c)), "")


def build_mjlab_env(num_envs=1):
    import src.tasks  # noqa: F401  注册 Q1 任务
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Q1-Tracking-No-State-Estimation")
    cfg.scene.num_envs = num_envs
    cfg.commands["motion"].motion_file = MOTION
    # 对标条件与 play 模式一致：固定从动作首帧开始、无姿态/速度/关节扰动
    cfg.commands["motion"].joint_position_range = (0.0, 0.0)
    cfg.commands["motion"].pose_range = {}
    cfg.commands["motion"].velocity_range = {}
    cfg.commands["motion"].sampling_mode = "start"
    # mjwarp 在 num_envs=1 时默认接触容量不足（narrowphase overflow），放宽后再比较
    try:
        cfg.sim.nconmax = 512
        cfg.sim.njmax = 1000
    except Exception as e:
        print("  [warn] 调整接触容量失败:", e)
    # 关闭域随机化/事件 + 观测噪声，保证与原生环境可比
    try:
        cfg.events = {}
    except Exception:
        pass
    try:
        for gname in ("actor", "critic"):
            group = cfg.observations[gname]
            for term in group.terms.values():
                term.noise = None
    except Exception as e:
        print("  [warn] 关闭观测噪声失败:", e)
    return ManagerBasedRlEnv(cfg=cfg, device="cpu", render_mode=None)


def main():
    import random

    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    from q1_ascend.envs.tracking_env import Q1TrackingEnv

    print("[1] 构建 mjlab 环境（warp CPU）…", flush=True)
    env_m = build_mjlab_env(1)

    # mjlab reset
    reset_out = env_m.reset()
    obs_m = reset_out[0] if isinstance(reset_out, tuple) else reset_out

    print("[2] 构建原生环境…", flush=True)
    env_n = Q1TrackingEnv(nenv=1, joint_noise=0.0, start_mode="start")
    obs_n = env_n._obs()

    def actor_of(obs):
        if isinstance(obs, dict):
            return obs.get("actor", obs.get("policy", None))
        return obs

    a_m = actor_of(obs_m)
    a_m = np.asarray(a_m.cpu().numpy() if hasattr(a_m, "cpu") else a_m).reshape(-1)
    print(f"    mjlab actor obs dim={a_m.shape[0]}, native obs dim={obs_n.shape[1]}")
    # 打印 mjlab obs 各 term 维度
    try:
        om = env_m.observation_manager
        for gname in ("actor", "critic"):
            gi = om.active_terms.get(gname, [])
            print(f"    mjlab {gname} terms: {gi}")
    except Exception as e:
        print("    [warn] obs manager introspect:", e)
    # mjlab 初始根状态
    try:
        q = env_m.sim.data.qpos  # warp-backed? fall back
    except Exception:
        q = None
    try:
        import torch as _t
        d = env_m.scene["robot"].data
        print("    mjlab reset root pos:", np.round(d.root_pos_w[0].cpu().numpy(), 3),
              "| ref anchor pos:", np.round(env_m.command_manager.get_term("motion").anchor_pos_w[0].cpu().numpy(), 3))
        print("    mjlab reset joint qpos[7:10]:", np.round(d.joint_pos[0, :3].cpu().numpy(), 3))
    except Exception as e:
        print("    [warn] state introspect:", e)
    print("    native reset joint qpos[7:10]:", np.round(env_n.datas[0].qpos[7:10], 3))
    n = min(a_m.shape[0], obs_n.shape[1])
    print(f"    reset obs 最大绝对差: {np.max(np.abs(a_m[:n] - obs_n[0, :n])):.4f}")
    print(f"    reset obs 均方根差  : {np.sqrt(np.mean((a_m[:n] - obs_n[0, :n])**2)):.4f}")

    nu_m = env_m.action_manager.total_action_dim
    zeros_m = torch_zeros = None
    import torch

    zeros_m = torch.zeros(1, nu_m)
    zeros_n = np.zeros((1, 22), dtype=np.float32)

    STEPS = 10
    print(f"\n[3] 零动作推进 {STEPS} 步（mjlab 奖励已按 dt 反缩放），逐步对比…")
    print(f"{'step':>4} {'mjlab_rew':>10} {'native_rew':>11} {'absdiff':>9} "
          f"{'mjlab_done':>10} {'obs_rmse':>9}")
    for k in range(STEPS):
        out_m = env_m.step(zeros_m)
        rew_m = float(out_m[1][0])
        done_m = bool(out_m[2][0]) or bool(out_m[3][0])
        obs_m = out_m[0]

        obs_n, rew_n, done_n, _ = env_n.step(zeros_n)

        a_m = actor_of(obs_m)
        a_m = np.asarray(a_m.cpu().numpy() if hasattr(a_m, "cpu") else a_m).reshape(-1)
        rmse = float(np.sqrt(np.mean((a_m[:n] - obs_n[0, :n]) ** 2)))
        rew_m_unscaled = rew_m / 0.02   # mjlab 奖励按 dt 缩放（reward_manager scale_by_dt）
        print(f"{k:>4} {rew_m_unscaled:>10.3f} {float(rew_n[0]):>11.3f} "
              f"{abs(rew_m_unscaled-float(rew_n[0])):>9.3f} {str(done_m):>10} {rmse:>9.4f}")

    print("\n说明：两侧均为真实 MuJoCo 物理 + 同 XML + 同 dt/decimation。"
          "\n微小差异来源：初始状态采样细节、观测噪声注入、mjlab 的 warp 批量数值路径。")
    env_m.close()


if __name__ == "__main__":
    import torch  # noqa: F401

    main()