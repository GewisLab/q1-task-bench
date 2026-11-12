"""Q1 native-sim + Ascend NPU 的最小但完整的 PPO 训练器。

设计取舍：
  - 与 rsl_rl 5.0.1 默认超参对齐（T=24, epochs=5, minibatches=4, clip=0.2,
    gamma=0.99, lam=0.95, lr=1e-3, max_grad_norm=1.0），但训练循环自持，
    避免 rsl_rl 的 TensorDict VecEnv 协议与多进程 env 的耦合。
  - 观测/动作/优势/损失全程在 NPU 上；只有 env 交互时 obs->NPU、act->CPU 两次拷贝。
  - 所有关键指标写 tensorboard + CSV，便于事后验收。
"""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _pick_device(preferred: str | None = None) -> str:
    """解析策略设备（委托给统一设备抽象层 q1_ascend.devices）。

    优先级：preferred 参数 > PRIMEBOT_DEVICE > CUDA_VISIBLE_DEVICES
    > ASCEND_RT_VISIBLE_DEVICES > cpu。不可用时回退 cpu。
    """
    from ..devices import resolve_device_plan

    plan = resolve_device_plan(explicit=preferred)
    if not _HAS_TORCH:
        return "cpu"
    if plan.policy_device.startswith("npu"):
        try:
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return plan.policy_device
        except Exception:
            pass
        print(f"[WARN] {plan.policy_device} 不可用（torch_npu 缺失或未识别），回退 cpu")
        return "cpu"
    if plan.policy_device.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] {plan.policy_device} 不可用（无 NVIDIA GPU），回退 cpu")
        return "cpu"
    return plan.policy_device


@dataclass
class PPOConfig:
    num_envs: int = 1024
    num_workers: int = 32
    steps_per_env: int = 24          # rsl_rl num_steps_per_env
    max_iterations: int = 300
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    clip_actions: float = 5.0        # 动作限幅（防 action_rate 爆炸）
    reward_clip: float = 50.0        # 单步奖励限幅（防稀有物理事件污染价值函数）
    use_clipped_value_loss: bool = True
    adaptive_lr: bool = True         # rsl_rl 式自适应学习率（按 KL 调整）
    desired_kl: float = 0.01
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    kl_early_stop: bool = True       # 单个 iteration 内 KL 超阈值则提前停止更新
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 1e-3
    entropy_coef: float = 0.005
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    hidden: tuple = (512, 256, 128)
    seed: int = 42
    # None = 按设备解析规则走（PRIMEBOT_DEVICE > CUDA_VISIBLE_DEVICES
    # > ASCEND_RT_VISIBLE_DEVICES > cpu）；显式写 "npu:0"/"cuda:0" 则优先
    device: str | None = None
    logdir: str = "logs/training"
    save_every: int = 50
    resume: str | None = None
    obs_noise: bool = True          # 对齐官方训练：观测高斯噪声
    act_delay_max: int = 10         # 对齐官方：执行器延迟 0-10 步
    start_mode: str = "adaptive"    # 官方自适应分箱采样
    # 多动作库（目录，含 .npy）。None = 单文件路径（Q1_MOTION），仅对标/评估用
    motion_library: str | None = None


class EmpiricalNormalizer:
    """rsl_rl EmpiricalNormalization 的等价实现（running mean/var）。"""

    def __init__(self, dim: int, device: str, eps: float = 1e-8):
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = 0.0
        self.eps = eps

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        # 更新统计量（batch 维度求均值/方差）
        batch_mean = obs.mean(dim=0)
        batch_var = obs.var(dim=0, unbiased=False)
        batch_count = obs.shape[0]
        delta = batch_mean - self.mean
        new_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / new_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / new_count
        self.var = m2 / new_count
        self.count = new_count
        return (obs - self.mean) / torch.sqrt(self.var + self.eps)

    @torch.no_grad()
    def normalize_only(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.mean) / torch.sqrt(self.var + self.eps)


class ActorCritic(torch.nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(512, 256, 128)):
        super().__init__()
        def mlp(out_dim):
            layers, last = [], obs_dim
            for h in hidden:
                layers += [torch.nn.Linear(last, h), torch.nn.ELU()]
                last = h
            layers.append(torch.nn.Linear(last, out_dim))
            return torch.nn.Sequential(*layers)

        self.actor = mlp(act_dim)
        self.critic = mlp(1)
        self.log_std = torch.nn.Parameter(torch.zeros(act_dim))  # init_std=1.0（对齐官方）

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)


def train_ppo(cfg: PPOConfig):
    from q1_ascend.envs.vec_env import MultiProcessVecEnv

    device = _pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    run_dir = Path(cfg.logdir) / time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.yaml").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
    csv_f = open(run_dir / "train.csv", "w", newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["iter", "mean_rew", "mean_ep_ret", "mean_ep_len", "approx_kl",
                    "clip_frac", "policy_loss", "value_loss", "entropy",
                    "steps_per_sec", "terms_json"])

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(run_dir))
    except Exception:
        writer = None

    start_it = 0
    env = MultiProcessVecEnv(cfg.num_envs, cfg.num_workers, seed=cfg.seed,
                             obs_noise=cfg.obs_noise,
                             act_delay_max=cfg.act_delay_max,
                             start_mode=cfg.start_mode,
                             motion_library=cfg.motion_library)
    obs = env.reset()
    act_dim = 22
    obs_dim = obs.shape[1]
    normalizer = EmpiricalNormalizer(obs_dim, device)
    net = ActorCritic(obs_dim, act_dim, cfg.hidden).to(device)
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu")
        net.load_state_dict(ck["model"])
        if "normalizer" in ck:
            nd = ck["normalizer"]
            normalizer.mean = nd["mean"].to(device)
            normalizer.var = nd["var"].to(device)
            normalizer.count = float(nd["count"])
        print(f"[INFO] resumed weights from {cfg.resume} (iter {ck.get('iter')})", flush=True)
        # 迭代计数必须接着来：range(1, max+1) 每次从 1 开始，续训会让日志里的
        # iter 40 实际是全局 2840，报表和曲线全对不上。而且会多跑
        # (已跑迭代数) 个迭代——多训本身没坏处，但计数必须是真的。
        start_it = int(ck.get("iter", 0))
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    T, N = cfg.steps_per_env, cfg.num_envs
    obs_buf = torch.zeros((T, N, obs_dim), device=device)
    act_buf = torch.zeros((T, N, act_dim), device=device)
    logp_buf = torch.zeros((T, N), device=device)
    rew_buf = torch.zeros((T, N), device=device)
    done_buf = torch.zeros((T, N), device=device)
    val_buf = torch.zeros((T, N), device=device)

    ep_ret = np.zeros(N)
    ep_len = np.zeros(N, dtype=np.int64)
    finished_ret, finished_len = [], []
    best_ep_ret = float("-inf")

    print(f"[INFO] device={device} obs_dim={obs_dim} act_dim={act_dim} "
          f"envs={N} workers={cfg.num_workers} steps={T} run={run_dir}", flush=True)

    gstep = 0
    t_start = time.time()
    for it in range(start_it + 1, cfg.max_iterations + 1):
        t_it = time.time()
        t_roll = time.time()
        term_acc = {}
        n_steps = 0
        with torch.inference_mode():
            for t in range(T):
                o = normalizer(torch.as_tensor(obs, device=device))
                mu, v = net(o)
                std = net.log_std.exp().expand_as(mu)
                dist = torch.distributions.Normal(mu, std)
                a = dist.sample()
                logp = dist.log_prob(a).sum(-1)

                obs_buf[t] = o
                act_buf[t] = a
                logp_buf[t] = logp
                val_buf[t] = v

                a_env = a.clamp(-cfg.clip_actions, cfg.clip_actions)
                next_obs, rew, done, info = env.step(a_env.cpu().numpy())
                r = torch.as_tensor(rew, dtype=torch.float32, device=device)
                r = torch.clamp(r, -cfg.reward_clip, cfg.reward_clip)
                d = torch.as_tensor(done, dtype=torch.float32, device=device)
                rew_buf[t] = r
                done_buf[t] = d

                for k, v_ in info["terms"].items():
                    term_acc[k] = term_acc.get(k, 0.0) + v_
                n_steps += 1

                ep_ret += rew
                ep_len += 1
                for i in np.nonzero(done)[0]:
                    finished_ret.append(float(ep_ret[i]))
                    finished_len.append(int(ep_len[i]))
                    ep_ret[i] = 0.0
                    ep_len[i] = 0
                obs = next_obs
                gstep += N

        collect_s = time.time() - t_roll
        t_upd = time.time()

        # GAE
        with torch.inference_mode():
            last_obs = normalizer.normalize_only(torch.as_tensor(obs, device=device))
            _, last_val = net(last_obs)
            adv = torch.zeros((T, N), device=device)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                next_val = last_val if t == T - 1 else val_buf[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + cfg.gamma * next_val * nonterm - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.lam * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + val_buf

        # PPO update
        b_obs = obs_buf.reshape(T * N, -1)
        b_act = act_buf.reshape(T * N, -1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        mb_size = (T * N) // cfg.minibatches
        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0, "clip_frac": 0.0}
        n_updates = 0
        stop_early = False
        for _ in range(cfg.epochs):
            if stop_early:
                break
            perm = torch.randperm(T * N, device=device)
            for mb in range(cfg.minibatches):
                idx = perm[mb * mb_size:(mb + 1) * mb_size]
                o = b_obs[idx]
                mu, v = net(o)
                std = net.log_std.exp().expand_as(mu)
                dist = torch.distributions.Normal(mu, std)
                new_logp = dist.log_prob(b_act[idx]).sum(-1)
                ratio = (new_logp - b_logp[idx]).exp()
                adv_mb = b_adv[idx]

                p_loss = -torch.min(ratio * adv_mb,
                                    ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv_mb).mean()
                if cfg.use_clipped_value_loss:
                    v_old = b_val[idx]
                    v_clipped = v_old + (v - v_old).clamp(-cfg.clip, cfg.clip)
                    v_loss = 0.5 * torch.max((v - b_ret[idx]).pow(2),
                                             (v_clipped - b_ret[idx]).pow(2)).mean()
                else:
                    v_loss = 0.5 * (v - b_ret[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = p_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()

                with torch.no_grad():
                    losses["policy"] += float(p_loss)
                    losses["value"] += float(v_loss)
                    losses["entropy"] += float(ent)
                    mb_kl = float(((ratio - 1) - (new_logp - b_logp[idx])).mean())
                    losses["kl"] += mb_kl
                    losses["clip_frac"] += float(((ratio - 1).abs() > cfg.clip).float().mean())
                n_updates += 1
                # KL 早停：本 iteration 的策略漂移过大就不再继续更新
                if cfg.kl_early_stop and mb_kl > 2.0 * cfg.desired_kl:
                    stop_early = True
                    break

        for k in losses:
            losses[k] /= max(n_updates, 1)

        # rsl_rl 式自适应学习率
        if cfg.adaptive_lr:
            if losses["kl"] > 2.0 * cfg.desired_kl:
                for g in opt.param_groups:
                    g["lr"] = max(g["lr"] / 1.5, cfg.lr_min)
            elif losses["kl"] < 0.5 * cfg.desired_kl:
                for g in opt.param_groups:
                    g["lr"] = min(g["lr"] * 1.5, cfg.lr_max)

        learn_s = time.time() - t_upd
        dt = time.time() - t_it
        it_terms = {k: v / max(n_steps, 1) for k, v in term_acc.items()}
        mean_rew = float(rew_buf.mean())
        mean_ep_ret = float(np.mean(finished_ret[-50:])) if finished_ret else float("nan")
        mean_ep_len = float(np.mean(finished_len[-50:])) if finished_len else float("nan")
        sps = gstep / (time.time() - t_start)

        print(f"[iter {it:4d}/{cfg.max_iterations}] rew={mean_rew:.3f} "
              f"ep_ret={mean_ep_ret:.2f} ep_len={mean_ep_len:.0f} "
              f"kl={losses['kl']:.4f} clip={losses['clip_frac']:.3f} "
              f"vloss={losses['value']:.3f} ent={losses['entropy']:.2f} "
              f"iter={dt:.2f}s collect={collect_s:.2f}s learn={learn_s:.2f}s sps={sps:.0f}", flush=True)

        csv_w.writerow([it, mean_rew, mean_ep_ret, mean_ep_len, losses["kl"],
                        losses["clip_frac"], losses["policy"], losses["value"],
                        losses["entropy"], sps, json.dumps(it_terms)])
        csv_f.flush()
        if writer is not None:
            writer.add_scalar("train/reward", mean_rew, it)
            writer.add_scalar("train/episode_return", mean_ep_ret, it)
            writer.add_scalar("train/episode_length", mean_ep_len, it)
            writer.add_scalar("train/kl", losses["kl"], it)
            writer.add_scalar("train/value_loss", losses["value"], it)
            writer.add_scalar("train/entropy", losses["entropy"], it)
            writer.add_scalar("train/steps_per_sec", sps, it)
            for k, v_ in it_terms.items():
                writer.add_scalar(f"terms/{k}", v_, it)

        # 最优模型（至少完成 100 集后，按最近 100 集平均回报）
        recent = finished_ret[-100:]
        mean_ep_ret_s = float(np.mean(recent)) if len(recent) >= 100 else float("nan")
        if len(recent) >= 100 and mean_ep_ret_s > best_ep_ret:
            best_ep_ret = mean_ep_ret_s
            torch.save({"model": net.state_dict(), "iter": it, "cfg": asdict(cfg),
                        "best_ep_ret": best_ep_ret,
                        "normalizer": {"mean": normalizer.mean.cpu(),
                                       "var": normalizer.var.cpu(),
                                       "count": normalizer.count}},
                       run_dir / "model_best.pt")

        if it % cfg.save_every == 0 or it == cfg.max_iterations:
            ckpt = run_dir / f"model_{it}.pt"
            torch.save({"model": net.state_dict(), "iter": it, "cfg": asdict(cfg),
                        "normalizer": {"mean": normalizer.mean.cpu(),
                                       "var": normalizer.var.cpu(),
                                       "count": normalizer.count}}, ckpt)
            # 只保留最近 3 个 checkpoint
            ckpts = sorted((p for p in run_dir.glob("model_*.pt") if p.stem.split("_")[1].isdigit()),
                           key=lambda p: int(p.stem.split("_")[1]))
            for old in ckpts[:-3]:
                old.unlink(missing_ok=True)

    env.close()
    csv_f.close()
    if writer is not None:
        writer.close()
    print(f"[DONE] run dir: {run_dir}", flush=True)
    return str(run_dir)
