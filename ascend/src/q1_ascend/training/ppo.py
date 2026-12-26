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
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _pick_device(preferred: str | None = None) -> str:
    """解析策略设备；显式请求不可用时失败，禁止静默回退 CPU。"""
    from ..devices import resolve_device_plan

    plan = resolve_device_plan(explicit=preferred)
    explicit_request = preferred is not None or bool(os.environ.get("PRIMEBOT_DEVICE"))
    if not _HAS_TORCH:
        if explicit_request:
            raise RuntimeError("显式请求加速设备，但 PyTorch 不可用")
        return "cpu"
    if plan.policy_device.startswith("npu"):
        try:
            import torch_npu  # noqa: F401

            if torch.npu.is_available():
                return plan.policy_device
        except (ImportError, RuntimeError) as exc:
            if explicit_request:
                raise RuntimeError(f"显式请求 {plan.policy_device} 但不可用: {exc}") from exc
            print(f"[WARN] {plan.policy_device} 不可用（{exc}），回退 cpu")
            return "cpu"
        if explicit_request:
            raise RuntimeError(f"显式请求 {plan.policy_device} 但不可用")
        return "cpu"
    if plan.policy_device.startswith("cuda") and not torch.cuda.is_available():
        if explicit_request:
            raise RuntimeError(f"显式请求 {plan.policy_device} 但不可用")
        print(f"[WARN] {plan.policy_device} 不可用（无 NVIDIA GPU），回退 cpu")
        return "cpu"
    return plan.policy_device


@dataclass
class PPOConfig:
    num_envs: int = 1024
    num_workers: int | str = 32
    steps_per_env: int = 24          # rsl_rl num_steps_per_env
    max_iterations: int = 300
    epochs: int = 5
    minibatches: int = 4
    clip: float = 0.2
    clip_actions: float | None = None
    reward_clip: float | None = None
    use_clipped_value_loss: bool = True
    adaptive_lr: bool = True         # rsl_rl 式自适应学习率（按 KL 调整）
    desired_kl: float = 0.01
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    kl_early_stop: bool = True       # 单个 iteration 内 KL 超阈值则提前停止更新
    gamma: float = 0.99
    lam: float = 0.95
    gae_backend: str = "auto"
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
    backend: str = "native"
    sim_device: str = "cpu"
    official_stack: str | None = None
    motion_file: str | None = None
    profile_rollout: bool = False
    post_devices: list[str] | None = None
    post_mode: str = "worker"
    physics_backend: str = "python"
    cpp_threads: int = 8
    recalibrate_workers: bool = False


class EmpiricalNormalizer:
    """rsl_rl EmpiricalNormalization 的等价实现，支持局部增量与全局统计分离。"""

    def __init__(self, dim: int, device: str, eps: float = 1e-8):
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = 0.0
        self.eps = eps
        self._local_count = 0.0
        self._local_mean = torch.zeros(dim, device=device)
        self._local_m2 = torch.zeros(dim, device=device)

    def _merge_global(self, count: float, mean: torch.Tensor, m2: torch.Tensor) -> None:
        if count <= 0:
            return
        if self.count <= 0:
            self.count = float(count)
            self.mean = mean.clone()
            self.var = (m2 / count).clone()
            return
        total = self.count + float(count)
        delta = mean - self.mean
        self.mean = self.mean + delta * float(count) / total
        self.var = (
            self.var * self.count + m2 + delta.pow(2) * self.count * float(count) / total
        ) / total
        self.count = total

    @torch.no_grad()
    def update_local(self, obs: torch.Tensor) -> None:
        batch_count = int(obs.shape[0])
        if batch_count <= 0:
            return
        batch_mean = obs.mean(dim=0)
        batch_m2 = obs.var(dim=0, unbiased=False) * batch_count
        if self._local_count <= 0:
            self._local_count = float(batch_count)
            self._local_mean = batch_mean.clone()
            self._local_m2 = batch_m2.clone()
            return
        total = self._local_count + batch_count
        delta = batch_mean - self._local_mean
        self._local_mean = self._local_mean + delta * batch_count / total
        self._local_m2 = (
            self._local_m2 + batch_m2
            + delta.pow(2) * self._local_count * batch_count / total
        )
        self._local_count = total

    @torch.no_grad()
    def merge_distributed(self, device: str, dist) -> None:
        if self._local_count <= 0:
            return
        count = torch.tensor(self._local_count, dtype=torch.float32, device=device)
        local_count = count.clone()
        local_mean = self._local_mean.clone()
        weighted_mean = local_mean * count
        m2 = self._local_m2.clone()
        dist.all_reduce(count, op=dist.ReduceOp.SUM)
        dist.all_reduce(weighted_mean, op=dist.ReduceOp.SUM)
        dist.all_reduce(m2, op=dist.ReduceOp.SUM)
        global_count = float(count.cpu())
        if global_count <= 0:
            return
        combined_mean = weighted_mean / count
        correction = local_count * (local_mean - combined_mean).pow(2)
        dist.all_reduce(correction, op=dist.ReduceOp.SUM)
        self._merge_global(global_count, combined_mean, m2 + correction)
        self._local_count = 0.0
        self._local_mean = torch.zeros_like(self._local_mean)
        self._local_m2 = torch.zeros_like(self._local_m2)

    @torch.no_grad()
    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        self.update_local(obs)
        self._merge_global(self._local_count, self._local_mean, self._local_m2)
        self._local_count = 0.0
        self._local_mean = torch.zeros_like(self._local_mean)
        self._local_m2 = torch.zeros_like(self._local_m2)
        return self.normalize_only(obs)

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
        # 官方 Q1 配置使用 scalar std；旧 native checkpoint 的 22 维 log_std 会取均值迁移。
        self.log_std = torch.nn.Parameter(torch.zeros(()))

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        migrated = dict(state_dict)
        log_std = migrated.get("log_std")
        if log_std is not None and log_std.numel() > 1 and self.log_std.numel() == 1:
            migrated["log_std"] = log_std.mean()
        return super().load_state_dict(migrated, strict=strict, assign=assign)

    def forward(self, obs):
        return self.actor(obs), self.critic(obs).squeeze(-1)


def sync_normalizer_distributed(normalizer: EmpiricalNormalizer, device: str, dist) -> None:
    """合并本轮局部增量，不重复累计已全局化的历史统计。"""
    normalizer.merge_distributed(device, dist)


def ppo_loss(
    net: ActorCritic,
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor,
    cfg: PPOConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mu, values = net(obs)
    std = net.log_std.exp().expand_as(mu)
    distribution = torch.distributions.Normal(mu, std)
    new_logp = distribution.log_prob(actions).sum(-1)
    ratio = (new_logp - old_logp).exp()
    policy_loss = -torch.minimum(
        ratio * advantages,
        ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advantages,
    ).mean()
    if cfg.use_clipped_value_loss:
        clipped_values = old_values + (values - old_values).clamp(-cfg.clip, cfg.clip)
        value_loss = 0.5 * torch.maximum(
            (values - returns).pow(2),
            (clipped_values - returns).pow(2),
        ).mean()
    else:
        value_loss = 0.5 * (values - returns).pow(2).mean()
    entropy = distribution.entropy().sum(-1).mean()
    loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy
    metrics = {
        "policy": policy_loss,
        "value": value_loss,
        "entropy": entropy,
        "kl": ((ratio - 1) - (new_logp - old_logp)).mean(),
        "clip_frac": ((ratio - 1).abs() > cfg.clip).float().mean(),
    }
    return loss, metrics


def train_ppo(cfg: PPOConfig):
    from q1_ascend.envs.vec_env import MultiProcessVecEnv

    from ..kernels.ppo_ops import apply_timeout_bootstrap, gae_advantages

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    rank = 0
    local_rank = 0
    if distributed:
        import torch.distributed as torch_dist

        if not torch_dist.is_initialized():
            torch_dist.init_process_group(backend="hccl")
        rank = torch_dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        torch.npu.set_device(local_rank)
        device = f"npu:{local_rank}"
    else:
        device = _pick_device(cfg.device)
    is_main = rank == 0

    if device.startswith("npu"):
        from ..hardware import require_supported_npu

        capabilities = require_supported_npu(device)
        if is_main:
            print(
                f"[hardware] family={capabilities.family.value} soc={capabilities.device_name} "
                f"cann={capabilities.cann_version} torch_npu={capabilities.torch_npu_version} "
                f"triton={capabilities.triton_version} cube={capabilities.cube_core_num} "
                f"vector={capabilities.vector_core_num} hbm={capabilities.total_memory_mb}MB",
                flush=True,
            )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    run_dir = Path(cfg.logdir) / time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        (run_dir / "args.yaml").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))
    csv_f = open(run_dir / "train.csv", "w", newline="") if is_main else None  # noqa: SIM115
    csv_w = csv.writer(csv_f) if csv_f is not None else None
    if csv_w is not None:
        csv_w.writerow(["iter", "mean_rew", "mean_ep_ret", "mean_ep_len", "approx_kl",
                        "clip_frac", "policy_loss", "value_loss", "entropy",
                        "steps_per_sec", "terms_json"])

    writer = None
    if is_main:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(run_dir))
        except (ImportError, OSError, RuntimeError):
            writer = None

    if cfg.num_workers == "auto":
        if cfg.backend != "native":
            raise ValueError("--workers auto 仅支持 native backend")
        if distributed:
            raise ValueError("分布式训练不支持 --workers auto，请显式指定每卡 worker 数")
        from ..envs.worker_calibration import calibrate_workers

        calibration = calibrate_workers(
            num_envs=cfg.num_envs,
            seed=cfg.seed,
            start_mode=cfg.start_mode,
            obs_noise=cfg.obs_noise,
            act_delay_max=cfg.act_delay_max,
            motion_file=cfg.motion_file,
            motion_library=cfg.motion_library,
            cache_dir=Path(cfg.logdir) / "worker_calibration",
            reuse=not cfg.recalibrate_workers,
            physics_backend=cfg.physics_backend,
            cpp_threads=cfg.cpp_threads,
        )
        workers = int(calibration["best_workers"])
        if is_main:
            print(
                f"[worker-calibration] quota={calibration['cpu_quota']} "
                f"best={workers} sps={calibration['best_env_steps_per_s']:.1f} "
                f"cache_hit={calibration['cache_hit']}",
                flush=True,
            )
    else:
        workers = int(cfg.num_workers)
        if workers < 1:
            raise ValueError("num_workers 必须 >= 1 或为 auto")

    rank_post_devices = cfg.post_devices
    if (
        not distributed
        and cfg.post_mode == "worker"
        and cfg.post_devices is not None
        and len(cfg.post_devices) == 1
        and workers > 1
    ):
        print(
            "[post-mode] 单 NPU + 多 worker 自动切换为 main 批量后处理，"
            "避免每个 worker 创建 NPU context",
            flush=True,
        )
        cfg.post_mode = "main"
    if distributed and cfg.post_devices is not None:
        if len(cfg.post_devices) != world_size:
            raise ValueError("多卡时 post_devices 数量必须等于 WORLD_SIZE")
        if cfg.post_mode == "worker" and workers != 1:
            raise ValueError("多卡 worker NPU 后处理当前要求每卡 num_workers=1")
        rank_post_devices = [cfg.post_devices[local_rank]]

    if is_main:
        (run_dir / "args.yaml").write_text(
            json.dumps(asdict(cfg), indent=2, ensure_ascii=False)
        )

    start_it = 0
    best_ep_ret = float("-inf")
    if cfg.backend == "mjlab":
        from ..envs.mjlab_env import MjlabVecEnv

        if cfg.motion_library is not None:
            raise ValueError("mjlab 后端使用官方 MotionCommand，暂不支持 native motion_library")
        env = MjlabVecEnv(
            num_envs=cfg.num_envs,
            device=cfg.sim_device,
            motion_file=cfg.motion_file,
            seed=cfg.seed + rank,
            start_mode=cfg.start_mode,
            obs_noise=cfg.obs_noise,
            act_delay_max=cfg.act_delay_max,
            official_stack=cfg.official_stack,
        )
    elif cfg.backend == "native":
        env = MultiProcessVecEnv(
            cfg.num_envs,
            workers,
            seed=cfg.seed + rank,
            obs_noise=cfg.obs_noise,
            act_delay_max=cfg.act_delay_max,
            start_mode=cfg.start_mode,
            motion_library=cfg.motion_library,
            motion_file=cfg.motion_file,
            post_devices=rank_post_devices,
            post_mode=cfg.post_mode,
            physics_backend=cfg.physics_backend,
            cpp_threads=cfg.cpp_threads,
        )
    else:
        raise ValueError(f"未知 backend: {cfg.backend}")
    obs = env.reset()
    act_dim = 22
    obs_dim = obs.shape[1]
    normalizer = EmpiricalNormalizer(obs_dim, device)
    net = ActorCritic(obs_dim, act_dim, cfg.hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    if cfg.resume:
        from ..runtime.checkpoint import load_checkpoint, restore_rng

        ck = load_checkpoint(cfg.resume, map_location="cpu")
        net.load_state_dict(ck.model_state)
        if ck.normalizer is not None:
            nd = ck.normalizer
            normalizer.mean = nd["mean"].to(device)
            normalizer.var = nd["var"].to(device)
            normalizer.count = float(nd["count"])
            normalizer.eps = float(nd.get("eps", normalizer.eps))
        if ck.optimizer_state is not None:
            opt.load_state_dict(ck.optimizer_state)
        restore_rng(ck.raw.get("rng"), device=device)
        start_it = ck.iteration
        best_ep_ret = float(ck.raw.get("best_ep_ret", float("-inf")))
        print(f"[INFO] resumed weights from {cfg.resume} (iter {start_it})", flush=True)

    if distributed:
        for parameter in net.parameters():
            torch_dist.broadcast(parameter.data, src=0)
        if not cfg.resume:
            torch.manual_seed(cfg.seed + rank)

    def sync_normalizer() -> None:
        if distributed:
            sync_normalizer_distributed(normalizer, device, torch_dist)

    def average_gradients() -> None:
        if not distributed:
            return
        for parameter in net.parameters():
            if parameter.grad is not None:
                torch_dist.all_reduce(parameter.grad, op=torch_dist.ReduceOp.SUM)
                parameter.grad.div_(world_size)

    def broadcast_parameters() -> None:
        if distributed:
            for parameter in net.parameters():
                torch_dist.broadcast(parameter.data, src=0)

    sync_normalizer()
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

    print(f"[INFO] device={device} obs_dim={obs_dim} act_dim={act_dim} "
          f"envs={N} workers={workers} steps={T} run={run_dir}", flush=True)

    gstep = 0
    t_start = time.time()

    def sync_device() -> None:
        if cfg.profile_rollout and device.startswith("npu"):
            torch.npu.synchronize()

    for it in range(start_it + 1, cfg.max_iterations + 1):
        t_it = time.time()
        t_roll = time.time()
        term_acc = {}
        n_steps = 0
        profile_h2d_s = profile_policy_s = profile_d2h_s = profile_env_s = 0.0
        with torch.inference_mode():
            for t in range(T):
                sync_device()
                phase_start = time.perf_counter()
                obs_t = torch.as_tensor(obs, device=device)
                sync_device()
                profile_h2d_s += time.perf_counter() - phase_start

                phase_start = time.perf_counter()
                if distributed:
                    normalizer.update_local(obs_t)
                    o = normalizer.normalize_only(obs_t)
                else:
                    o = normalizer(obs_t)
                mu, v = net(o)
                std = net.log_std.exp().expand_as(mu)
                distribution = torch.distributions.Normal(mu, std)
                a = distribution.sample()
                logp = distribution.log_prob(a).sum(-1)
                sync_device()
                profile_policy_s += time.perf_counter() - phase_start

                obs_buf[t] = o
                act_buf[t] = a
                logp_buf[t] = logp
                val_buf[t] = v

                a_env = a if cfg.clip_actions is None else a.clamp(-cfg.clip_actions, cfg.clip_actions)
                phase_start = time.perf_counter()
                action_cpu = a_env.cpu().numpy()
                sync_device()
                profile_d2h_s += time.perf_counter() - phase_start

                phase_start = time.perf_counter()
                next_obs, rew, done, info = env.step(action_cpu)
                profile_env_s += time.perf_counter() - phase_start
                r = torch.as_tensor(rew, dtype=torch.float32, device=device)
                if cfg.reward_clip is not None:
                    r = torch.clamp(r, -cfg.reward_clip, cfg.reward_clip)
                d = torch.as_tensor(done, dtype=torch.float32, device=device)
                # 官方 rsl_rl 在 timeout 步把 gamma*V(s_t) 加进 reward 后再做 GAE。
                timeouts = torch.as_tensor(
                    info.get("time_outs", np.zeros_like(done)),
                    dtype=torch.float32,
                    device=device,
                )
                r = apply_timeout_bootstrap(r, val_buf[t], timeouts, cfg.gamma)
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

        # GAE：默认在 NPU 上使用 Triton 融合 kernel，CPU/不可用时回退 Torch。
        sync_normalizer()
        with torch.inference_mode():
            last_obs = normalizer.normalize_only(torch.as_tensor(obs, device=device))
            _, last_val = net(last_obs)
            adv, returns = gae_advantages(
                rew_buf,
                done_buf,
                val_buf,
                last_val,
                cfg.gamma,
                cfg.lam,
                backend=cfg.gae_backend,
            )

        # PPO update
        b_obs = obs_buf.reshape(T * N, -1)
        b_act = act_buf.reshape(T * N, -1)
        b_logp = logp_buf.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        mb_size = (T * N) // cfg.minibatches
        losses = {key: torch.zeros((), dtype=torch.float32, device=device)
                  for key in ("policy", "value", "entropy", "kl", "clip_frac")}
        n_updates = 0
        stop_early = False
        for _ in range(cfg.epochs):
            if stop_early:
                break
            perm = torch.randperm(T * N, device=device)
            for mb in range(cfg.minibatches):
                idx = perm[mb * mb_size:(mb + 1) * mb_size]
                loss, metric = ppo_loss(
                    net,
                    b_obs[idx],
                    b_act[idx],
                    b_logp[idx],
                    b_adv[idx],
                    b_ret[idx],
                    b_val[idx],
                    cfg,
                )

                opt.zero_grad()
                loss.backward()
                average_gradients()
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
                opt.step()

                with torch.no_grad():
                    for key in losses:
                        losses[key] += metric[key].detach()
                    mb_kl = float(metric["kl"].detach())
                n_updates += 1
                # KL 早停：本 iteration 的策略漂移过大就不再继续更新
                if cfg.kl_early_stop and mb_kl > 2.0 * cfg.desired_kl:
                    stop_early = True
                if distributed:
                    stop_flag = torch.tensor(int(stop_early), dtype=torch.int32, device=device)
                    torch_dist.all_reduce(stop_flag, op=torch_dist.ReduceOp.MAX)
                    stop_early = bool(stop_flag.item())
                if stop_early:
                    break

        broadcast_parameters()
        loss_names = tuple(losses)
        loss_values = torch.stack([losses[name] for name in loss_names]).detach().cpu().numpy()
        losses = {name: float(value) / max(n_updates, 1)
                  for name, value in zip(loss_names, loss_values, strict=True)}

        # 多卡自适应学习率必须使用全局 KL，避免各 rank 的 optimizer/LR 分叉。
        if distributed:
            global_kl = torch.tensor(losses["kl"], dtype=torch.float32, device=device)
            torch_dist.all_reduce(global_kl, op=torch_dist.ReduceOp.SUM)
            losses["kl"] = float(global_kl.cpu()) / world_size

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
              f"lr={opt.param_groups[0]['lr']:.6g} "
              f"iter={dt:.2f}s collect={collect_s:.2f}s learn={learn_s:.2f}s sps={sps:.0f}", flush=True)
        if cfg.profile_rollout:
            print(f"[profile] h2d={profile_h2d_s:.4f}s policy={profile_policy_s:.4f}s "
                  f"d2h={profile_d2h_s:.4f}s env={profile_env_s:.4f}s", flush=True)

        if csv_w is not None:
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
        if is_main and len(recent) >= 100 and mean_ep_ret_s > best_ep_ret:
            best_ep_ret = mean_ep_ret_s
            from ..runtime.checkpoint import save_checkpoint

            save_checkpoint(
                run_dir / "model_best.pt",
                net,
                normalizer,
                it,
                asdict(cfg),
                optimizer=opt,
                best_ep_ret=best_ep_ret,
            )

        if is_main and (it % cfg.save_every == 0 or it == cfg.max_iterations):
            ckpt = run_dir / f"model_{it}.pt"
            from ..runtime.checkpoint import save_checkpoint

            save_checkpoint(
                ckpt,
                net,
                normalizer,
                it,
                asdict(cfg),
                optimizer=opt,
                best_ep_ret=best_ep_ret,
            )
            # 只保留最近 3 个 checkpoint
            ckpts = sorted((p for p in run_dir.glob("model_*.pt") if p.stem.split("_")[1].isdigit()),
                           key=lambda p: int(p.stem.split("_")[1]))
            for old in ckpts[:-3]:
                old.unlink(missing_ok=True)

    env.close()
    if csv_f is not None:
        csv_f.close()
    if writer is not None:
        writer.close()
    if distributed:
        torch_dist.destroy_process_group()
    print(f"[DONE] run dir: {run_dir}", flush=True)
    return str(run_dir)
