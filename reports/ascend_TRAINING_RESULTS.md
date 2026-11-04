# 训练结果：Q1 motion-tracking 在昇腾 NPU 上的训练

> 状态：训练运行中，最终数据完成后填入。
> 原始日志：`logs/training/<run>/`（train.csv / events / args.yaml / 曲线 SVG）

## 训练配置（与官方 rsl_rl 配置逐项对齐）

| 项 | 官方 (primebot_rl_mjlab) | 本实现 |
|---|---|---|
| 网络 | 512-256-128 ELU | 同 |
| obs 归一化 | EmpiricalNormalization | 同（running mean/var） |
| init_std | 1.0 | 同 |
| epochs / minibatches | 5 / 4 | 同 |
| lr / 调度 | 1e-3 / adaptive(desired_kl=0.01) | 同 |
| gamma / lam | 0.99 / 0.95 | 同 |
| clip / value 裁剪 | 0.2 / clipped value loss | 同 |
| entropy_coef | 0.005 | 同 |
| steps_per_env | 24 | 同 |
| 并行 envs | 4096（官方） | 2304（本机） |
| 物理后端 | mujoco_warp（NVIDIA） | 原生 MuJoCo 多进程（CPU） |
| 策略设备 | CUDA | **Ascend 910B** |

## 并行配置标定（40 核配额）

| workers × env/worker | env-step/秒 |
|---|---|
| 36 × 32 | 18,305 |
| 48 × 32 | 22,520 |
| 64 × 32 | 25,536 |
| **96 × 24** | **26,516** |

物理仿真在 CPU，NPU 只做策略推理与更新；进程数略高于核数是实测最优
（物理步进之间有等待，超配能提高核利用率）。

## 仿真侧 NPU 算子

奖励计算尝试用 Triton-ascend 融合算子放到 NPU（`src/q1_ascend/kernels/reward_ops.py`）：
数值误差 1.5e-6，但 2304 环境时 H2D/D2H 开销使整体为 CPU 的 0.66×，
8192 环境才打平。默认仍用 CPU 奖励计算，详见 `docs/NPU_KERNELS.md`。

## 结果（完全对齐配置，3000 iteration）

- 平均回合回报：-45 → 95，峰值 230
- 平均回合长度：20 → 45 步（参考动作 350 步）
- KL：稳定在 0.008-0.013（目标 0.01）
- 训练吞吐：约 2.5 万 env-step/s（2.2 s/iteration）
- NPU：训练时 AICore ≈ 185%

## 为什么没有上多卡

单 iteration 实测（2304 envs / 64 workers，NPU 单卡）：

```
iter=2.15s   collect=2.00s（93%）   learn=0.15s（7%）
```

物理仿真在 CPU，且只有 40 核配额；NPU 更新只占 7%。即使双卡数据并行把 learn
减半，总吞吐最多提升约 3.6%（Amdahl），而双卡会引入 HCCL 初始化、进程分片和
通信开销。结论：**这台机器的瓶颈在 CPU 仿真侧，不在 NPU**，多卡没有收益，
因此保持单卡训练，把第二张卡用于评估/并行实验。

第二张卡的实际用途：评估、Triton 算子基准、以及后续多任务并行。

## 引擎侧优化（数值等价，已用 parity 验证）

| 优化 | 效果 |
|---|---|
| 关闭未使用的 MJCF 传感器（`mjDSBL_SENSOR`） | 单步物理 42.4 → 36.7 µs（约 1.18×） |
| 14 个 body 的四元数变换批量向量化 | 与 mju 一致到 1e-16 |
| 执行器延迟 lag 一次性预采样（每控制步 1 次 RNG） | 对齐配置耗时 40.4 → 36.5 ms/32 env |

### 评估（从动作首帧、无关节扰动）

| 评估方式 | 平均回合长度 | 平均回报 | anchor 位置误差 |
|---|---|---|---|
| 确定性（2 集） | 19 步 | 69 | 0.037 m |
| 随机策略（20 集） | 18.8 步 | 38 | 0.037 m |

终止原因：手腕 z 偏差超过 0.15 m 阈值（手臂跟随不足）。

### 对照：固定首帧训练

同样预算下，固定首帧训练可跟到 256 步（5.1 s）。换成官方随机起始后
降到 45 步，说明瓶颈在采样覆盖与样本预算（官方 4096 envs × 30001 iter，
本实现 2304 envs × 3085 iter，约 1/20），不在仿真或训练链路。

## 复现命令

```bash
OMP_NUM_THREADS=1 python3 scripts/train.py --num-envs 2304 --workers 64 \
    --iterations 3000 --logdir logs/training
python3 scripts/evaluate.py --ckpt logs/training/<run>/model_best.pt \
    --episodes 20 --stochastic
```
