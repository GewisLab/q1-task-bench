# 训练记录

> 本文件只记录**对外可复现的正式配置与结果**。日常调参迭代不在此列出。
> 原始日志：`logs/training/`（checkpoint 不入库）。

## 环境（实测）

```
2 × Ascend 910B（HBM 64GB/卡）+ aarch64 CPU，40 核配额（宿主机 640 核）
torch 2.7.1+cpu / torch_npu 2.7.1.post10 / CANN 9.1.0-beta.3
mujoco 3.7.0 / warp-lang 1.12.1 / mujoco-warp 3.7.0.1
triton 3.2.0 + triton-ascend 3.2.1（自定义 kernel 验证通过）
```

## 正式训练配置

```bash
cd primebot-ascend
OMP_NUM_THREADS=1 python3 scripts/train.py \
    --num-envs 2304 --workers 64 --iterations 3000 \
    --logdir logs/training
```

| 项 | 值 |
|---|---|
| 仿真 | 原生 MuJoCo C 库，64 进程 × 32 env，官方碰撞配置（仅 `*_collision`，自碰撞按 ContactSensor 语义） |
| 起始帧 | 官方 adaptive 分箱采样，关节扰动 ±0.1 rad，动作末尾延展 4.8s |
| 执行器 | 位置伺服 + 0-10 物理子步随机延迟（按执行器组、每子步重采样） |
| 观测 | 训练时按官方 std 注入高斯噪声 |
| 策略设备 | Ascend 910B（npu:0） |
| 吞吐 | ~25k env-steps/s，~2.2s/iteration |
| 动作 | 22 维位置目标，scale 0.25 |
| 观测 | 119 维（含参考关节位置/速度、anchor 重力、关节状态、上一步动作） |
| 超参 | 与官方 rsl_rl 配置对齐（详见 `docs/TRAINING_RESULTS.md`） |

## 结果

（Run 完成后填入：ep_ret 曲线、ep_len、KL、评估指标、NPU 利用率）

## 复现与验收

- 物理/奖励对齐：`docs/PARITY_REPORT.md`（与官方 mjlab 实现逐步对比）
- 评估：`python3 scripts/evaluate.py --ckpt <ckpt> --episodes 20 --stochastic`
- 曲线：`python3 plot_curve.py logs/training/<run>/train.csv`
- NPU 参与证据：训练中 `npu-smi info` 显示 AICore ≈ 185%