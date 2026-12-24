# Q1 GPU 精度采集报告（2026-12-24）

- 状态：**PASS（采集链路完整）**
- 设备：NVIDIA GeForce RTX 4090D，48GiB，驱动 580.105.08
- 运行时：Python 3.12.3、torch 2.8.0+cu128、MuJoCo 3.7.0、mujoco-warp 3.7.0.1、Warp 1.12.1、ONNX Runtime GPU 1.20.0
- 固定 commit：
  - mjlab `4a19cb64fcc2c25f372d75adf998f8a79f55b727`
  - primebot_rl_mjlab `c03c9c76358d2a75c425200f4cef80fd4f02e8a6`
  - q1-task-bench `e77f63a7ce09bc255cda4783e2f325663105b8d5`
- 输入 SHA256：
  - `q1_getUp.npz`: `133e79d897eef3d7a2988019245f75b460e5cfac2d7571b4447345aa71db4344`
  - `model_0.pt`: `838deeed9ef0ff9aeb626810a106dc7b195bafd01e2ea71476aa8f9f49a25721`

## 结论边界

本报告使用安装冒烟测试产生的 `model_0.pt`。它只用于验证精度采集链路，**不能作为 Q1 正式训练精度结论**。正式训练后必须使用同 seed、同预算复评。

## 逐 episode 评测

配置：CUDA、256 env、seed 42、101 episodes。

| 指标 | 数值 |
|---|---:|
| 成功率 | 0% |
| 平均 episode 长度 | 5.0198 / 500 |
| 长度 std | 1.0339 |
| 最小 / 最大长度 | 4 / 8 |
| 平均 return | -0.7345 |

每个 episode 的 return、length、termination reason、anchor/body/joint 误差均保存在 `eval/episodes.json`。

## Reset 精度

| 对账 | qpos max_abs | qvel max_abs | 119 维 obs 最大 block 误差 |
|---|---:|---:|---:|
| Warp CUDA vs Warp CPU | 0 | 0 | 2.38e-7 |
| Warp CPU vs native MuJoCo | 2.98e-8 | 3.87e-7 | 3.87e-7 |

Reset 原始状态保存在 `dynamics/reset_*.npz`。

## 动态物理精度

覆盖零动作、确定性脚本动作、checkpoint 策略动作；每组保存 20 / 100 / 500 步原始轨迹。

| 对账（零动作，500 步） | qpos max_abs | qpos RMSE | obs max_abs |
|---|---:|---:|---:|
| Warp CUDA vs Warp CPU | 0.20596 | 0.005337 | 见 manifest |
| Warp CPU vs native MuJoCo | 0.84445 | 0.20308 | 见 manifest |

轨迹包含 qpos/qvel/qacc、body xpos/xquat、119 维 observation 的 8 个 block、9 项 reward、total reward、done/timeout、contact 数、constraint 数、solver iteration。

## Policy / PPO / ONNX

- Policy batch 1/2/63/64/129 的 CPU vs CUDA action 最大绝对误差不超过 `1.08e-6`。
- batch 64 action 最大绝对误差：`8.34e-7`。
- PPO loss 一致；梯度与参数更新差异见 `manifest.json`。
- GAE advantages / returns CPU vs CUDA 逐位一致。
- ONNX CPU 与 Torch CPU 最大绝对误差：`3.58e-7`。
- ONNX CUDA 与 Torch CPU 最大绝对误差：`3.58e-7`。
- checkpoint save/load round-trip 通过。

## 性能

Policy CUDA event 计时，warmup 5、正式 10 次：

| batch | 中位延迟 | P95 |
|---|---:|---:|
| 1 | 0.231 ms | 1.751 ms |
| 64 | 0.281 ms | 0.289 ms |
| 256 | 0.290 ms | 0.300 ms |

Env 性能（每次 24 步，warmup 5、正式 10 次）：

| envs | 中位墙钟 | env-steps/s |
|---:|---:|---:|
| 64 | 486.8 ms | 49.30 |
| 256 | 473.2 ms | 50.71 |
| 1024 | 572.3 ms | 41.94 |
| 4096 | 1101.5 ms | 21.79 |

完整 PPO：2304 env × 24 steps，1 iteration，墙钟 **14.25s**，return code 0。

## 复现

```bash
python benchmark/run_benchmark.py gpu-precision \
  --repo /root/autodl-tmp/repos/primebot_rl_mjlab \
  --bench /root/autodl-tmp/q1-task-bench \
  --motion /root/autodl-tmp/q1-stack/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz \
  --checkpoint /root/autodl-tmp/q1-stack/primebot_rl_mjlab/logs/rsl_rl/q1_tracking/2026-12-24_11-43-55_q1_install_smoke/model_0.pt \
  --output /root/autodl-tmp/q1-results/precision_2026-12-24
```

完整 stdout/stderr 保存在 `logs/stdout_stderr.log`。
