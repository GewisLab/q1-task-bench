# Q1 GPU 精度复测报告（2026-12-24 fixed）

- 状态：**采集链路 PASS；动态物理仍未对齐**
- 设备：NVIDIA GeForce RTX 4090D，48GiB，驱动 580.105.08
- 运行时：Python 3.12.3、torch 2.8.0+cu128、MuJoCo 3.7.0、mujoco-warp 3.7.0.1、Warp 1.12.1、ONNX Runtime GPU 1.20.0
- 脚本基线：q1-task-bench `1bec100` + 本轮 dynamics/PPO 计时修复
- 输入 SHA256：
  - `q1_getUp.npz`: `133e79d897eef3d7a2988019245f75b460e5cfac2d7571b4447345aa71db4344`
  - `model_0.pt`: `838deeed9ef0ff9aeb626810a106dc7b195bafd01e2ea71476aa8f9f49a25721`

## 本轮修复

1. 动态物理遇到 done 后手动 reset，再继续采集；`auto_reset=False` 不再报错。
2. Warp contact 计数改为 `contact.dim > 0 and contact.worldid >= 0`。
3. native `nefc/solver_niter` 统一为 `[n]` 维度。
4. env 吞吐公式修正为 `num_envs × 24 × 1000 / median_ms`。
5. PPO 分开记录进程墙钟、iteration、collection、learning 时间。

## 逐 episode 评测

配置：CUDA、256 env、seed 42、101 episodes。

| 指标 | 数值 |
|---|---:|
| 成功率 | 0% |
| 平均 episode 长度 | 5.0198 / 500 |
| 长度 std | 1.0339 |
| 最小 / 最大长度 | 4 / 8 |
| 平均 return | -0.7524 |

每个 episode 的 return、length、termination reason、anchor/body/joint 误差保存在 `eval/episodes.json`。

## Reset 精度

| 对账 | qpos max_abs | qvel max_abs | obs 最大 block 误差 |
|---|---:|---:|---:|
| Warp CUDA vs Warp CPU | 0 | 0 | 2.38e-7 |
| Warp CPU vs native MuJoCo | 2.98e-8 | 3.87e-7 | 3.87e-7 |

## 动态物理精度

三套环境均从同一 reset 状态开始；遇到终止后手动 reset 并继续，记录完整 20 / 100 / 500 步。

| 对账（零动作，500 步） | qpos max_abs | obs max_abs | contact 序列 | done 序列 |
|---|---:|---:|---|---|
| Warp CUDA vs Warp CPU | 0.20567 | 0.01382 | 一致 | 一致 |
| Warp CPU vs native MuJoCo | 0.20261 | 5.84909 | 不一致 | 不一致 |

结论：

- Warp CUDA 与 Warp CPU 的 contact/done 数量序列一致，但 qpos/nefc/solver iteration 已不同。
- 最大差异在**第 1 步**出现，不是长时间累积发散。
- native MuJoCo 与 Warp CPU 的接触、约束和终止语义不同，不能宣称动态物理对齐。
- 旧报告中 contact 恒为 512、native 维度错误的问题已修复；本报告数据为有效元数据。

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
| 1 | 0.176 ms | 0.212 ms |
| 64 | 0.182 ms | 0.206 ms |
| 256 | 0.224 ms | 0.753 ms |

Env 性能（每次 24 步，warmup 5、正式 10 次，官方终止与 auto reset）：

| envs | 中位墙钟 | env-steps/s |
|---:|---:|---:|
| 64 | 749.7 ms | 2048.84 |
| 256 | 713.4 ms | 8612.87 |
| 1024 | 615.5 ms | 39929.62 |
| 4096 | 1162.0 ms | 84597.96 |

完整 PPO：2304 env × 24 steps，1 iteration。

| 指标 | 数值 |
|---|---:|
| iteration | 3.64s |
| collection | 3.42s |
| learning | 0.225s |
| iteration 吞吐 | 15191 env-step/s |
| 进程墙钟（含启动/编译） | 18.52s |
| return code | 0 |

## 结论

- 算子、策略、PPO、ONNX、reset：对齐。
- 动态物理：未对齐，且差异从第 1 步出现。
- 性能口径已修正；PPO 应优先比较 iteration 3.64s，而不是包含启动/编译的 18.52s。
- `model_0.pt` 仍是冒烟 checkpoint，不能作为正式训练精度结论。
