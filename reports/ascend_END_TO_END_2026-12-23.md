# Q1 Ascend 910B 端到端优化与精度对标报告

日期：2026-12-23

## 1. 仓库与参考基线

| 仓库 | HEAD | 用途 |
|---|---|---|
| `q1-task-bench` | `ea72b07d53ddc5bc9006d4f0ee81ec430ff87416` | NPU 运行时、任务/数据/benchmark |
| `q1-docker` | `6b266b903d0c385dabb74b7f7e9ad5e4471477d6` | 镜像、Compose、CI |
| `mjlab` | `4a19cb64fcc2c25f372d75adf998f8a79f55b727` | 官方环境/物理/管理器 |
| `primebot_rl_mjlab` | `c03c9c76358d2a75c425200f4cef80fd4f02e8a6` | 官方 Q1 任务/资产/奖励/终止 |

官方仓库均已执行 `git pull --ff-only`，确认本地为远端最新。

## 2. 精度契约对齐

### 2.1 模型结构

native MuJoCo 模型已按官方实现重建：

| 项目 | 官方 | native |
|---|---:|---:|
| `nbody` | 28 | 28 |
| `ngeom` | 73 | 73 |
| `nu` | 44（22 motor + 22 position） | 44 |
| `nq` | 29 | 29 |
| timestep | 0.002 | 0.002 |
| integrator | implicitfast | implicitfast |
| iterations / ls_iterations | 10 / 20 | 10 / 20 |
| ccd_iterations | 500 | 500 |

同时对齐了：

- 官方 `BuiltinPositionActuator` 的 kp/kd/effort/armature；
- 官方地形 body 与 plane geom；
- 官方未命名 visual geom 的碰撞属性；
- 22 关节自然序、119 维 actor 观测、22 维动作；
- 奖励 `dt=0.02` 缩放；
- timeout bootstrap；
- scalar policy std。

### 2.2 Reset 观测对账

固定 `q1_getUp.npz`、首帧开始、关闭噪声/事件/延迟：

- 官方 mjlab reset actor obs 与 native reset obs 最大绝对差：`3.87e-7`。
- 参考关节、重力、角速度、关节位置/速度、上一动作各 block 均对齐。

### 2.3 逐步物理对账

官方使用 `mujoco_warp` CPU kernel，native 使用 MuJoCo C 库。完成模型/执行器/碰撞对齐后，仍存在接触求解实现差异：

- 20 步零动作测试中，前 9 步最大 obs 绝对差约 `3.12`；
- 最大 reward 绝对差约 `0.0275`（已按 dt 缩放）；
- 第 9 步出现 done 判定差异。

该差异属于物理后端误差，不再包含 reset、command 时间步、模型维度、执行器或碰撞配置错误。严格复刻官方 Warp CPU 动力学不在本期 native 训练链路范围内；报告保留该差异，不宣称逐步 bit 一致。

## 3. Triton 优化

### 3.1 PPO GAE 融合 kernel

实现：`ascend/src/q1_ascend/kernels/ppo_ops.py`

- 一个 program 处理一个环境；
- 单次 kernel 完成 `T=24` 的 GAE 反向递推；
- 输出 advantages 与 returns；
- 保留 Torch 参考实现，CPU/不可用时自动回退。

Ascend 910B 实测（24×2304）：

| 指标 | 结果 |
|---|---:|
| max advantage abs error | `1.91e-6` |
| max return abs error | `1.91e-6` |
| Torch | `3.36–4.60 ms` |
| Triton | `0.35–0.38 ms` |
| speedup | `9.5–13.0×` |

### 3.2 Reward kernel

原有 body pose reward Triton kernel 保留为实验模块。结论不变：当前 2304 env 规模下 H2D/D2H 成本高于收益，默认训练不启用。

## 4. 端到端冒烟

真实硬件：2×Ascend 910B，单卡 `npu:0` 执行。

链路：

```text
q1-doctor
→ 32 env / 2 workers / 1 PPO iteration
→ checkpoint
→ evaluate
→ sim2sim
→ ONNX export
→ ONNX parity
→ Triton GAE benchmark
```

结果：

- NPU matmul + backward：通过，梯度有限；
- 训练：1 iteration 完成，collect `0.19s`，learn `0.58s`；
- checkpoint resume：从 iter 1 恢复到 iter 2，通过；
- evaluate / sim2sim：均读取同一 checkpoint 与 normalizer；
- ONNX 导出：成功；
- PyTorch CPU / Torch NPU / ONNX Runtime 对账：
  - CPU↔NPU max abs：`5.65e-4`；
  - CPU↔ONNX max abs：`4.27e-4`；
  - NPU↔ONNX max abs：`5.80e-4`；
  - 阈值 `1e-3`，通过。

产物目录：`/workspace/q1/runs/final-verified/`。

## 5. 测试与 CI

- native benchmark 已补齐 `mpkpe/r_mpkpe/ee_pos_error/ee_ori_error/joint_vel_error`，并记录 `episodes_started/completed/unfinished`；质量指标使用固定回合评估，成功率不再只统计已完成回合。
- 32 env / 2 iteration / 2 quality episodes 冒烟：MPKPE `0.0426m`、R-MPKPE `0.0276m`、EE position `0.0433m`、EE orientation `0.2557rad`、joint velocity `8.98rad/s`。

- `pytest`：`23 passed`（含 native Triton 算子、真实环境 NPU 后处理、观测噪声、Warp CPU 后端、Chan normalizer 双卡同步与非法输入校验）；
- motion 文件在 worker spawn 前完成字段、形状、fps、NaN/Inf 校验；损坏文件快速失败，无 Barrier 超时或共享内存泄漏；
- Ruff：改动文件在 `E4/E7/E9/F/I/B` 与复核补充规则集下全部通过；
- Python compileall：通过；
- shell `bash -n`：通过；
- AtomGit workflow 方言：q1-docker 2 个、q1-task-bench 1 个工作流全部通过；
- Compose YAML 与 `docker compose config`：通过；
- Dockerfile 解析与 Hadolint：通过；
- ShellCheck：通过。

新增 CI：

- q1-task-bench CPU 契约/运行时/VecEnv/ONNX 测试；
- q1-task-bench 自托管 NPU 端到端 smoke；
- q1-docker NPU 真机构建与 smoke 分支。

## 6. Docker 集成

`q1-docker` NPU 镜像已改为：

- `linux/arm64` + Python 3.12；
- 不经过 CUDA Torch/mjlab 安装分支；
- 固定 Torch 2.7.1、Torch NPU 2.7.1.post10、Triton Ascend；
- 通过 BuildKit named context 消费 `q1-task-bench/ascend`；
- 构建时校验 `Q1_TASK_BENCH_REF` 与 named context 的 Git HEAD，默认拒绝 dirty `ascend/`；
- 通过只读挂载消费官方 Q1 资产；
- 入口加载宿主 CANN 环境；
- 支持 `ASCEND_DEVICE_ID` 覆盖宿主物理设备号；
- 提供 `npu-doctor`、`npu-smoke`、`npu-train`、`npu-eval`、`npu-sim2sim`、`npu-bench`；
- 可选 `make build-npu-mjlab` 在 NPU 镜像内加入官方 Warp CPU 后端。

当前主机已安装 Docker 27.5.1、Buildx 0.17.1、Compose 2.29.7，`docker compose config` 通过。实际构建仍被当前嵌套容器权限阻断：

- BuildKit：`operation not permitted`（bind mount）；
- legacy builder：`unshare: operation not permitted`。

因此镜像真机构建仍需在具备 `CAP_SYS_ADMIN`/正常 Docker 权限的 910B runner 执行 `make build-npu && make npu-smoke`。

### 6.1 官方 Warp 后端融合

新增 `q1_ascend.envs.mjlab_env.MjlabVecEnv`：

- 直接复用官方 `ManagerBasedRlEnv + RslRlVecEnvWrapper`；
- 保留官方观测、奖励、终止、timeout、域随机化与执行器延迟；
- 策略设备与物理设备解耦；
- 支持 `Warp CPU + NPU policy` 与 `Warp CUDA + CUDA policy`；
- 无 NVIDIA GPU 时 `cuda:0` 明确报错，不静默回退。

已验证：

- Warp CPU + NPU policy：4 env / 1 iteration 训练通过；
- 官方后端 evaluate、sim2sim、benchmark 均通过；
- 官方质量指标由 `src.tasks.tracking.mdp.metrics` 直接计算；
- 本机无 NVIDIA GPU，CUDA 路径完成 guard 测试，未做真实 GPU 运行。

## 8. 进一步 NPU 融合与多卡优化（2026-12-23）

### 8.1 真实 profiling

native 64 env 单步约 `67ms`：

- MuJoCo `mj_step`：约 `31ms`；
- 环境 Python 主循环：约 `12ms`；
- 参考帧重锚定：约 `8ms`；
- robot state/四元数/奖励/观测：约 `16ms`；
- NPU policy：约 `8ms`；
- H2D/D2H：合计约 `1ms`。

结论：不能把 MuJoCo 接触求解搬到 NPU，但可以把参考帧重锚定、奖励和观测从 CPU 热路径迁出。

### 8.2 Native Triton 融合算子

新增 `kernels/native_ops.py`：

- 单 program 处理一个环境；
- 融合参考帧重锚定、9 项奖励、119 维观测；
- 使用常驻 NPU 输入/输出缓冲；
- 保留 NumPy 参考实现和自动回退。

真实环境 5 步对账：

| 指标 | 最大绝对差 |
|---|---:|
| obs | `1.2e-7` |
| reward | `1.0e-7` |
| 各项 reward term | `6.2e-6` |

64 env 性能：

| 路径 | 单步 | 吞吐 |
|---|---:|---:|
| CPU 后处理 | `59.9ms` | `1069 env-step/s` |
| NPU 后处理 | `46.3ms` | `1383 env-step/s` |

提升约 `29%`。单独 kernel 基准相对 Python 参考约 `360–676×`，但端到端收益受 MuJoCo 物理限制。

### 8.3 单卡/双卡 HCCL

新增 torchrun 数据并行：

- 梯度 all-reduce；
- 参数每 iteration 广播；
- normalizer 使用 Chan/Welford 并行合并，包含 rank 间均值差产生的方差项；
- 观测噪声在 NPU 后处理路径保留；
- KL 早停跨卡同步；
- rank 0 保存 checkpoint。

32 env/卡、2 步/迭代实测：

| 配置 | 稳态 iteration | 总 env-step/s |
|---|---:|---:|
| 1×910B | `0.06s` | 约 `1067` |
| 2×910B | `0.08s` | 约 `1600` |

双卡约 `1.5×` 单卡，扩展效率约 `75%`。主要额外开销是 HCCL 梯度同步。

### 8.4 精度边界

- 新增 Triton 算子对 CPU/官方参考均远优于 1% 容差。
- NPU policy 对 CPU policy 的随机观测最大绝对差约 `3.5e-4`，ONNX 对账约 `6e-4`。
- 本机无 NVIDIA GPU，无法新增 GPU 实跑对比；GPU 数字仅来自仓库已有真实基线报告，不以 mock 代替。
- 严格官方 Warp CPU 动力学可使用 `--backend mjlab --sim-device cpu`；native 动态偏差仍然存在。

### 8.5 Ascend C/CANN 建议

当前不建议立即写 Ascend C：

1. Triton 已覆盖重锚定/奖励/观测与 GAE，且数值达标；
2. 当前瓶颈是 MuJoCo 物理和 HCCL，不是单个 NPU kernel；
3. Torch NPU 已提供 matmul、Adam、分布式等成熟 CANN 算子；
4. 只有在 Triton 无法表达、图编译失败或性能仍不达标时，再引入 Ascend C。

下一批候选：PPO clipped loss 融合反向、梯度压缩、常驻 observation buffer、TorchAir 图模式。

## 9. 结论

本期已完成：

1. 官方仓库同步与精度基线建立；
2. native 模型/执行器/碰撞/时间步/奖励/终止契约对齐；
3. checkpoint、normalizer、策略推理、评估、sim2sim、ONNX 接口统一；
4. Triton GAE 融合算子落地并验证约 `10×` 加速；
5. 真实 910B 单卡端到端 smoke；
6. 官方 Warp CPU/CUDA 后端融合，支持 NPU/CUDA 策略与官方物理解耦；
7. q1-docker 与 q1-task-bench 的版本化集成和 CI 入口。

仍需明确保留的风险：

- native MuJoCo 与官方 Warp CPU 存在接触动力学偏差；精度路径可改用 `--backend mjlab --sim-device cpu` 直接使用官方环境；
- Docker 镜像尚未在当前主机实际构建，原因是嵌套容器缺少 mount/unshare 权限；
- 本机无 NVIDIA GPU，Warp CUDA 仅完成实现与 guard 验证；
- 真机 sim2real、manipulation 不在本期范围。
