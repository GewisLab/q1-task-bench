# CLAUDE.md — primebot-ascend

> 本仓库是启元 Q1 的**设备抽象层 + NPU 适配 + sim2sim**。机器级总纲见 `/root/CLAUDE.md`。

## 职责

一个事实来源（官方 `primebot_rl_mjlab` + `mjlab`），两个设备栈：

```
官方栈（唯一事实来源）
   │
   ├─ GPU：mujoco_warp CUDA 仿真 + torch cuda 策略
   └─ NPU：原生 MuJoCo CPU 仿真（多进程）+ torch_npu 策略
```

本仓库不复制官方环境实现，只做**设备抽象、跨设备数据面、统一评测、部署导出**。

## 核心模块

| 文件 | 说明 |
|---|---|
| `src/q1_ascend/devices.py` | **设备抽象层**：`resolve_device_plan()` 返回 (policy_device, sim_device, rank, source)；`select_backend()` 选 warp-cuda / native-cpu；`collect_environment()` 采集环境信息 |
| `src/q1_ascend/benchmark.py` | 统一 benchmark：GPU/NPU 同一份代码，指标对齐 mjlab 官方 + 吞吐指标；`official`/`native` 两种模式 |
| `src/q1_ascend/sim2sim.py` | 策略回放 + ONNX 导出（真机部署格式） |
| `src/q1_ascend/envs/tracking_env.py` | 原生 MuJoCo 环境（NPU 模式/无 warp CUDA 时用；公式 1:1 移植官方 MDP） |
| `src/q1_ascend/training/ppo.py` | PPO 训练器（超参与官方 rsl_rl 5.0.1 对齐） |
| `src/q1_ascend/kernels/reward_ops.py` | Triton 奖励融合算子（实验性，见 docs/NPU_KERNELS.md） |

## 设备解析规则（与上游 PR #1 完全一致，勿擅自改）

优先级：
1. `PRIMEBOT_DEVICE` 环境变量（显式覆盖，如 `npu:0`/`cuda:0`/`cpu`）
2. `CUDA_VISIBLE_DEVICES` 非空 → `cuda:{LOCAL_RANK}`（原有行为）
3. `ASCEND_RT_VISIBLE_DEVICES` 非空 → `npu:{LOCAL_RANK}`
4. 否则 `cpu`

NPU 模式下 `sim_device` 固定 `cpu`（Warp 无 NPU 后端），由 rsl_rl 在两端搬运 obs/action。
改这里会破坏与上游 PR #1 的对齐，**任何改动先跟上游 PR #1 的 review 意见走**。

## 架构决策依据（docs/ADAPTATION_PLAN.md）

- **物理留 CPU**：mujoco_warp 只有 CUDA 后端；原生 MuJoCo 多进程在 40 核配额下
  实测 25.7 万物理步/秒，是 warp CPU 后端的 49 倍
- **CPU 仿真 + NPU 策略**与华为 CANN 官方具身智能配方（LQC 样例）同构，属已验证架构
- **单卡足够**：实测 iter=2.15s 中 collect 占 93%、learn 占 7%，瓶颈在 CPU 仿真侧，
  多卡数据并行最多提升约 3.6%（Amdahl）——所以第二张卡用于评估/并行实验
- **对齐度**：与官方 mjlab 实现 10 步开环对标，奖励差 2.7%、观测 RMSE 0.31

## 环境与版本

NPU 侧实测组合：`torch 2.7.1 + torch_npu 2.7.1.post10 + CANN 9.1.0-beta.3`（aarch64，2×910B）。
与 GPU 侧 torch 2.11 **不能共用环境**。

已知坑：
- `torch.logcumsumexp` 在 NPU 走 CPU fallback（带 dim 也不行）
- triton kernel 必须从真实 .py 文件运行（`inspect.getsourcelines` 限制，heredoc/stdin 不行）
- NPUCachingAllocator 的 "32 padding size" 警告属 CANN 行为，无害

## 部署链路

```
checkpoint (.pt) → sim2sim 回放验证 → ONNX 导出 → 启元 Q1 ROS2 SDK（54 个接口）→ 真机
```

Q1 SDK 编译产物在 `/root/autodl-tmp/repos/primebot-q1-sdk/install/`（系统 Python 3.10 编译）。

## 上游协作礼仪

- 本仓库是 GewisLab 维护的**非官方**项目，对外表述不冒充官方
- PR/issue 必须在整条链路验证完成后提交；先 issue 后 PR
- 当前进行中：`PrimebotTech/primebot_rl_mjlab#1`（NPU 后端讨论）+ PR #1（`ascend/device-param` 分支）
- 三个 fork（mjlab / primebot_rl_mjlab / GMR）已标记 `[冗余·待清理]`，**不要在上面开发**

## 文档

`docs/ADAPTATION_PLAN.md`（分层方案）、`docs/VERSION_MATRIX.md`（版本）、
`docs/PARITY_REPORT.md`（对标）、`docs/TRAINING_RESULTS.md`（训练结果）、
`docs/NPU_KERNELS.md`（算子实验）、`notes/DECISIONS.md`（设计决策）。
