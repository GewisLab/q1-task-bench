# 启元 Q1 训练链路昇腾 NPU 适配方案（草案 v1）

> 日期：2026-10-30 ｜ 状态：定稿前待外部核实项收敛
> 目标：**云端训练去 N 卡化** —— 物理仿真走 CPU（原生 MuJoCo 多进程，40 核配额），
> 策略网络训练走 2×Ascend 910B（torch_npu）；真机部署链路完全不动。

## 0. 路线总述

```
现状（官方栈）:
  mjlab (mujoco_warp, CUDA) ── obs/act ── rsl_rl (CUDA)          → Jetson/真机

目标栈（我们）:
  本实现 (原生 MuJoCo 多进程, 40 核配额) ── obs/act ── rsl_rl (torch_npu, 2×910B) → 真机不变
```

核心洞察：mjlab 的 env/MDP/reward/manager 逻辑（约 3.4 万行）里，
真正绑死 CUDA 的只有 sim 层的 20 个文件对 `mujoco_warp`/`warp` 的调用；
而 mjwarp 本身**有 CPU 后端**（官方定位"development and debugging"）。
RSL-RL 训练器是纯 torch，torch_npu 直接可用。
因此工作量集中在两处：**设备抽象打通** + **跨设备数据面**。

## 1. 分层工作分解

### L1 设备抽象（工作量最小，收益立现）
- `scripts/train.py`（primebot_rl_mjlab）：`CUDA_VISIBLE_DEVICES` 分支 → 增加
  `NPU_VISIBLE_DEVICES`/`ASCEND_RT_VISIBLE_DEVICES` 分支，device 字符串 `npu:{rank}`。
- `mjlab/src/mjlab/sim/sim.py`：`wp.get_device("npu:0")` 不存在 → 引入
  `sim_device` 与 `policy_device` 分离；sim 固定 `"cpu"`，policy 走 `"npu:X"`。
- 产出可回收为两个上游 PR（改动各 <100 行）。

### L2 跨设备数据面（本方案的心脏，必须实测吞吐）
- 现状：obs 从 warp 数组 `wp.to_torch()` 直出，与策略同设备零拷贝。
- 改造后：obs 在 CPU（mjwarp）→ H2D 到 NPU（策略）→ act 回传。
- 每步数据量极小（Q1 tracking obs 约 1-3KB/env），真正风险是 **每步 kernel launch
  开销**而非带宽。缓解手段：
  1) rollout 多步攒批再上卡（num_steps_per_env=24，天然批次）；
  2) pinned memory + 非拷贝流；
  3) 若 launch 开销主导，考虑 obs 侧小 kernel 用 triton-ascend 写（本机已验证可跑）。
- 验收指标：单卡 4090（mjwarp+CUDA）为基准 1.0，本组合达到 ≥0.3 即算可用。

### L3 rsl_rl on torch_npu（低风险，已预验证）
- rsl-rl-lib 5.0.1（mjlab pin）是纯 torch 代码。
- 本机已验证 torch_npu 跑通：matmul/autograd、gather/index_add、entropy、
  autocast fp16、PPO-clip loss 反传、双卡 HCCL all_reduce。
- 已知坑：`logcumsumexp` 走 CPU fallback（带 dim 也不行），rsl_rl 中如被
  热路径调用需换算子或打 patch（预估影响小）。
- AMP：rsl_rl 用 `torch.autocast`，npu 后端已验证可用。

### L4 仿真并行度（CPU 侧的规模问题）
- mjwarp CPU 后端官方定位是调试级。40 核配额 + 2TB RAM 是可用的资源：
  - mjwarp CPU 模式单进程多 env 共享批处理 kernel（Warp CPU 后端自动 openmp/tbb）；
  - 需要实测：Q1（~23 DoF）在 CPU 上单 env 步长与 512/1024/2048 env 的吞吐曲线；
  - 若单进程并行不足，用多进程 × num_envs 分片 + 多卡各训 shard（PPO 天然支持）。
- 兜底：官方 MuJoCo（C 库）CPU 多线程 + `mujoco` 原生并行，走
  "昇腾官方具身智能配方"路线（**待外部核实**，见 §4）。

### L5 Triton-ascend 自定义算子（可选加速，已验证基座）
- triton_ascend 3.2.1 已在本机跑通自写 kernel（vec_add 误差 0）。
- 候选落点：obs 归一化/奖励计算中的逐元素大核、DWAQ VAE 损失矩阵等
  torch_npu 覆盖不到或不快的算子。

## 2. 仓库与贡献结构（已就位）

- `GewisLab/mjlab`、`GewisLab/primebot_rl_mjlab`、`GewisLab/GMR` 三个 fork
  **与上游 HEAD 逐 commit 一致**（已核实 4a19cb6 / 2153a6c / a7d0682），
  remote `primebot` 已配置 —— fork 工作流完好，无需重建。
- `GewisLab/primebot-ascend`：统一入口仓库，本文件所在。
- 第一个 PR 建议：GMR `cuda:0` → 设备参数化（4 个脚本 9 处，MIT 许可，最浅）。
- issue 方向（PrimebotTech 三个仓库 issue 区目前全空）：
  1. q1-sdk：补 LICENSE（无证仓库对外部贡献者是硬障碍）；
  2. primebot_rl_mjlab：train.py 设备抽象 PR 预告（先 issue 后 PR 的礼节）；
  3. mjlab：CPU 后端训练可行性 + 本组实测数据回帖。

## 3. 版本对齐（实测可用组合）

```
torch 2.7.1 + torch_npu 2.7.1.post10 + CANN 9.1.0-beta.3   ← 本机已装已验证
mujoco 3.9.0 + warp-lang 1.18.0 + mujoco-warp 3.7.0.1       ← aarch64 wheel 实测可得
rsl-rl-lib 5.0.1（mjlab pin）+ numpy 2.2.6                   ← pip 解析通过
triton_ascend 3.2.1（triton 3.2.0 后端）                     ← 本机已验证 kernel 可跑
```

注意：`rsl-rl-lib==5.5.2` 会把 torch 拉到 2.15，与 torch_npu 2.7.1 冲突 ——
**必须锁 5.0.1**（mjlab fork 本来就锁这个版本，正确）。

## 4. 已核实（2026-10-30）

1. **传言不属实**：不存在"官方让 MuJoCo/JAX 提升 2 倍"的发布。真实项目是华为官方
   `CANN/cann-recipes-embodied-ai`（gitcode.com/CANN，539★），其 LQC 样例
   （G1/GO2 足式 RL，12288 env）的"2 倍"是 **8 卡 vs 1 卡（同为 NPU）** 的加速比。
   架构 = CPU C 库 MuJoCo（OpenMP + CPU 亲和）+ torch_npu PPO（8 卡 DDP）
   —— **与本文档主路线完全同构，官方已验证该形态可行**。
   佐证数据：加卡只加速 NN update（11.02→2.80s），CPU 仿真 env step 几乎不动
   （5.14→4.26s）→ L3 吞吐优化的重心应放在仿真侧并行。
2. **MJX 路线排除**：CANN/xla-npu 为 beta 推理后端（单卡、约 16 个 fp32 算子、
   无 release），无法承载 MJX 批量仿真。
3. **AMD 独立印证**（github.com/AMD-Ecosystem/warp issue #28，2026-10-28）：
   MI300X 上移植版 mjwarp 420k steps/s < 同节点多线程 CPU C 库 MuJoCo 1.74M steps/s。
   → 非 CUDA 后端的 Warp 系方案目前打不过 C 库。
4. **L4 修正**：M3 吞吐实测对比两条腿——① mjwarp CPU 后端（mjlab 零改动）；
   ② LQC 式 CPU C 库 MuJoCo 执行器（保留 mjlab env/MDP，物理执行层桥接）。
   华为官方验证过的是②；我们优先测①，慢则切②。

## 5. 里程碑与工程量（人日估计，非难度估计）

| 阶段 | 内容 | 估时 |
|---|---|---|
| 阶段一 | 环境落地：pip 安装四件套 + mjlab fork 安装 + GMR PR | 1-2 天 |
| 阶段二 | L1 设备抽象 + 单 env 端到端（CPU sim + NPU policy）跑通 1 iteration | 3-5 天 |
| 阶段三 | L4 吞吐实测：512/1024/2048 env 曲线，决定分片策略 | 2-3 天 |
| 阶段四 | L2 数据面优化到可用吞吐（≥0.3×4090 基准） | 3-7 天 |
| 阶段五 | Q1 tracking 完整训练（getUp/lie 起步）+ 对齐官方曲线 | 5-10 天 |
| 阶段六 | 文档/推文/PR 回收 | 2-3 天 |
