# Q1 GPU 精度日志采集方案

日期：2026-12-24

## 1. 目的

建立可复现的 GPU 精度与性能基线，用于后续 NPU 对齐。当前 `model_0.pt` 是未充分训练的冒烟 checkpoint，只证明评测链路正常，不作为模型精度结论。

必须区分类别：

1. **官方栈硬件差异**：Warp CUDA vs Warp CPU，判断 GPU/CPU 内核与归约顺序差异。
2. **物理后端语义差异**：Warp CPU vs native MuJoCo CPU，判断接触、约束和积分实现差异。
3. **策略设备差异**：CPU vs CUDA policy，判断网络前向、PPO 更新与 ONNX 差异。
4. **端到端训练质量**：正式训练后同 seed、同预算比较，不能用冒烟 checkpoint 代替。

## 2. 固定输入

所有测试记录并校验：

```text
motion: q1_getUp.npz + SHA256
checkpoint: model_0.pt + SHA256
task: Q1-Tracking-No-State-Estimation
seed: 42
model/config commits: mjlab、primebot_rl_mjlab、q1-task-bench
packages: torch、torch_npu（如有）、mujoco、mujoco_warp、onnxruntime
GPU: model、UUID、driver、CUDA、memory
```

动态物理对账固定：

- `start_mode=start`
- `obs_noise=False`
- `act_delay_max=0`
- 关闭域随机化
- `auto_reset=False`
- 同一初始 qpos/qvel
- 同一动作序列

动作至少三类：

1. 全零；
2. 确定性正弦/阶跃；
3. checkpoint 策略输出。

## 3. 测试层级

### L0 环境清单

输出 `manifest.json`：

- GPU/CPU/NPU 型号与数量；
- 驱动、CANN/CUDA、Python、Torch、MuJoCo、Warp、mjlab 版本；
- 三个仓库 commit；
- motion/checkpoint SHA256；
- 实际执行命令与完整 stdout/stderr。

### L1 评测链路复现

复现当前冒烟评测：

```text
CUDA、256 env、seed 42、101 episodes、model_0.pt、q1_getUp.npz
```

输出：

- 总成功率、平均/中位 episode 长度、return 分布；
- 每个 episode 的 return、length、termination reason；
- anchor/body/joint position、joint velocity 误差；
- 原始 JSON/CSV，不只保存摘要。

当前结果仅作为链路回归基线。

### L2 Reset 精度

比较 Warp CUDA、Warp CPU、native MuJoCo：

- qpos、qvel；
- 119 维 observation 的 8 个 block；
- 参考关节位置/速度；
- 参考 anchor 重力；
- projected gravity、base angular velocity、last action。

输出逐元素最大绝对误差、RMSE、最大相对误差和首个失败索引。

### L3 动态物理对账

分别执行：

1. Warp CUDA vs Warp CPU；
2. Warp CPU vs native MuJoCo。

步数：20 / 100 / 500。每步保存：

- qpos、qvel、qacc；
- body xpos/xquat；
- 119 维 observation 8 个 block；
- 9 项 reward term、total reward；
- done、timeout；
- contact 数量、约束数量、solver iteration（若后端暴露）；
- 可选接触点、法向、穿透深度、约束残差。

保存 `.npz` 原始轨迹和 JSON 摘要。接触项单独判定，不使用统一宽松阈值掩盖状态分叉。

### L4 Policy / PPO / ONNX

固定输入和初始权重，比较 CPU vs CUDA：

1. policy 前向：batch 1/2/63/64/129，actor、critic、log_std；
2. PPO 单步更新：loss、每个参数梯度、每个参数更新；
3. GAE/returns；
4. ONNX export 后 CPU/CUDA/ONNX 三方对账；
5. checkpoint save/load/resume 一致性。

输出 max_abs、max_rel、scaled error 和原始张量摘要。

### L5 性能基准

统一计时方法：

- warmup 5 次；
- 正式测量至少 10 次；
- CUDA 使用 event 或显式 synchronize；
- 报告中位数、P95、吞吐和显存；
- 同时记录 Python/Host 时间与设备时间。

测试：

1. policy batch=1/64/256；
2. 单 env step：64/256/1024/4096 env；
3. 完整 PPO：固定 steps_per_env、batch、worker 数；
4. 至少一组 2304 env × 24 steps 的生产形状。

### L6 正式训练后复评

仅在正式训练完成后执行：

- 同 seed、同 motion、同评测协议；
- GPU 官方栈 vs NPU native/hybrid；
- 比较成功率、return、episode length、MPKPE、R-MPKPE、EE 误差、joint velocity 误差；
- 同时比较训练 SPS、样本效率与最终显存/内存。

## 4. 产物目录

```text
/root/autodl-tmp/q1-results/precision_<date>/
├── manifest.json
├── eval/
│   ├── summary.json
│   └── episodes.csv
├── dynamics/
│   ├── reset_parity.json
│   ├── warp_cuda_vs_cpu.json
│   ├── warp_cpu_vs_native.json
│   ├── zero_actions.npz
│   ├── scripted_actions.npz
│   └── policy_actions.npz
├── policy/
│   ├── forward.json
│   ├── ppo_update.json
│   ├── gae.json
│   └── onnx.json
├── perf/
│   ├── policy.json
│   ├── environment.json
│   └── training.json
└── logs/
```

## 5. 构建要求

GPU 环境需要：

- 官方 `mjlab` 与 `primebot_rl_mjlab` 固定 commit；
- 可用 CUDA 的 PyTorch；
- `mujoco_warp` CUDA 后端；
- `q1-task-bench/ascend` 可安装；
- Q1 资产与 checkpoint 只读挂载；
- 容器使用 `--gpus all`，并保留完整日志。

不需要在 GPU 上安装 Ascend/Triton。GPU 负责建立官方参考基线，NPU 数据在本机采集。

## 6. 验收原则

- 禁止 mock、禁止编造、禁止只交摘要不交原始轨迹；
- 每个数字必须能对应到命令、输入 hash、设备与软件版本；
- kernel 加速不等于端到端加速；
- 冒烟 checkpoint 只验收链路，不验收训练质量；
- 未实跑项目明确标记 `NOT_MEASURED`；
- 精度阈值在原始数据评审后确定，不预先宣称通过。
