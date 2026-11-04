# Q1 Ascend — 统一入口（GPU / NPU 双栈）

启元 Q1（探索版）训练与评测的**统一入口**：设备抽象、统一 benchmark、sim2sim。

> 非官方项目。本仓库由 GewisLab 维护，与启元机器人官方无隶属关系。
> 上游资产（URDF/MJCF/motion）遵守各自仓库的许可与使用声明，本仓库只引用不分发。

## 架构：一个事实来源，两个设备栈

```
PrimebotTech/primebot_rl_mjlab   ← 官方环境与任务（唯一事实来源）
        │  （上游 PR #1：设备解析）
        ▼
q1_ascend/devices.py             ← 本仓库：设备抽象层
        │
        ├─ GPU：mujoco_warp CUDA 仿真 + torch cuda 策略
        └─ NPU：原生 MuJoCo 多进程仿真 + torch_npu 策略
        │
        ▼
q1_ascend/benchmark.py           ← 统一 benchmark（GPU/NPU 同一份代码）
        │
        ▼
reports/                         ← 结构化对标报告
```

## 目录

```
src/q1_ascend/
├── devices.py          # 设备抽象层（policy_device / sim_device 分离）
├── benchmark.py        # 统一 benchmark（指标对齐 mjlab 官方）
├── envs/               # 原生 MuJoCo 环境（NPU 模式 / 无 warp CUDA 时使用）
├── training/           # PPO 训练器（原生 MuJoCo 后端）
├── kernels/            # Triton 奖励融合算子（实验性）
└── tools/              # evaluate / parity / plot
scripts/                # 入口脚本
docs/                   # 技术文档（保留）
```

## 快速开始

```bash
pip install -r requirements.txt
pip install -e .

# GPU（官方栈路径， mujoco_warp CUDA 后端）
PRIMEBOT_DEVICE=cuda:0 python scripts/train.py --num-envs 4096

# NPU（原生 MuJoCo 后端，策略上卡）
PRIMEBOT_DEVICE=npu:0 python scripts/train.py --num-envs 2304 --workers 64

# 统一 benchmark（两侧同一命令）
python scripts/benchmark.py --task Q1-Tracking-No-State-Estimation --episodes 100
```

## 设备解析规则

| 环境变量 | 结果 |
|---|---|
| `PRIMEBOT_DEVICE=npu:0` | 策略 npu:0，仿真 cpu |
| `PRIMEBOT_DEVICE=cuda:0` | 策略 cuda:0，仿真 cuda:0 |
| `CUDA_VISIBLE_DEVICES=0` | 策略 cuda:0，仿真 cuda:0（原有行为） |
| `ASCEND_RT_VISIBLE_DEVICES=0` | 策略 npu:0，仿真 cpu |
| 均未设置 | cpu |

与上游 PR #1 的 `resolve_training_device()` 优先级一致，便于逐项对齐。

## benchmark 指标

与 mjlab 官方 `scripts/benchmarks/generate_report.py` 对齐：

`success_rate` / `mpkpe` / `r_mpkpe` / `ee_pos_error` / `ee_ori_error` / `joint_vel_error`

另加吞吐：`env_steps_per_sec` / `physics_steps_per_sec` / `device_utilization`

## 文档

| 文档 | 内容 |
|---|---|
| `docs/ADAPTATION_PLAN.md` | 分层适配方案与工程量 |
| `docs/VERSION_MATRIX.md` | 实测版本组合与依赖约束 |
| `docs/PARITY_REPORT.md` | 与官方实现的对标方法与结果 |
| `docs/TRAINING_RESULTS.md` | 训练配置、结果与评估指标 |
| `docs/NPU_KERNELS.md` | 仿真侧 Triton 算子实验与基准 |

## 上游与致谢

启元 Q1 SDK / URDF / 训练链（`PrimebotTech`）、`mjlab`、`mujoco_warp`、`rsl_rl`。
配套仓库：`GewisLab/q1-task-bench`（任务清单 + 数据集 + benchmark 协议）。
