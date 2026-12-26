# q1-task-bench

启元 Q1（探索版）专属任务定义、动作数据集与统一 benchmark。

**一切基于 Q1**：22 自由度（腿 6×2 + 臂 4×2 + 腰 2）、26 连杆、88cm/16kg，
MJCF/URDF 资产来自启元官方仓库（仅引用不分发）。

## 定位

本仓库是 GewisLab Q1 技术栈的**任务、数据与异构执行中枢**：

```text
PrimebotTech/primebot_rl_mjlab  ← 官方 Q1 任务、资产与精度参考
            │
            ▼
GewisLab/q1-task-bench          ← 任务/数据/benchmark + Ascend 训练、推理、物理算子
            │
            ▼
GewisLab/q1-docker              ← 可复现镜像与运行编排（独立仓库）
```

`ascend/` 是 Ascend 专属实现；通用设备抽象、benchmark schema 和精度工具按小 PR 向上游贡献。

## 目录

| 目录 | 内容 |
|---|---|
| `tasks/` | Q1 任务定义与配置 |
| `datasets/` | 动作数据集清单与转换脚本 |
| `benchmark/` | 统一 benchmark 协议与指标定义 |
| `ascend/` | NPU/GPU 运行时、PPO、Triton、物理算子、CLI 与测试 |
| `reports/` | 精度、性能、审计与复现证据 |
| `docs/` | 架构、适配与上游贡献文档 |
| `scripts/` | 仓库级工具脚本 |

## 统一 benchmark 指标

与 mjlab 官方 `scripts/benchmarks/generate_report.py` 的指标定义对齐：

| 指标 | 含义 | 单位 | 方向 |
|---|---|---|---|
| `success_rate` | 回合成功率（未触发终止） | % | 越高越好 |
| `mpkpe` | 平均每关节位置误差（Mean Per-Keypoint Position Error） | m | 越低越好 |
| `r_mpkpe` | 根对齐后的 MPKPE（去掉全局漂移） | m | 越低越好 |
| `ee_pos_error` | 末端位置误差 | m | 越低越好 |
| `ee_ori_error` | 末端姿态误差 | rad | 越低越好 |
| `joint_vel_error` | 关节速度误差 | rad/s | 越低越好 |
| `env_steps_per_sec` | 训练吞吐（env-step/秒） | - | 越高越好 |
| `physics_steps_per_sec` | 物理仿真吞吐（物理步/秒） | - | 越高越好 |

## 快速开始

```bash
# 1. 准备官方 Q1 栈（上游，不建 fork）
git clone https://atomgit.com/PrimebotTech/primebot_rl_mjlab.git
git clone https://atomgit.com/PrimebotTech/mjlab.git

# 2. 安装 Ascend 运行时
cd ascend
pip install -r requirements-native.txt
pip install --no-deps -e .
cd ..

# 3. 配置官方资产（仅引用，不复制）
export Q1_XML=/path/to/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/path/to/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz

# 4. NPU 训练：自动标定真实 worker 数
q1-ascend-train --device npu:0 --num-envs 2304 --workers auto \
  --iterations 3000 --gae-backend triton

# 5. 评估 / benchmark / 物理算子
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt --device npu:0
q1-ascend-bench --backend native --checkpoint logs/training/<run>/model_3000.pt \
  --device npu:0 --num-envs 512 --iterations 50
q1-ascend-physics-bench --output reports/physics_benchmark.json
```

## 数据集来源

| 数据集 | 格式 | 规模 | 许可 | 用途 |
|---|---|---|---|---|
| `challenge-2026/challenge_data` | LeRobot v2.1 | ~5TB（官方数据） | CC-BY-SA-4.0 | 家庭双臂操作任务 |
| `night-da/primebot-motion-dataset` | LeRobot v3.0 | 852 帧 / 2 episode | Apache-2.0 | 数据管线验证 |
| 启元官方动作库 | npz | getUp / lie | 官方声明 | tracking 基线 |

详细说明见 `datasets/README.md`。

## 上游协作

- Issue / PR 走**临时 fork** 流程：`ag-cli repo fork` → 修改 → PR → 合并后删除 fork
- 当前进行中：`QyroTech/qyro_rl_mjlab` issue #1（DevicePlan 提案）+ PR #2（vendor-neutral device/benchmark/parity bundle）
- AtomGit 是唯一发布源；GitHub 仅用于启元上游 PR/Issue，不同步 GewisLab 自有仓库。

## 许可

本仓库的原创代码采用 Apache-2.0。Q1 官方资产（MJCF/URDF/motion）遵守各自仓库
的使用声明，本仓库仅引用、不重新分发。
