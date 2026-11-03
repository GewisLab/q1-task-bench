# q1-task-bench

启元 Q1（探索版）专属任务定义、动作数据集与统一 benchmark。

**一切基于 Q1**：22 自由度（腿 6×2 + 臂 4×2 + 腰 2）、26 连杆、88cm/16kg，
MJCF/URDF 资产来自启元官方仓库（仅引用不分发）。

## 定位

本仓库是 GewisLab Q1 技术栈的**任务与评测中枢**：

```
PrimebotTech/primebot_rl_mjlab  ← 官方环境与任务（唯一事实来源，不 fork 长期持有）
            │
            ▼
GewisLab/q1-task-bench          ← 本仓库：Q1 任务清单 + 动作数据集 + 统一 benchmark
            │
            ▼
GewisLab/primebot-ascend        ← 设备抽象层（GPU/NPU）+ sim2sim + 部署
```

## 目录

| 目录 | 内容 |
|---|---|
| `tasks/` | Q1 任务定义与配置（tracking 起步，逐步扩展到 manipulation） |
| `datasets/` | 动作数据集清单与转换脚本（重定向到 Q1 的 npz / LeRobot） |
| `benchmark/` | 统一 benchmark 协议：指标定义 + 评测脚本 |
| `reports/` | GPU / NPU 对标报告（结构化 JSON + 可读摘要） |
| `docs/` | 设计文档与决策记录 |
| `scripts/` | 工具脚本 |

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

# 2. 安装（Python 3.11）
cd mjlab && pip install -e . && cd ..
cd primebot_rl_mjlab && pip install -e . && cd ..

# 3. 训练（GPU）
python primebot_rl_mjlab/scripts/train.py --task Q1-Tracking-No-State-Estimation

# 4. 统一 benchmark
python benchmark/run_benchmark.py --task Q1-Tracking-No-State-Estimation --device cuda:0 --episodes 100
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
- 当前进行中：PrimebotTech/primebot_rl_mjlab#1（设备抽象讨论）+ PR#1

## 许可

本仓库的原创代码采用 Apache-2.0。Q1 官方资产（MJCF/URDF/motion）遵守各自仓库
的使用声明，本仓库仅引用、不重新分发。
