# Q1 任务定义

**只收录 Q1（启元探索版）能做的任务**。环境与 MDP 实现以上游
`PrimebotTech/primebot_rl_mjlab` 为唯一事实来源，本目录只放：
任务清单、Q1 专属配置覆盖、以及新增任务的配置代码。

## Q1 本体参数（配置时的事实基准）

| 项 | 值 | 来源 |
|---|---|---|
| 自由度 | 22（腿 6×2、臂 4×2、腰 2） | `primebot-q1-urdf` |
| 连杆 | 26（含 collision link） | `primebot-q1-urdf` |
| 关节命名 | 见 `benchmark/protocol.py` 的 `Q1_JOINTS` | 官方 URDF |
| 观测维度 | 119（actor）：44+3+3+3+22+22+22 | mjlab Q1 配置 |
| 动作维度 | 22，位置目标，scale 0.25 | mjlab Q1 配置 |
| 默认关节角 | `HOME_KEYFRAME`（MJCF 无 keyframe，须显式） | 官方 constants |
| 参考 body 子集 | 14 个（`motion_cmd.body_names`） | 官方配置 |
| 仿真步长 | 0.002 s，decimation 10 → 控制 20 ms | 官方配置 |
|  Episode 长度 | 10 s（tracking） | 官方配置 |

## 任务路线图

### Phase 1：动作跟踪（tracking）—— 已具备

| 任务 ID | 内容 | 数据 | 状态 |
|---|---|---|---|
| `Q1-Tracking-No-State-Estimation` | 平地动作跟踪（官方注册任务） | getUp / lie | 官方已注册 |

任务定义位置（上游）：`primebot_rl_mjlab/src/tasks/tracking/config/q1/env_cfgs.py`
注册：`Q1-Tracking-No-State-Estimation`（`has_state_estimation=False, copy_motion_end=True`）

**本仓库的增量工作**：
- 扩充动作库（GMR 重定向 LAFAN1 / LeRobot 数据 → npz）
- 不平整地形变体（复用官方 `ROUGH_TERRAINS_CFG`）
- 带状态估计变体（`has_state_estimation=True`）

### Phase 2：全身遥操作（teleop）

Q1 探索版开放关节级运控接口，可用遥操作数据做模仿：
- 数据来源：`challenge-2026/challenge_data`（需本体映射，见 datasets/README.md §1 注意）
- 方法：AMP（ adversarial motion prior ）或直接 BC
- 参考：IsaacLab 的 `IsaacContrib-Humanoid-AMP-*-Direct`（已验证可跑）

### Phase 3：双臂操作（manipulation）

Q1 有双臂（4×2 关节），可做操作任务：
- 抓取、放置、交接
- 需新建 Q1 操作场景（桌面 + 物体）
- 数据：挑战赛数据集的接触丰富轨迹（轮式本体，需映射到 Q1 双臂）

### Phase 4：多任务混合

单策略多任务（locomotion + manipulation），参考 mjlab 的 locomanip 任务设计。

## 新增任务的规范

1. **必须复用官方 MDP**：奖励/观测/终止的公式以上游为准，本仓库只写配置（`EnvCfg`），
   不复制 MDP 代码。若发现上游缺项，走 issue/PR 回上游。
2. **必须声明 Q1 参数基准**：新任务的 `EnvCfg` 注释里写明与上表各项的对应关系
   （尤其是观测维度、body 子集、动作 scale）。
3. **必须能被 benchmark 评测**：新任务要在 `benchmark/protocol.py` 的指标框架内
   可评测（至少 success_rate + 位置误差）。
4. **动作数据必须可复现**：用到的 npz 记录来源（官方/GMR 重定向/遥操作系统），
   重定向脚本放 `datasets/scripts/`。

## 目录约定

```
tasks/
├── README.md                  # 本文件
├── tracking/                  # Phase 1：跟踪任务配置覆盖
│   └── q1_rough_tracking.py   # 例：不平整地形变体
├── teleop/                    # Phase 2
└── manipulation/              # Phase 3
```
