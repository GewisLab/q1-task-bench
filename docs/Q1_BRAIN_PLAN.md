# Q1 机器人大脑训练方案

> 目标：基于启元 Q1（探索版）本体，训练出一个"超级强的大脑"——能模仿人类动作、
> 能干活、能在真机跑起来。本文给出从数据到部署的完整路径与分工。
>
> 约束：**一切基于 Q1 本体**。22 自由度（腿 6×2 + 臂 4×2 + 腰 2）、26 连杆、
> 119 维观测、22 维动作。通用人形（G1 等）只作方法参考，不作为目标。

---

## 一、总体路线：四阶段递进

```
阶段一：动作跟踪（跑通）          阶段二：动作库扩充              阶段三：能力扩展
┌─────────────────────┐        ┌─────────────────────┐      ┌─────────────────────┐
│ getUp / lie 官方动作 │  ──▶  │ LAFAN1 重定向 +      │ ──▶  │ 全身遥操作 + 双臂操作 │
│ 官方 mjlab 栈       │        │ LeRobot 动作数据     │      │ 挑战赛数据 + 多任务  │
│ GPU + NPU 双栈       │        │ GMR 重定向到 Q1      │      │ 单策略多任务          │
└─────────────────────┘        └─────────────────────┘      └─────────────────────┘
         │                              │                            │
         └──────────────────────────────┴────────────────────────────┘
                                        │
                                  阶段四：真机闭环
                              ┌─────────────────────┐
                              │ ONNX 导出 → Q1 SDK   │
                              │ sim2sim → sim2real   │
                              │ 统一 benchmark 验收  │
                              └─────────────────────┘
```

### 为什么是这个顺序

1. **跟踪是根基**：动作跟踪策略（motion tracking）是所有人形能力的底座——
   走、抓、起身都是"跟踪一段参考动作"。跟踪做好了，遥操作/操作只是换参考源。
2. **数据是瓶颈**：官方只给 2 个动作（getUp/lie，670 帧）。要"更强的大脑"，
   关键是动作库规模，而这正是我们可以贡献的（GMR 重定向社区数据到 Q1）。
3. **真机闭环是验收标准**：仿真里 100 分不如真机走一步。Q1 探索版开放关节级
   运控接口（ROS2 SDK，54 个接口已编译验证），sim2real 通路是现成的。

---

## 二、阶段一：动作跟踪（已完成链路验证）

### 现状

| 项 | 状态 |
|---|---|
| 官方栈（mjlab + primebot_rl_mjlab） | ✅ 已装、任务 `Q1-Tracking-No-State-Estimation` 已注册 |
| GPU 冒烟 | ✅ 5/5 iterations，869 env-steps/s |
| GPU 正式基线 | 🔄 4096 envs × 30001 iterations 运行中（28552 env-steps/s） |
| NPU 侧 | ✅ 910B 已验证（25k env-steps/s，对齐度 2.7%） |
| 统一 benchmark | ✅ `q1-task-bench/benchmark/protocol.py` |
| 一键 Docker | ✅ `q1-docker` 四变体 |

### 正式基线（当前运行）

```bash
python scripts/train.py Q1-Tracking-No-State-Estimation \
  --agent.max-iterations 30001 --env.scene.num-envs 4096 --agent.logger tensorboard \
  --motion-file src/assets/motions/q1/q1_getUp.npz
```

配置与官方逐项对齐（512-256-128 ELU、119 维观测、steps_per_env=24、lr 1e-3 + adaptive KL）。
验收指标（对齐 mjlab 官方 `generate_report.py`）：
`success_rate` / `mpkpe` / `r_mpkpe` / `ee_pos_error` / `ee_ori_error` / `joint_vel_error`

**这一步的产出**：Q1 在 GPU 上的性能基线报告，作为后续一切优化的对照基准。

---

## 三、阶段二：动作库扩充（数据工程，最高优先级）

### 问题：官方只有 2 个动作

`q1_getUp.npz`（350 帧）+ `q1_lie.npz`（320 帧）。NPU 侧实测结论：
**固定首帧能跟到 256 步，随机起始只到 45 步**——瓶颈在动作多样性，不在算法。

### 数据来源（按优先级）

| 来源 | 规模 | 许可 | 转换路径 | 优先级 |
|---|---|---|---|---|
| **LAFAN1 重定向数据集** | ~1.9M 帧人类动作 | 社区数据集 | BVH → GMR（已支持 Q1）→ Q1 npz | ⭐⭐⭐ |
| `night-da/primebot-motion-dataset` | 852 帧（敬礼+挥手） | Apache-2.0 | LeRobot → npz（需写转换脚本） | ⭐⭐ |
| `challenge-2026/challenge_data` | 5742 万帧（轮式双臂 x2w） | CC-BY-SA-4.0 | 需本体映射（轮式→Q1 双臂），工作量大 | ⭐ |

### 动作库规格（mjlab npz 格式）

```
qpos [T,29]（root pos 3 + quat 4 + 22 关节）、fps 50
qvel [T,28]、body_pos_w [T,26,3]、body_quat_w [T,26,4]
body_lin_vel_w [T,26,3]、body_ang_vel_w [T,26,3]
```

### 转换工具链

```
BVH 文件
   │  GMR（PrimebotTech/GMR，已支持 --robot q1）
   ▼
Q1 T-pose IK 重定向（GMR 的 IK 配置生成）
   │  scripts/bvh_to_robot.py --format lafan1 --robot q1
   ▼
Q1 关节轨迹 pkl/npz
   │  scripts/csv_to_npz.py（官方已有）
   ▼
mjlab npz（qpos/qvel/body_* 齐全）
   │  verify_npz.py（维度/帧率/NaN 校验）
   ▼
训练可用
```

**待写脚本**（已列入 `q1-task-bench/datasets/README.md` §5）：
1. `scripts/lerobot_to_mjlab_npz.py`：LeRobot 数据集 → mjlab npz
2. `scripts/bvh_to_q1_npz.py`：BVH → GMR 重定向 → Q1 npz（封装官方命令）
3. `scripts/verify_npz.py`：npz 结构校验

### 验收

- 动作库规模：从 2 个 → **≥20 个动作**（覆盖走/跑/跳/挥手/起身/舞蹈等类别）
- 训练效果：随机起始的 episode 长度从 45 步提升到 **≥150 步**（官方 4096 envs 参考水平）

---

## 四、阶段三：能力扩展（任务工程）

### 3.1 全身遥操作（teleop）—— 优先级次于动作库

- **数据源**：遥操作系统采集的人类演示（关节角序列 + 观测）
- **方法**：AMP（对抗式动作先验，IsaacLab 已有 `IsaacContrib-Humanoid-AMP-*-Direct` 且已实测可跑）+ 直接 BC 对照
- **Q1 适配**：AMP 只需要动作库 npz，天然可复用阶段二的成果——**这是阶段二的最大收益点**

### 3.2 双臂操作（manipulation）

- **数据源**：`challenge-2026/challenge_data`（5742 万帧，接触丰富的家庭操作）
- **难点**：该数据集是轮式双臂机器人 x2w（89 维状态：关节+夹爪+轮子），
  需做本体映射：轮式底盘 → Q1 的双臂 4×2 关节 + 全身平衡
- **路径**：先做"固定底座"的上肢操作（忽略移动），再扩展到全身

### 3.3 多任务混合

单策略多任务（locomotion + manipulation + expression），参考 mjlab 的
locomanip 任务设计。这是"超级大脑"的雏形——一个网络干所有事。

### 任务配置规范（已写入 `q1-task-bench/tasks/README.md`）

1. 复用官方 MDP，只写配置不复制代码
2. 声明 Q1 参数基准（观测维度/body 子集/动作 scale）
3. 必须能被统一 benchmark 评测
4. 动作数据可复现（记录来源与转换脚本）

---

## 五、阶段四：真机闭环（sim2real）

### 通路（Q1 探索版硬件已支持）

```
训练 checkpoint (.pt)
   │  primebot_rl_mjlab/scripts/play.py（仿真回放验证）
   ▼
策略网络 → ONNX（primebot-ascend/src/q1_ascend/sim2sim.py，已实现导出）
   │
   ▼
Q1 ROS2 SDK（54 个接口已编译验证）
   │  /aima/mc/motion/* 关节级运控接口
   ▼
真机执行
```

### 已验证的环节

| 环节 | 状态 |
|---|---|
| Q1 SDK 编译 + 接口注册 | ✅ 54 个接口 |
| sim2sim（MuJoCo 回放 + ONNX） | ✅ 脚本就绪（`sim2sim.py`） |
| IsaacLab 内 Q1 模型加载 | ✅ 22 关节/26 刚体/关节名一致 |
| 真机部署 | ⏳ 需真机（Q1 探索版到手后） |

### sim2real 关键风险与对策

| 风险 | 对策 |
|---|---|
| 仿真-真实动力学差异 | 域随机化（地形/摩擦/质量/延迟）已在官方配置中，逐步加大 |
| 执行器延迟 | 官方已实现 0-10 子步随机延迟（NPU 侧已对齐） |
| 观测噪声 | 官方 GaussianNoise 5 项已实现 |
| 策略频率 | 20ms 控制周期（decimation=10），真机需保证实时性 |

---

## 六、GPU/NPU 双栈协作

### 分工原则

| | GPU 侧（本机） | NPU 侧（910B） |
|---|---|---|
| 角色 | **主力训练** + 基线 + 渲染/相机 | 并行实验 + 国产化验证 |
| 栈 | mjlab + MuJoCo Warp CUDA | 原生 MuJoCo CPU 仿真 + torch_npu |
| 环境 | `q1-official` conda（torch 2.11 cu128） | torch 2.7.1 + torch_npu 2.7.1.post10 |
| 容器 | `q1-docker` 的 mjlab 变体 | `q1-docker` 的 npu 变体 |
| 评测 | `q1-task-bench/benchmark/protocol.py` | **同一份代码** |

### 统一 benchmark（关键）

两侧跑同一份 `benchmark.py`，输出同构 JSON：

```bash
# GPU
python benchmark.py --task Q1-Tracking-No-State-Estimation --device cuda:0 --episodes 100
# NPU
python benchmark.py --task Q1-Tracking-No-State-Estimation --device npu:0 --episodes 100
```

差异只来自物理后端与策略设备，可直接归因。报告落 `q1-task-bench/reports/`。

---

## 七、上游贡献计划

### 已在进行

| 项 | 状态 |
|---|---|
| `PrimebotTech/primebot_rl_mjlab#1`（NPU 后端讨论） | open，等回复 |
| PR #1（`ascend/device-param` 设备抽象，53+/11-） | open，等 review |

### 可以提的（按价值排序）

| # | 仓库 | 内容 | 前置 |
|---|---|---|---|
| 1 | primebot_rl_mjlab | PR#1 的 review 响应（若维护者有意见，按 `devices.py` 的设计调整） | 等回复 |
| 2 | primebot_rl_mjlab | Q1 动作库扩充（重定向数据 + 转换脚本 + 文档）——**对社区价值最大** | 阶段二完成 |
| 3 | q1-sdk | 补 LICENSE（无证仓库对外部贡献者是硬障碍） | 无（可立即提 issue） |
| 4 | mjlab | CPU 后端训练可行性 + 实测数据回帖（NPU 侧已有 910B 数据） | 整理文档 |
| 5 | GMR | `cuda:0` → 设备参数化（4 个脚本 9 处，MIT 最浅） | 无（可立即做） |

### 原则（来自 `primebot-ascend/notes/DECISIONS.md`）

- PR/issue 必须在整条链路验证完成后提交
- 公开文档只呈现最终版本与可复现配置
- 先 issue 后 PR 的礼节

---

## 八、里程碑与检查点

| 阶段 | 产出 | 验收标准 | 依赖 |
|---|---|---|---|
| **M1 基线** | GPU 正式基线报告 | 30001 iterations 完成，指标入库 | 当前运行中 |
| **M2 动作库** | ≥20 个 Q1 动作 npz + 转换脚本 | 随机起始 episode ≥150 步 | M1 + GMR |
| **M3 跟踪强化** | Q1 tracking 策略成熟 | mpkpe / r_mpkpe 达标，sim2sim 可回放 | M2 |
| **M4 遥操作** | AMP/BC 遥操作策略 | 能跟随实时人类演示 | M3 |
| **M5 操作** | 双臂操作策略 | 挑战赛任务子集成功 | M4 + 本体映射 |
| **M6 真机** | ONNX → 真机部署 | Q1 真机完成 ≥1 个动作/任务 | M3 + 真机 |
| **M7 贡献** | ≥3 个上游 PR 合并 | 官方仓库采纳 | M2-M6 |

### 本周可推进（无阻塞）

1. **M1 完成**：等正式基线跑完（当前 106/30001，约需数小时）
2. **M2 启动**：下载 LAFAN1 + 写 `verify_npz.py` + GMR 重定向第一个动作
3. **上游 #5**：GMR 设备参数化（改动最小，适合练手 PR 流程）
4. **上游 #3**：q1-sdk 补 LICENSE 的 issue（一句话，但扫清贡献障碍）

---

## 九、资源与仓库地图

| 资源 | 位置 |
|---|---|
| 训练主力机 | AutoDL RTX 4080 SUPER（当前） |
| NPU 机 | Ascend 910B ×2（torch_npu 已验证） |
| Q1 真机 | 探索版（待到位） |
| 一键环境 | `GewisLab/q1-docker`（四变体 + CI/CD） |
| 任务与评测 | `GewisLab/q1-task-bench`（任务清单/数据集/benchmark/报告） |
| 设备抽象与 NPU | `GewisLab/primebot-ascend`（devices/benchmark/sim2sim） |
| 官方栈 | `PrimebotTech/primebot_rl_mjlab` + `mjlab`（只读引用，临时 fork 提 PR） |
| 数据 | `/autodl-fs/data/datasets/`（227MB 已下载） |

---

## 十、一句话总结

**用官方 mjlab 栈训 Q1 动作跟踪（双栈 GPU+NPU，benchmark 统一），
把社区动作数据用 GMR 重定向扩充成 Q1 动作库（数据是瓶颈，也是我们最大的贡献点），
在此之上做遥操作→双臂操作→多任务，最后 ONNX 经 Q1 ROS2 SDK 上真机。**
