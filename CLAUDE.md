# CLAUDE.md — q1-task-bench

> 本仓库是启元 Q1 的**任务与评测中枢**。机器级总纲见 `/root/CLAUDE.md`。

## 职责边界

| 做 | 不做 |
|---|---|
| Q1 任务清单与路线图 | 复制官方 MDP 代码（只写配置，配置也优先放任务注册处） |
| 数据集转换脚本（BVH→Q1 npz） | 复制 Q1 官方资产（MJCF/URDF/motion 无 LICENSE，只引用） |
| 统一 benchmark 协议 | 自建训练框架（用官方 mjlab/rsl_rl） |
| GPU/NPU 对标报告 | 长期持有上游 fork（需改动走临时 fork + PR） |

## Q1 本体基准（写配置时的事实依据）

- 22 关节（腿 6×2、臂 4×2、腰 2）、26-27 连杆
- 观测 119 维（actor）：44+3+3+3+22+22+22；动作 22 维，位置目标 scale 0.25
- 参考 body 子集 **14 个**（`motion_cmd.body_names`），不是全部 26 个
- 默认关节角必须用 `HOME_KEYFRAME`（MJCF 无 keyframe）
- 仿真步长 0.002s，decimation 10 → 控制 20ms；tracking episode 10s
- 官方任务 ID：`Q1-Tracking-No-State-Estimation`

## 目录与关键文件

```
tasks/         任务定义与路线图（README.md 有完整四阶段规划）
datasets/
  README.md              数据集清单（来源/许可/转换路径）
  scripts/
    retarget_via_pty.py   pty 包装器（GMR 需要 TTY，无头环境必需）
    gmr_npz_to_mjlab.py   GMR 方言→mjlab 方言转换（含 FK 拓扑序 + 校验器）
    merge_motions.py      多动作合并（0.3s 过渡段 + motion_boundaries）
    batch_retarget_lafan1.sh  批量重定向入口（幂等，可断点续跑）
benchmark/
  protocol.py             统一 benchmark 协议（指标定义 + 两种运行模式）
reports/        基线报告与对标报告
docs/           Q1_BRAIN_PLAN.md（四阶段方案）
```

## 工程约定（踩坑换来的）

1. **先写校验器再写转换器**：`gmr_npz_to_mjlab.py` 的 `verify_npz()` 与
   `merge_motions.py` 的 `verify_merged()` 就是范例——它们抓出过 3 个真实 bug
   （四元数未归一化、帧数不一致、FK 拓扑序错误）
2. **FK 必须按拓扑序**：Q1 URDF 里 `waist_roll_link` 在 `torso_link` **之前**定义，
   按索引顺序累乘会用未初始化的父位姿
3. **npz 字段名以官方 `q1_getUp.npz` 为准**：`fps/joint_pos/joint_vel/body_pos_w/
   body_quat_w/body_lin_vel_w/body_ang_vel_w`；GMR 输出是另一套方言
4. **重定向链路**：BVH → GMR（IK，需 `--robot q1`）→ GMR npz → mjlab npz。
   GMR 在无头环境必须 xvfb + pty 包装
5. **帧率**：BVH 30fps → mjlab 50fps 需重采样（转换脚本已处理）

## 数据集位置（大盘，勿放本地盘）

| 数据 | 路径 |
|---|---|
| LAFAN1 原始 BVH | `/autodl-fs/data/datasets/ubisoft-laforge-animation-dataset/lafan1/` |
| Q1 重定向产物 | `/autodl-fs/data/datasets/q1_motions/{gmr_raw,mjlab}/` |
| 挑战赛数据集 | `/autodl-fs/data/datasets/challenge_data/`（结构子集，全量 5TB 不下） |
| LeRobot 动作样例 | `/autodl-fs/data/datasets/primebot-motion-dataset/` |

## 上游协作

- 本仓库原创代码 Apache-2.0；Q1 官方资产遵守各自仓库使用声明
- 回馈上游的顺序：先 issue 后 PR；PR 必须在整条链路验证完成后提交
