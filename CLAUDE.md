# CLAUDE.md — q1-task-bench

> 本仓库是启元 Q1 的**任务与评测中枢**。机器级总纲见 `/root/CLAUDE.md`。

## 职责边界

| 做 | 不做 |
|---|---|
| Q1 任务清单与路线图 | 复制官方 MDP 代码（只写配置，配置也优先放任务注册处） |
| 数据集转换脚本（BVH→Q1 npz） | 复制 Q1 官方资产（MJCF/URDF/motion 无 LICENSE，只引用） |
| 统一 benchmark 协议 | 自建训练框架（用官方 mjlab/rsl_rl） |
| GPU/NPU 对标报告 | 长期持有上游 fork（需改动走临时 fork + PR） |
| NPU 侧适配（`ascend/`） | 在官方仓库里直接改代码 |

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
  README.md              数据集清单（来源/许可/转换路径/踩坑记录）
  scripts/
    verify_npz.py        mjlab npz 校验器（骨长恒定/限位/FK 复现）——入训练库前必跑
    gmr_npz_to_mjlab.py  GMR 方言→mjlab 方言（配置空间重采样 + MuJoCo FK + 贴地抬升）
    lerobot_to_mjlab_npz.py  LeRobot 数据集→mjlab npz（固定底座假设 + 假设校验）
    bvh_to_q1_npz.py     BVH→mjlab npz 一站式（串联重定向/转换/校验）
    retarget_via_pty.py  pty 包装器（GMR 需要 TTY，无头环境必需）
    merge_motions.py     多动作合并（0.3s 过渡段 + motion_boundaries）
    batch_retarget_lafan1.sh  批量重定向入口（幂等，可断点续跑）
benchmark/
  protocol.py             统一 benchmark 协议（指标定义 + 两种运行模式）
  run_benchmark.py        统一入口（分派到各专项脚本）
scripts/（ascend/scripts/）
  train.py                NPU/CPU 训练入口（设备解析 + 官方对齐超参）
  sync_assets.sh          官方 Q1 资产同步到本机缓存（仅引用不分发）
ascend/         昇腾 NPU 侧（2026-11-04 由 GewisLab/primebot-ascend 合入并重构）
  src/q1_ascend/devices.py       设备解析（PRIMEBOT_DEVICE → CUDA_VISIBLE
                                  → ASCEND_RT → cpu，与上游优先级一致）
  src/q1_ascend/envs/            NPU 跟踪环境与 VecEnv 封装
  src/q1_ascend/training/ppo.py  NPU PPO
  src/q1_ascend/kernels/          NPU 侧 reward 算子
  src/q1_ascend/sim2sim.py        sim2sim + ONNX 导出
  src/q1_ascend/benchmark.py      GPU/NPU 统一评测（同一份代码两种设备）
  src/q1_ascend/tools/            evaluate / parity / plot
  tests/                         环境与 VecEnv 测试
  报告见 reports/ascend_*.md，方案见 docs/ascend_*.md
  （2026-11-04 重构删掉了与 tools/ 重复的 CLI 包装层；2026-11-11 只补回
   train.py 训练入口与 sync_assets.sh 资产同步，这两个 tools/ 里没有对应物）
reports/        基线报告与对标报告
docs/           Q1_BRAIN_PLAN.md（原四阶段方案）
                Q1_NEXT_BRAIN_PLAN.md（下一代大脑：动作库 500+ → SuperMimic
                世界模型 → π0.5 教师 + 轻量 VLA 学生，2026-11-11）
```

## 工程约定（踩坑换来的）

1. **先写校验器再写转换器**：`verify_npz.py` 就是范例。它抓出过最严重的一个
   bug——转换器误把 GMR 的世界系 `body_positions` 当局部坐标又叠了一层 FK，
   66 个动作的 body_pos_w 全部损坏（骨长 0.26m → 0.66~3.26m 抖动），
   而维度/NaN/限位校验全绿。**判据是骨长恒定**（刚性骨架的父子连杆间距必须恒定，
   且等于 MJCF 标称值）。详见 `datasets/README.md` 的踩坑记录。
2. **不要手搓 FK，用 MuJoCo**：`gmr_npz_to_mjlab.py` 早先按 URDF 命名推断父子
   关系（还要处理 `waist_roll_link` 在 `torso_link` 之前定义导致的拓扑序问题），
   现在直接 `mj_kinematics` 逐帧算——模型文件就是权威，别再解析 URDF。
3. **body 行序 = mjlab 模型 body 序**：MotionLoader 用
   `robot.find_bodies(cfg.body_names)` 拿到的机器人自身下标去索引 motion 数组。
   GMR 的 `q1_v3.xml` 与 mjlab 的逐字节相同，所以可以直接透传；换模型必须重新核对。
4. **重采样在配置空间做**：一段动作的本征表示是 root 位姿 + 22 关节角，body 位姿
   只是 FK 投影。对世界系位置线性插值会弦切快速摆动的肢体（run/sprint 骨长
   2~5mm 偏差）；按配置重采样 + FK 后骨长恒等。
5. **npz 字段名以官方 `q1_getUp.npz` 为准**：`fps/joint_pos/joint_vel/body_pos_w/
   body_quat_w/body_lin_vel_w/body_ang_vel_w`；GMR 输出是另一套方言
   （`dof_positions`/`body_positions`/`body_rotations`，且四元数是 **xyzw**）。
6. **重定向链路**：BVH → GMR（IK，需 `--robot q1`）→ GMR npz → mjlab npz。
   GMR 在无头环境必须 xvfb + pty 包装
7. **帧率**：BVH 30fps → mjlab 50fps 需重采样（转换脚本已处理）
8. **GMR 的两处怪癖**（读它的产物时必须知道）：
   - `body_rotations` 是 **xyzw**，而 `root_rot` 是 **wxyz**（存盘前单独重排过）；
   - `root_pos` 的 x/y 被 `ROOT_ORIGIN_OFFSET` 平移到首帧原点，但
     `body_positions` **没有**同步平移，两者相差常量 `body_positions[0,0,:2]`。
9. **`import mjlab` 可能解析到 overlay 陈旧副本（2026-11-04 踩中，代价 5.25h）**：
   conda 环境 `q1-official` 的 mjlab 是 editable 安装，`site-packages/mjlab.pth`
   曾指向 **`/autodl-tmp/repos/mjlab/src`**（overlay 普通目录，与本地盘那份
   只差 `circular_buffer.py`）。因为 `cd` 进本地 `primebot_rl_mjlab` 后脚本目录
   在 `sys.path[0]`，`src.tasks` 侥幸走了本地副本，**只有 mjlab 漏了**，表面
   毫无异常。已修：`.pth`/`direct_url.json`/`RECORD` 哈希全部改指
   `/root/autodl-tmp/repos/mjlab`（备份 `*.bak`）。凡是"我们的改动没生效"的
   疑云，第一件事就是 `python -c "import mjlab; print(mjlab.__file__)"`。
   `full_train_guardian.sh` 的 `preflight()` 会在启动前断言补丁真的生效。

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
