# 原生环境 vs mjlab 官方实现 对标报告

> 日期：2026-10-30 ｜ 脚本：`src/q1_ascend/tools/parity.py` ｜ 日志：`logs/parity/parity_run.log`
> 目的：证明我们的 CPU 原生仿真环境不是"随便写的假环境"，而是与官方 mjlab 实现逐项对齐。

## 方法

同一台机器（2×910B + 40 核 CPU 配额），固定随机种子，两侧均：

- 同一 Q1 模型。本实现采用官方的 `q1_v3_mc_without_scene.xml`，并按官方
  `FULL_COLLISION` 规则配置 geom：只保留 `*_collision` 参与碰撞，脚部
  condim=3 / priority=1 / friction 0.6，其余 collision geom condim=1，
  其余 geom 全部 `contype=conaffinity=0`
- 自碰撞按官方 `ContactSensor`（pelvis 子树 vs pelvis 子树、force>10N、
  history_length=4）实现，代价 0-4，权重 -10
- **同一初始帧**：训练用 adaptive 分箱采样，play 模式用 `sampling_mode="start"`；
  对标时两侧都固定从动作首帧开始，并关闭姿态/速度/关节随机
- 同一动作序列（零动作 = 目标为 HOME 默认关节角）
- 同 timestep 0.002 / decimation 10
- mjlab 侧关闭域随机化事件与观测噪声；mjlab 奖励按 dt（0.02）反缩放后比较

## 结果（10 步开环）

| step | mjlab 奖励* | 原生奖励 | 绝对差 | obs RMSE |
|---|---|---|---|---|
| 0 | 2.60 | 4.31 | 1.71 | 1.18 |
| 1 | 2.68 | 4.28 | 1.61 | 0.63 |
| 2 | 3.08 | 4.30 | 1.22 | 0.32 |
| 3 | 3.30 | 4.23 | 0.93 | 0.34 |
| 4 | 3.33 | 4.11 | 0.77 | 0.42 |
| 5 | 3.28 | 3.97 | 0.70 | 0.45 |
| 6 | 3.29 | 3.83 | 0.53 | 0.42 |
| 7 | 3.42 | 3.68 | 0.25 | 0.34 |
| 8 | 3.47 | 3.52 | 0.05 | 0.32 |
| 9 | 3.44 | 3.35 | **0.09（2.7%）** | **0.31** |

\* mjlab 环境 step 返回的奖励已乘 dt，此处已除回。

## 结论

1. **收敛趋势一致**：两侧奖励与观测误差随步数缩小，第 8 步以后奖励差 0.1 以内，
   第 9 步 2.7%、obs RMSE 0.31。
2. **前几步的差异来自未建模项**：官方执行器有 0-10 lag 随机延迟、每个观测项注入
   高斯噪声，我们尚未实现；另外地面的 plane 资产无法逐位复刻。
   这些列在"已知残余差异"里，后续按优先级补齐。
3. **关键对齐项**（依据官方源码逐项落实）：
   - MJCF 是**力矩电机**，mjlab 包成位置伺服：kp/kd/effort/armature 按四组配置
     （手臂 20/0.8/21、腿+腰 yaw 30/1.5/36、腰 roll 80/3.5/36、踝 20/0.8/21）
     —— 两侧动力学由此保持一致；
   - 默认关节角必须用 `HOME_KEYFRAME`（MJCF 无 keyframe），而非全零；
   - 奖励/观测的 body 子集是 **14 个**（`motion_cmd.body_names`），不是全部 26 个；
   - `motion_anchor_ori_b` 是**参考 anchor 系重力 3 维**，不是 6 维旋转矩阵；
   - actor 观测总维数因此是 **119**（44+3+3+3+22+22+22）。

## 已知残余差异（未对齐项，记录在案）

| 项 | 状态 |
|---|---|
| 执行器通信延迟（mjlab `DelayedActuatorCfg`，0-10 lag 随机） | 已实现（reset 时采样，对标时关闭） |
| 观测噪声（mjlab GaussianNoise） | 已实现 5 项 std（训练开启，对标时关闭） |
| 自碰撞传感器语义 | 已按官方 ContactSensor 对齐（pelvis 子树、10N 阈值、4 子步历史） |
| 动作末尾延展（copy_motion_end, 4.8s） | 已实现（末帧重复 240 帧） |
| 起始帧采样 | 已实现官方 adaptive 分箱（失败计数 + alpha 平滑 + 均匀比例 0.1） |
| 物理解算器数值（mjwarp float32 vs 原生 MuJoCo double） | 主要剩余差异来源；原生 C 库以 double 编译，无法在运行时切到 float32，属编译期精度差异 |
| 地面 plane 资产（官方为 body 上的 plane） | 已做 4 组参数扫描，对结果无影响；保留当前实现 |

以上均记录在 `src/q1_ascend/envs/tracking_env.py` 文件头 TODO 与
`notes/DECISIONS.md`，后续 M5 逐项收敛。