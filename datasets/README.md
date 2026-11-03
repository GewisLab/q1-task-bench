# 数据集清单

Q1 相关数据集来源、格式与转换方式。**Q1 官方资产不重新分发**，本目录只放
下载脚本、格式说明与转换后的中间产物。

## 1. challenge-2026/challenge_data（家庭双臂操作）

| 项 | 值 |
|---|---|
| 来源 | `https://huggingface.co/datasets/challenge-2026/challenge_data` |
| 许可 | CC-BY-SA-4.0 |
| 论文 | arXiv 2609.03591 |
| 格式 | LeRobot **v2.1**（`codebase_version: 2.1`，注意 README 声称 v3.0，以 info.json 为准） |
| 全量规模 | ~5 TB，32,518 episodes / 57,423,103 帧 @30fps —— **不全下** |
| 本机已下载 | 结构子集（README / example_data / dataloader / robot_description） |

### 数据结构（example_data/robot_data_sample）

- `robot_type: "x2w"`，fps 30，9 episodes / 22,676 帧，3 个任务
- `observation.state` / `action` 均为 **89 维 float32**：
  - 0–21：关节位置
  - 22–43：关节速度
  - 44–65：关节力矩
  - 66–79：左右夹爪位姿（xyz + quat）
  - 80–88：轮式关节
- 视频：3 路相机（头部 RealSense + 2 个 ZED X One GS 腕部），720×1280，av1/yuv420p
- 额外字段（超出标准 LeRobot）：`key_frame`、`instruction_segments`（帧级语言片段）、
  `episode_status`、`take_over`
- **注意**：该数据集是轮式双臂机器人（x2w），不是 Q1 本体。用于操作任务时需做
  本体映射（见 `scripts/`），不能直接用于 Q1 关节控制。

### 下载

```bash
export HF_ENDPOINT=https://hf-mirror.com
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('challenge-2026/challenge_data', repo_type='dataset',
    local_dir='/autodl-fs/data/datasets/challenge_data',
    allow_patterns=['README.md','challenge_teaser.jpg','dataloader/*',
                    'example_data/*','robot_description/*'],
    max_workers=8)
"
```

## 2. night-da/primebot-motion-dataset（Q1 动作）

| 项 | 值 |
|---|---|
| 来源 | `https://huggingface.co/datasets/night-da/primebot-motion-dataset` |
| 许可 | Apache-2.0 |
| 格式 | LeRobot **v3.0** |
| 规模 | 852 帧 / 2 episodes（敬礼 192 帧、挥手 660 帧），60 FPS |
| 状态 | 已全量下载到 `/autodl-fs/data/datasets/primebot-motion-dataset` |

### 数据结构

- `robot_type: "primebot_q1"`，fps 60
- `observation.state` / `observation.velocity` / `action` 均 **22 维** float32
- 视频：`observation.images.sim` [3, 600, 800] av1
- v3.0 布局：单个共享 `data/chunk-000/file-000.parquet` + `meta/episodes/...`
- ⚠️ `action[t]` 是**目标**、`observation.state[t]` 是**实际达到的状态**，两者不可互换
- ⚠️ `meta/stats.json` 中视频 stats `count: 230` 与 852 帧不符，使用前需校验

### 用途

数据管线验证（LeRobot 读写、帧对齐、可视化）。动作内容（敬礼/挥手）可作为
tracking 任务的补充动作，但需先转成 mjlab 的 npz 格式（见 `scripts/`）。

⚠️ **关节限位结论（2026-11-03 实测）**：挥手动作的 `right_shoulder_roll_joint`
摆到 **-2.72 rad**，落在 `q1_v3_full_range.xml` / `q1_v3_mc.xml` 的
[-2.79, 0.087] 内，但**超出 mjlab 训练所用 `q1_v3.xml` 的 [-1.54, 0]**。
说明该数据集是在宽限位模型上录制的：

| 动作 | 标准 `q1_v3.xml` 可达 | 用途 |
|---|---|---|
| 敬礼（192 帧 → 160 帧 @50fps） | ⚠️ 超标称限位 0.070 rad，但在 0.25 容差内 → 校验通过 | 可入训练库（Apache-2.0，许可干净） |
| 挥手（660 帧 → 550 帧 @50fps） | ❌ 右肩超限 1.18 rad | 只能做格式/可视化验证 |

> 2026-11-04 用独立校验器 `verify_npz.py` **复现并量化**了上述结论：
> 敬礼 `right_shoulder_roll` 实测 `[-1.6096, -0.1800]`（标称 `[-1.54, 0]`，
> 超 0.070 rad 但容差内）；挥手实测 `[-2.7213, -0.0000]`，落在
> `q1_v3_full_range.xml`/`q1_v3_mc.xml` 的 `[-2.7925, 0.087266]` 内、
> 超出 `q1_v3.xml` 的 `[-1.54, 0]` 达 1.18 rad。敬礼骨长波动 0.184 mm、
> 标称偏差 0.050 mm，贴地正确（pelvis 首帧 z=0.378 m，全体最低点 z=0）。
>
> **该数据集是在宽限位模型（`q1_v3_full_range.xml` 或 `q1_v3_mc.xml`）上录制的**，
> 这是已验证事实而非推测。故挥手在标准 tracking 环境里姿势不可达。

若要用宽限位模型训练，需要另建基于 `q1_v3_full_range.xml` 的环境——
那是另一个任务配置，不是换个 motion 文件就能解决的。

## 3. 启元官方动作库（tracking 基线）

| 文件 | 帧数 | 内容 |
|---|---|---|
| `q1_getUp.npz` | 350 | 起身 |
| `q1_lie.npz` | 320 | 躺下 |

结构：`fps`、`joint_pos [T,22]`、`joint_vel [T,22]`、`body_pos_w [T,26,3]`、
`body_quat_w [T,26,4]`、`body_lin_vel_w [T,26,3]`、`body_ang_vel_w [T,26,3]`。

来源：`PrimebotTech/primebot_rl_mjlab` 的 `src/assets/motions/q1/`（仅引用）。

## 4. 社区重定向数据集（候选）

LAFAN1 系列在 HuggingFace 上有多个 Q1/人形重定向版本，可用 GMR
（`PrimebotTech/GMR`，已支持 Q1）做本体适配后扩充动作库：

| 数据集 | 说明 |
|---|---|
| `lvhaidong/LAFAN1_Retargeting_Dataset` | LAFAN1 重定向 |
| `seu-zuxing/Contact_LAFAN1_Retargeting_Dataset` | 带接触标注 |
| `wu0712/retargeted_lafan1_for_booster_k1` | 另一本体，需重定向 |

## 5. 跨本体迁移参考（非 Q1，仅方法参考）

| 模型 | 说明 |
|---|---|
| `lerobot/unitree-g1-mujoco` | G1 的 mujoco 策略与配置 |
| `hooneyskywalker/humanoid-motion-tracking-policies` | 人形 tracking 策略集合 |
| `Intel/motion-tracking` | 通用 motion tracking |
| `alibabasglab/EEYD_locoformer` | 全身 loco-former |

## 转换脚本

| 脚本 | 功能 | 依赖 |
|---|---|---|
| `scripts/verify_npz.py` | 校验 mjlab npz：字段/形状/fps/NaN/四元数/关节限位/**骨长恒定**/连续性/贴地，可选 MuJoCo FK 复现 | numpy（`--fk` 需 mujoco + Q1_XML） |
| `scripts/gmr_npz_to_mjlab.py` | GMR npz → mjlab npz：按配置空间重采样 + MuJoCo FK + 贴地抬升 + 根锚定 | numpy + mujoco |
| `scripts/bvh_to_q1_npz.py` | BVH → mjlab npz 一站式（串联 GMR 重定向 → 方言转换 → 校验） | 上述两者 + GMR + xvfb |
| `scripts/lerobot_to_mjlab_npz.py` | LeRobot 数据集 → mjlab npz（每 episode 一个文件，固定底座假设） | numpy + mujoco + pyarrow/pandas |
| `scripts/retarget_via_pty.py` | pty 包装器：无头环境跑 GMR 的 `bvh_to_robot.py`（它硬依赖 TTY） | 标准库 |
| `scripts/merge_motions.py` | 多动作合并成一个训练文件（0.3s 过渡段 + motion_boundaries） | numpy |
| `scripts/batch_retarget_lafan1.sh` | LAFAN1 批量重定向入口（幂等，可断点续跑） | 上述脚本 + GMR + xvfb |

### 转换链路

```
BVH ─①─▶ GMR npz ─②─▶ mjlab npz ─③─▶ 校验入训练库
         (retarget_via_pty   (gmr_npz_to_mjlab   (verify_npz --fk)
          + xvfb)            .py: 配置空间       .py: 骨长/限位/
                             重采样 + FK)        FK 复现)
```

②的做法值得说明：一段动作的本征表示是 **root 位姿 + 22 个关节角**，body 位姿
只是它的 FK 投影。所以重采样在配置空间做，再用 MuJoCo `mj_kinematics` 重建
body 位姿与速度——直接对世界系位置线性插值会弦切快速摆动的肢体（run/sprint
类动作骨长出现 2~5 mm 偏差），按配置重采样后骨长恒等。

### 踩坑记录：FK 语义错误（结构校验查不出来）

2026-11-03 之前，`gmr_npz_to_mjlab.py` 误以为 GMR 的 `body_positions` 是
"相对 parent 的局部坐标"，在上面又手搓了一层 FK（含按 URDF 命名推断父子关系）。
实际 GMR 输出的就是**世界系**（它的 kinematics_model 解析的就是 mjlab 同一份
`q1_v3.xml`，逐字节相同），结果 66 个动作的 body_pos_w 全部损坏：
torso→head 骨长从恒定的 0.26 m 抖到 0.66~3.26 m，z 范围炸到 ±10 m，
而当时的维度/NaN/限位校验**全部通过**。

判据是**骨长恒定**（刚性骨架的父子连杆间距必须恒定，且等于 MJCF 标称值），
已作为 `verify_npz.py` 的核心检查项。凡是要新写 body 位姿相关的转换，
先跑这个校验再入库。
