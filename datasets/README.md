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

## 转换脚本规划

| 脚本 | 功能 | 状态 |
|---|---|---|
| `scripts/lerobot_to_mjlab_npz.py` | LeRobot 数据集 → mjlab npz（joint_pos/vel + body 轨迹） | 待写 |
| `scripts/bvh_to_q1_npz.py` | BVH → GMR 重定向 → Q1 npz | 待写 |
| `scripts/verify_npz.py` | 校验 npz 结构（维度、帧率、NaN） | 待写 |
