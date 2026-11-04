# 混合动作库：已建成待启动，但难度收益有限（诚实修正）

对应平台期处置选项 4。混合库已建成并通过独立校验，**但实测难度 profile
显示它比预期收益小得多**，所以这条推荐的力度要下调。

## 产物

`/autodl-fs/data/datasets/q1_motions/mixed_lowamp_14motions.npz`

| 项 | 值 |
|---|---|
| 动作数 | 14（官方 `q1_getUp` + `q1_lie` + 12 个最容易的 LAFAN1） |
| 帧数 / 时长 | 117,901 帧 / 2358 s（39.3 分钟）@ 50 fps |
| 文件大小 | 157.8 MB |
| 独立校验 | ✅ 骨长波动 **0.001 mm**、标称偏差 0.050 mm |
| 与 77 库相比 | 数据量 **1/7**，max 幅度 0.793 vs 1.145 |

12 个最容易的 LAFAN1 选取依据见 `lafan1_motion_difficulty_ranking.md`
（按 `ee_body_pos` 关心的 4 个 body 的 z 向幅度排序取前 12）。

## 难度对比（实测，相对 pelvis 坐标）

| 库 | 动作数 | 总时长 | ee z 幅度 中位 | max | 均值 | 相对精度要求 |
|---|---|---|---|---|---|---|
| 77 LAFAN1（当前训练，卡住） | 77 | 4.6 h | 0.832 | 1.145 | 0.867 | 18% |
| **混合库** | 14 | 39 min | 0.771 | **0.793** | **0.721** | 19% |
| 官方 getUp（能收敛的标尺） | 1 | 7 s | 0.481 | — | — | 31% |

## 诚实修正：这条推荐没有我原先说的那么强

我此前说"混合库能让课程有真正的简单档可走"，暗示收益显著。实测后必须下调：

* **中位难度几乎没变**：混合库中位 0.771 vs 77 库 0.832，相对精度要求 19% vs 18%。
  因为 14 个里 12 个仍是 LAFAN1，中位被它们主导。
* **唯一真正的简单档是那 2 个官方动作**（getUp 0.481 / lie 更低），只占 1/7 的权重。
* **真实收益在别处**：数据量降到 1/7（39 分钟 vs 4.6 小时），
  同样迭代数下每个动作被采样的次数多 7 倍；max 幅度从 1.145 降到 0.793，
  少了最极端的那批姿势。

所以混合库**值得试，但不是一个"能解决问题"的方案**，只是一个"可能提高学习效率"的方案。

## 三个选项的诚实重排

按"能否真正针对机制"排，而不是按"改动多方便"排：

1. **放宽 `ee_body_pos` 阈值**（0.15 → 0.25）——**唯一直击机制**的选项。
   机制是"要求肢体扫过 0.8 m 时偏差不超 0.15 m（19% 精度）"，
   放宽到 0.25 m 就把要求降到 32%，与 getUp 的 31% 持平。
   代价：偏离官方配置、改变任务定义，需要重新论证合理性。
2. **混合库**（本文件产物）——不改配置，收益是数据量 1/7 + 2 个简单锚点，
   中位难度基本没变。属于"提高效率"而非"解决问题"。
3. **重训不依赖 IMU 的 113 维变体**——与平台期无关（这是真机部署的阻塞点），
   但顺带能去掉 `projected_gravity`/`base_ang_vel` 两项，与本题无关。
4. **继续跑完 30000 迭代**——已跑 5600+，官方基线 iter 745 就到 335 步，
   所以"需要更长时间"这个解释已经很弱，但仍无法在不跑完的情况下证伪。

## 启动命令（已准备好，未启动）

```bash
setsid nohup env CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
  /root/miniconda3/envs/q1-official/bin/python scripts/train.py \
  Q1-Tracking-No-State-Estimation \
  --agent.max-iterations 20000 --env.scene.num-envs 4096 \
  --agent.logger tensorboard \
  --motion-file /autodl-fs/data/datasets/q1_motions/mixed_lowamp_14motions.npz \
  --agent.experiment-name q1_mixed_lowamp \
  > /root/autodl-tmp/q1_mixed_lowamp.log 2>&1 &
```

**未启动**：这属于改变训练配置，需用户决策。且启动它需要与当前 77 动作训练
二选一（GPU 只够跑一个 4096-env 训练），所以要先决定是否停掉当前 run。

## 复现

```bash
# 混合库已在此路径，可直接校验
python datasets/scripts/verify_npz.py \
  /autodl-fs/data/datasets/q1_motions/mixed_lowamp_14motions.npz

# 重建（inputs 顺序决定 motion_boundaries 顺序）
python datasets/scripts/merge_motions.py <out.npz> \
  src/assets/motions/q1/q1_getUp.npz src/assets/motions/q1/q1_lie.npz \
  /autodl-fs/data/datasets/q1_motions/mjlab/{walk4_subject1,walk3_subject5,\
ground1_subject4,ground2_subject3,ground1_subject5,walk3_subject3,\
fallAndGetUp2_subject2,push1_subject2,obstacles5_subject2,obstacles1_subject1,\
walk3_subject2,obstacles6_subject5}.npz --verify
```
