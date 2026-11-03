# LAFAN1 77 动作跟踪难度排序（2026-11-04）

把平台期诊断变成可执行的输入。排序依据是 `ee_body_pos` 终止判定实际关心的量：
4 个 body（左右踝 `*_ankle_roll_link`、左右腕 `*_wrist_yaw_link`）**相对 pelvis**
的 z 向动态幅度。阈值 0.15 m，所以幅度越大，要求的相对跟踪精度越高
（精度要求 = 0.15 / 幅度）。

## 核心结论：77 个动作全部比 getUp 难

| 动作库 | 踝 z 幅度 | 腕 z 幅度 | 相对 pelvis 动态范围 | 关节速度峰值 |
|---|---|---|---|---|
| **官方 getUp（能收敛）** | 0.481 m | 0.371 m | 0.255 m | 0.182 |
| LAFAN1 77 库 | 0.78 m | 0.79–1.15 m | 0.489 m | 0.10–0.37 |

`ee_z_max` 分布：**min 0.663 / P25 0.802 / 中位 0.836 / P75 0.937 / max 1.145**。
getUp 是 0.481，**低于整个 LAFAN1 范围**——77 个动作里**没有一个**比 getUp 容易。

相对跟踪精度要求：

| 动作 | 精度要求（0.15/幅度） |
|---|---|
| getUp | 31% |
| walk4_subject1（最容易） | 23% |
| 中位 LAFAN1 | 18% |
| aiming1_subject4（最难） | 13% |

再叠加时长因素：LAFAN1 单个动作 102~306 秒，getUp 只有 7 秒（**15~44 倍**），
相位多样性高一个量级。两个因素相乘，就是平台期的来源。

## 最容易的 12 个（课程式预热候选）

| # | 动作 | 踝z | 腕z | 关节速度峰值 | 时长 |
|---|---|---|---|---|---|
| 1 | walk4_subject1 | 0.577 | 0.663 | 0.126 | 163.9s |
| 2 | walk3_subject5 | 0.718 | 0.718 | 0.194 | 246.6s |
| 3 | ground1_subject4 | 0.647 | 0.750 | 0.284 | 158.1s |
| 4 | ground2_subject3 | 0.769 | 0.765 | 0.204 | 185.0s |
| 5 | ground1_subject5 | 0.619 | 0.772 | 0.203 | 158.1s |
| 6 | walk3_subject3 | 0.760 | 0.772 | 0.112 | 246.6s |
| 7 | fallAndGetUp2_subject2 | 0.782 | 0.767 | 0.281 | 163.9s |
| 8 | push1_subject2 | 0.791 | 0.705 | 0.100 | 102.2s |
| 9 | obstacles5_subject2 | 0.791 | 0.783 | 0.244 | 246.2s |
| 10 | obstacles1_subject1 | 0.793 | 0.740 | 0.217 | 179.7s |
| 11 | walk3_subject2 | 0.791 | 0.793 | 0.123 | 246.6s |
| 12 | obstacles6_subject5 | 0.597 | 0.793 | 0.169 | 251.7s |

最难的 5 个：`aiming1_subject4`（腕 1.145）、`fightAndSports1_subject1`（1.044）、
`dance2_subject3`（1.043）、`fightAndSports1_subject4`（1.035）、
`dance2_subject2`（1.034）。

## 两个难度轴

* **肢体 z 幅度**（跟踪精度需求）：0.663 ~ 1.145
* **关节速度峰值**（动态快慢）：0.100 ~ 0.374

两者不完全相关。双轴都最容易的：`walk3_subject1`（腕 0.734 / 速度 0.117）、
`aiming1_subject1`（腕 0.870 / 速度 0.100）、`walk4_subject1`（腕 0.663 / 速度 0.126）。
**`walk4_subject1` 是综合最容易的单一候选**（幅度最低 + 速度次低）。

## 对处置选项的含义

1. **课程式增量有用但不够**：即使从最容易的 LAFAN1 动作开始，仍比 getUp 难 38%。
   课程能降低初期终止压力，但无法完全复现 getUp 的宽松条件。
2. **放宽 `ee_body_pos` 阈值**：这是唯一直击"精度要求过高"这个机制的手段，
   但偏离官方配置、改变任务定义。
3. **混合动作库**：把 getUp（0.481）这类官方低幅度动作与 LAFAN1 混合，
   让课程有真正的"简单档"可走。这是不改任何配置、只改 motion 文件的方案。
4. **换动作源**：优先选肢体 z 幅度 < 0.6 m 的数据集。

## 测量方法与陷阱

用 `body_pos_w` 减去 root（body 0，即 pelvis）位置得到相对坐标后统计。
**不能用世界坐标**：LAFAN1 含走路/奔跑，root 平移量 2.9 m（getUp 仅 0.5 m），
用世界坐标会把"8 倍差异"算出来，而真实差异是 2 倍。
终止判定 `bad_motion_body_pos_z_only` 用的就是 `body_pos_relative_w`。

复现：
```bash
/root/miniconda3/envs/q1-official/bin/python - <<'PY'
import numpy as np, glob
d2 = np.load("/autodl-fs/data/datasets/q1_motions/mjlab/push1_subject2.npz")
names = [str(x) for x in d2["body_names"]]
EE = ["left_ankle_roll_link","right_ankle_roll_link","left_wrist_yaw_link","right_wrist_yaw_link"]
idx = [names.index(b) for b in EE]
for f in sorted(glob.glob("/autodl-fs/data/datasets/q1_motions/mjlab/*.npz")):
    d = np.load(f); rel = d["body_pos_w"].astype(np.float64)
    rel = rel - rel[:, 0:1, :]
    print(f.split("/")[-1], max(float(rel[:,i,2].max()-rel[:,i,2].min()) for i in idx))
PY
```
