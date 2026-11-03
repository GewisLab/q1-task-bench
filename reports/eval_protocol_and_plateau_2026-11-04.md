# 统一策略质量评测协议 + 77 动作训练平台期诊断（2026-11-04）

## 1. 新能力：`benchmark/eval_policy.py`

在此之前只有两类 benchmark：训练吞吐（`train_benchmark.py`）、推理部署
（`inference_benchmark.py`）——**没有能回答"这个策略到底好不好"的**。
于是 `/loop` 第 3 项"按统一 benchmark 协议产出详细对比报告"根本无从产出。
本脚本补这一块。

评什么（全部取自任务自身指标，不自定义）：

* **episode 长度**：随机起始后能撑多久（上限 500 控制步 = 10s）
* **成功率**：撑到上限的比例——最直观的"策略是否可用"
* **跟踪误差**：`Metrics/motion/error_*`（anchor/body 的位置、旋转、线速度、
  角速度、关节位置/速度），官方定义的跟踪质量指标
* **终止构成**：撑满 vs 提前失败

设计要点：

* **固定 seed**：策略有随机性（episode 起始由 adaptive 采样决定），
  不固定 seed 的话两次评测的差异分不清是策略变了还是采样变了。
* **多 env 并行**：512 个 env 同时跑比串行快一个量级，且 episode 相互独立。
* **误差按重置 env 数加权**：mjlab 的 `MetricsManager.reset()` 把
  `episode_sums / step_count` 对**本次重置的 env** 取均值后塞进 `extras['log']`，
  是批均值而非逐 env 值。按每批重置的 env 数加权累加才能得到正确的总体均值。
* **直接用官方 inference policy**：`runner.get_inference_policy()`，与 play.py 同路径。

实现时踩的两个 wrapper 坑（`RslRlVecEnvWrapper` 与裸 env 返回不同）：

| | `RslRlVecEnvWrapper` | 裸 `ManagerBasedRlEnv` |
|---|---|---|
| `reset()` | `(TensorDict, extras)` **2 元组** | `obs_dict` |
| `step()` | `(obs, rew, dones, extras)` **4 元素** | `(obs, rew, term, trunc, extras)` **5 元素** |
| `dones` | **已合并** `terminated\|truncated` | 分开 |

因为 wrapper 把 dones 合并了，且 `time_outs` 只在非有限时域时才进 extras，
所以"是否撑到上限"改用 `env.max_episode_length` 直接比，不依赖 extras 管道。

## 2. 对比基线（同 seed=0，256 envs）

| 模型 | ep_len 均值 | 成功率 | err_body_pos | err_anchor_pos | err_joint_pos |
|---|---|---|---|---|---|
| 官方 M1 基线**收敛**（`model_30000`） | 499.8 | **99.6%** | 0.0237 | 0.1126 | 0.380 |
| 单动作 run（`model_6000`） | 486.0 | 95.7% | 0.0289 | 0.1443 | 0.515 |
| **77 动作**（`model_1000`） | **8.2** | **0.0%** | 0.1195 | 0.1388 | 1.302 |

官方收敛基线 99.6% 成功率，是全项目的参照上界。

## 3. 77 动作训练平台期（**需要关注**）

训练日志走势（iter 0 → 1786）：

| iter | ep_len | reward | err_body_pos | ee_body_pos 终止数 |
|---|---|---|---|---|
| 0 | 5.54 | -0.800 | 1.452 | 618 |
| 115 | 5.88 | 0.020 | 0.096 | 657 |
| 805 | 10.25 | 0.350 | 0.129 | 420 |
| 1035 | 14.66 | 0.610 | 0.129 | 399 |
| 1610 | 9.85 | 0.370 | 0.130 | 410 |

**症状**：`time_out` 始终为 0（从没有 episode 撑到 500 步上限），
`ee_body_pos` 终止占绝对主导（~410/1000）。err_body_pos 在 iter 115 从
1.45 骤降到 0.096 后**又涨回 0.130 并走平**，reward 在 iter 1035 见顶 0.63
后回落。ep_len 在 9.85~14.66 之间震荡，**没有持续起飞**。

对照官方单动作基线（同任务同配置）：

| iter | ep_len | reward | ee_body_pos |
|---|---|---|---|
| 0 | 11.84 | -2.410 | 233 |
| 559 | 236.77 | 11.200 | 10 |
| 1118 | 442.09 | 27.750 | 1 |
| 6333 | 483.88 | 37.560 | 0 |

官方基线 iter 559 就起飞到 236 步，iter 1118 到 442 步。
77 动作跑到 1786 步还在 ~10 步。

### 排除了哪些原因（都是实测，不是推测）

1. **配置不同？否。** 逐项对比 `MotionCommandCfg`：`sampling_mode=adaptive`、
   `joint_position_range=(-0.1, 0.1)`、`adaptive_lambda=0.8`、
   `ee_body_pos threshold=0.15`、`body_names` 14 个——**完全一致**。
2. **reset 即刻终止？否。** 实测 reset 后立刻触发 `ee_body_pos` 的比例：
   单动作 0.0%、77 动作 **0.0%**。所以不是初始状态就超差。
3. **关节噪声过大？否。** 我一度怀疑 `joint_position_range` 用默认的 ±0.52 rad
   （`commands.py:623` 的默认值），但实测 Q1 配置是 **±0.1 rad**，噪声很小。
4. **数据损坏？否。** 826,584 帧全部通过骨长恒定/限位校验。
   我一度以为"每动作 240 秒"是 bug，实际 LAFAN1 原始 BVH 就是
   7,184~9,172 帧 @30fps（239~306 秒）——**是我对 LAFAN1 的时长假设错了**。
   转换正确性也核对过：`aiming2_subject2.bvh` 9,172 帧 → npz 15,286 帧
   = 9172 × 50/30 ✓。

### 结论与处置

配置与官方一致、数据合法、初始状态无问题，所以这不是 bug，
而是**77 个长动作（每个 ~240 秒，共 ~5.2 小时动作数据）比单动作难一个量级**。
官方基线单动作 iter 559 起飞；77 动作需要更长时间或不同配置。

**未擅自改动官方配置**（改阈值/采样模式属于偏离官方，需用户决策）。
训练继续跑着——它是主要资产，杀掉就什么都没了。
若到 iter ~8000 仍无起飞迹象，应考虑：
降低单 episode 内的动作切换频率、或先在小动作子集上预热。

## 4. LeRobot 数据集转换（独立复现）

用 `lerobot_to_mjlab_npz.py` 把 Apache-2.0 的 `primebot-motion-dataset`
（LeRobot v3.0，852 帧，敬礼+挥手）转成 mjlab npz 并用 `verify_npz.py`
独立校验：

| 动作 | 帧数 | `right_shoulder_roll` 实测 | 标准 `q1_v3.xml` | full_range |
|---|---|---|---|---|
| 敬礼 | 160 @50fps | [-1.6096, -0.1800] | ⚠️ 超 0.070 rad（容差内） | ✅ |
| 挥手 | 550 @50fps | [-2.7213, 0.0000] | ❌ 超 1.18 rad | ✅ |

**证实该数据集是在宽限位模型（`q1_v3_full_range.xml`/`q1_v3_mc.xml`，
限位 `[-2.7925, 0.087266]`）上录制的**——已验证事实，不是推测。
敬礼骨长波动 0.184 mm、标称偏差 0.050 mm，贴地正确。
此结论 `datasets/README.md` 第 2 节早已记录，本轮是独立复现并补了精度
（原记录只说"全部通过校验"，没提敬礼其实也超标称限位 0.070 rad）。

转换需 pyarrow/pandas 读 parquet，而 `q1-official` 两者都没有且不能装
（包版本被锁），故用 `/root/autodl-tmp/venvs/isaaclab/bin/python`
（pyarrow 23.0.1 + mujoco 3.15.0）。**没有合并进正在跑的训练**——
改动作库等于废掉已跑的迭代。

## 5. 本轮修正的自己错误

诊断过程中我两次被实测打脸，都记下来以免复发：

1. 猜"±0.52 rad 关节噪声导致 reset 即刻终止"——实测 Q1 配置是 ±0.1 rad，
   且 reset 即刻触发率 0.0%。**猜配置不如打印配置。**
2. 猜"LAFAN1 是 1~10 秒短片，每动作 240 秒是 bug"——实际 BVH 就是
   239~306 秒。**猜数据规模不如查原始文件。**
