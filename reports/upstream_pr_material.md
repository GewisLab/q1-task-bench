# 上游 PR / issue 材料

> 当前状态：`QyroTech/qyro_rl_mjlab` issue #1 与 PR #2 已创建并保持 open。
> PR #2 head：`e2dc92091671335a1c3cac494dfe6523222878cb`。
> 四个贡献文件与 `upstream/primebot_rl_mjlab/` 本地 bundle 的 Git blob SHA 完全一致。
> AtomGit 是唯一发布源；GewisLab GitHub 自有仓库不再镜像。
>
> 本机当前缺少 `gh`、GitHub token 与可用 GitHub 直连，因此外部 PR/Issue 更新需用户提供通道；
> 本轮只更新可审查材料并提交 AtomGit。

## 当前 PR #2 范围

- `src/device_plan.py`
- `src/benchmark_schema.py`
- `src/parity_metrics.py`
- `tests/test_generic_contracts.py`

不包含 `scripts/train.py` 修改、Ascend kernel、HCCL、TorchAir、CANN、NPU 物理或端到端训练声明。

以下历史材料保留作档案，不代表当前 PR 范围。

---

## 1. Issue（先提）：CircularBuffer 的两次强制设备同步

**目标仓库**：`PrimebotTech/mjlab`

### 标题

```
CircularBuffer.append/__getitem__ 各有一次可免的设备同步，4096 envs 下占迭代时间 26%
```

### 正文

```markdown
## 现象

profile 官方栈（Q1 tracking 任务，4096 envs）发现 `scene.write_data_to_sim()`
耗时 3.583 ms，其中真正的数据写入只占 0.028 ms，其余在
`DelayedActuator.compute()` 调用链上——具体是 `CircularBuffer` 的两次
强制设备同步：

- `append()` 里的 `torch.any(is_first_push)`
- `__getitem__()` 里的 `torch.all(valid == 0)`

MuJoCo Warp 跑在 GPU 上，这两个归约会把结果读回 CPU，迫使 GPU 停摆等它。

## 关键点：这两次检查在绝大多数情况下本来就会返回同一个答案

- `is_first_push = (_num_pushes == 0)` 只在 `reset()` 把某些 env 的
  `_num_pushes` 清零后的**那一次** `append()` 才可能为真。没有待处理 reset 时
  标志为 False，而 `torch.any` 本来也会返回 False。
- 所有 lag 为 0 时 `idx == self._pointer`，下面的 gather 会返回**完全相同的值**，
  所以 `torch.all(valid == 0)` 这个快捷路径纯属开销。

## 实测收益

RTX 4080 SUPER，4096 envs，同 iteration 数对比：

| 栈 | 迭代耗时 | 吞吐 |
|---|---|---|
| 官方 | 2.985 s | 33,023 env-steps/s |
| + 补丁 | 2.19 s | 45,028 env-steps/s |

-26.6% / +36.3%。30001 迭代从 24.9 小时降到 18.3 小时。

## 数值等价性怎么验的

同 seed、同动作序列，对比**喂给仿真器的输入**是否逐位相同
（30 个控制快照 + 30 个含中途 reset 的快照，全部 `torch.equal`）。

注意：不能对比 loss/reward 轨迹——GPU 物理的并行归约不确定度让同 seed
跑两次官方栈，iteration 0 的 reward 是 -2.25 和 -0.14（最大差 0.44），
轨迹本身不可逐位复现。所以判据只能是"补丁的输入逐位相同"+
"不改任何 RNG/数值路径"。

## 改动范围

只改 `src/mjlab/utils/buffers/circular_buffer.py`，19 增 6 删。
不碰 `_update_lags` / lag 采样路径，RNG 流不变。

## 想确认的问题

1. 这种"用 host 侧标志替代每次归约"的模式，你们是否已有既定约定？
   （我们按最小侵入实现，没有引入新的同步机制。）
2. `__getitem__()` 删掉 `torch.all(valid == 0)` 快捷路径后，
   lag 非均匀分布时的行为是否有你们希望保留的特殊语义？
```

---

## 2. PR（issue 讨论后再提）：同一个补丁

**目标仓库**：`PrimebotTech/mjlab`，base 分支 `main`

### 分支与 commit

```bash
# 1) fork（网页或 API）
gh repo fork PrimebotTech/mjlab

# 2) 本地准备分支（基于上游 HEAD 4a19cb6）
cd /root/autodl-tmp/repos/mjlab
git fetch origin
git checkout -b perf/circular-buffer-no-sync origin/main

# 3) 应用补丁（已用 git apply --check 验证可干净应用）
git apply /root/autodl-tmp/repos/q1-task-bench/patches/mjlab-circular-buffer-no-sync.patch

# 4) 提交并推送
git add src/mjlab/utils/buffers/circular_buffer.py
git commit -F - <<'MSG'
Avoid two forced device syncs in CircularBuffer

append() and __getitem__() each force a GPU->CPU sync on every call via
torch.any/torch.all. Neither check can change its answer in the common case:

- is_first_push is only possibly true on the first append() after reset()
  zeroes _num_pushes for some envs. Gate it on a host-side flag that reset()
  sets, so the sync only happens when a reset is actually pending.
- When all lags are zero, idx == self._pointer, so the gather below returns
  exactly the same values; the torch.all(valid == 0) shortcut was pure overhead.

Verified numerically equivalent by comparing the inputs fed to the simulator
bit-for-bit (torch.equal) over 30 control snapshots plus 30 snapshots that
include a mid-run reset. Loss/reward trajectories cannot be used as the
criterion: GPU physics reductions are non-deterministic, so two runs of the
unmodified stack with the same seed diverge (reward at iteration 0: -2.25 vs
-0.14).

Measured on RTX 4080 SUPER, 4096 envs, same iteration count:
  2.985 s/iter -> 2.19 s/iter  (-26.6%)
  33,023 -> 45,028 env-steps/s (+36.3%)
MSG
git push origin perf/circular-buffer-no-sync

# 5) 提 PR
gh pr create --repo PrimebotTech/mjlab --base main \
  --head <your-user>:perf/circular-buffer-no-sync \
  --title "Avoid two forced device syncs in CircularBuffer (-26.6% iter time @4096 envs)" \
  --body-file <(sed -n '/```markdown/,/```/p' 本文档 | sed '1d;$d')
```

### PR 描述（英文，直接可用）

```markdown
## What

Two forced GPU->CPU syncs per `CircularBuffer` call, removed without changing
any numerical result. 19 insertions, 6 deletions, one file.

- `append()`: gate `torch.any(is_first_push)` behind a host-side flag
  (`_maybe_first_push`) that `reset()` sets. With no pending reset the flag is
  False, and `torch.any` would have returned False anyway.
- `__getitem__()`: drop the `torch.all(valid == 0)` shortcut. When all lags are
  zero `idx == self._pointer`, so the gather below returns exactly the same
  values.

`_update_lags` / the lag sampling path is untouched, so the RNG stream is
unchanged.

## Why it matters

`write_data_to_sim()` costs 3.583 ms at 4096 envs, of which the actual data
write is 0.028 ms. The rest is this call chain. At that scale the loop is
GPU-bound and these two syncs stall the GPU for nothing.

## Numbers (RTX 4080 SUPER, 4096 envs, same iteration count)

| | iter time | throughput |
|---|---|---|
| before | 2.985 s | 33,023 env-steps/s |
| after | 2.19 s | 45,028 env-steps/s |

-26.6% / +36.3%.

## How equivalence was verified

Compared the **inputs fed to the simulator** bit-for-bit (`torch.equal`) over
30 control snapshots plus 30 snapshots that include a mid-run reset.

Loss/reward trajectories are *not* a valid criterion here: GPU physics
reductions are non-deterministic, so two runs of the unmodified stack with the
same seed diverge (reward at iteration 0: -2.25 vs -0.14, max diff 0.44).

## Scope

Incremental only — no refactor of surrounding code, no new synchronization
mechanism, no config or behaviour change.
```

---

## 3. NPU PR：设备解析规范化

**目标仓库**：`PrimebotTech/primebot_rl_mjlab`
**本地分支**：`ascend/device-param`，1 个 commit 领先上游 main：
`58b0036 Add Ascend NPU training support via device resolution and sim/policy device split`

内容：设备解析优先级 `PRIMEBOT_DEVICE → CUDA_VISIBLE_DEVICES →
ASCEND_RT_VISIBLE_DEVICES → cpu`，与上游 `scripts/train.py` 的
`resolve_training_device()` 一致；并把 `cuda`/`npu` 规范化为 `cuda:0`/`npu:0`。

已核对的一致性：`primebot-ascend`（现 `q1-task-bench/ascend/`）的
`src/q1_ascend/devices.py:resolve_device_plan()` 与上游优先级**完全一致**，
唯一差异是规范化行为，本 PR 即以 Ascend 侧为准收敛。

```bash
# 该分支从未 push 过，remote 直接指向上游（不是 fork），所以要先建 fork
gh repo fork PrimebotTech/primebot_rl_mjlab
cd /root/autodl-tmp/repos/primebot_rl_mjlab
git remote add fork https://github.com/<your-user>/primebot_rl_mjlab.git
git push fork ascend/device-param
gh pr create --repo PrimebotTech/primebot_rl_mjlab --base main \
  --head <your-user>:ascend/device-param \
  --title "Ascend NPU: device resolution + sim/policy device split"
```

⚠️ 按 CLAUDE.md 礼仪，NPU 侧细节**不在公开文档里展开**，直到整条链路验证完成。
所以这个 PR 的描述保持最小，只讲设备解析一致性。

---

## 4. 可选的 Issue：Q1 的 `ee_body_pos` 阈值对大幅度动作库过紧

**目标仓库**：`PrimebotTech/primebot_rl_mjlab`（或 mjlab，取决于该配置归属）

素材（全部实测，见 `q1-task-bench/reports/lafan1_motion_difficulty_ranking.md`）：

- `ee_body_pos` 用 `bad_motion_body_pos_z_only`，查 4 个 body
  （`left/right_ankle_roll_link`、`left/right_wrist_yaw_link`）相对 pelvis 的
  **z** 偏差，Q1 配置把阈值从基类默认的 0.25 覆盖成 **0.15 m**
- 各动作库这 4 个 body 的 z 向动态幅度：
  官方 `q1_getUp` 踝 0.38~0.48 m / 腕 0.28~0.37 m；
  LAFAN1 77 库 踝 0.78 m / 腕 0.79~1.15 m
- 相对跟踪精度要求（0.15/幅度）：getUp **31%** vs LAFAN1 中位 **18%**
- 后果：LAFAN1 动作库上训练，episode 长度卡在 ~10 步（上限 500），
  成功率 0%，跑到 6,938 迭代无起飞；同任务官方单动作基线 iter 559 即到 215 步
- 已排除：配置差异 / reset 即刻终止 / 关节噪声 / 数据损坏 / 采样器退化 /
  训练崩溃 / 动作数量（隔离实验：单 LAFAN1 动作同迭代数差 6.9 倍）
- 放宽到 0.25 m 后 LAFAN1 中位降到 30%，与 getUp 的 31% 持平

这个问题**不预设解法**，是提问式 issue：0.15 这个值在 LAFAN1 量级的动作库上
是否还适用，有没有计划随动作库规模调整。

---

## 5. 提交前 checklist

- [ ] 提供 GitHub PAT（`public_repo`）
- [ ] 先提第 1 节 issue，等回应
- [ ] 再提第 2 节 PR，PR 描述里引用 issue 号
- [ ] NPU PR（第 3 节）单独提，描述保持最小
- [ ] 第 4 节 issue 可选
- [ ] 全部在整条链路验证完成后再提（CLAUDE.md 礼仪）
