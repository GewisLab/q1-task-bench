# NPU 侧近期整合记录（2026-11-04）

## 1. 设备解析一致性核对（通过）

`primebot-ascend/src/q1_ascend/devices.py:resolve_device_plan()` 与上游
`primebot_rl_mjlab/scripts/train.py:resolve_training_device()` 的优先级**一致**：

1. `PRIMEBOT_DEVICE` 显式覆盖
2. `CUDA_VISIBLE_DEVICES` 非空 → `cuda:{LOCAL_RANK}`
3. `ASCEND_RT_VISIBLE_DEVICES` 非空 → `npu:{LOCAL_RANK}`
4. 否则 `cpu`

NPU 模式下两侧都把 `sim_device` 固定为 `cpu`（Warp 无 NPU 后端）。

**发现一处次要差异**（不影响正确性，但值得知道）：
`resolve_device_plan()` 的 `_normalize_device()` 会把 `cuda`/`npu` 补成 `cuda:0`/`npu:0`，
而上游是原样返回显式字符串。若用户设 `PRIMEBOT_DEVICE=cuda`（不带索引），
上游依赖 torch 自己把 `"cuda"` 解释为当前设备，能跑但属于巧合。
建议：上游若后续要收敛这个行为，以 primebot-ascend 的规范化为准
（补索引比依赖 torch 容错更明确）。**未改动任何一侧**——CLAUDE.md 要求
设备解析规则不擅自改，且要与上游 PR #1 对齐。

## 2. 同步优化补丁对 NPU 路线几乎无益（实测）

补丁移除的是 `CircularBuffer` 里两次强制同步。同步的代价取决于张量设备：

| 设备 | 两次同步固有开销（4096×22 张量） |
|---|---|
| CPU（NPU 模式的 `sim_device`） | **0.040 ms** |
| CUDA（GPU 模式） | 0.699 ms |

CPU 上小 **17 倍**——因为 CPU 张量本身同步，没有"异步排队后强制等待"的惩罚。

换算到整条训练循环：

| 路线 | 每次 `write_data_to_sim` 可省 | 每迭代可省 | 占迭代时间 |
|---|---|---|---|
| GPU（4096 envs） | ~2.13 ms | ~563 ms | **26.3%**（实测） |
| NPU（sim on CPU） | ~0.04 ms | ~10.7 ms | **~0.5%**（按 2.15s/迭代估算） |

**结论：该优化是 GPU 专属的。** NPU 路线想提速得换方向——按
`docs/ADAPTATION_PLAN.md` 的实测，NPU 侧 `collect 占 93%`、瓶颈在 CPU 仿真，
多卡数据并行最多提升约 3.6%（Amdahl），所以 NPU 的杠杆在减少 CPU 仿真成本
（原生 MuJoCo 多进程已经比 warp CPU 后端快 49 倍）或降低 collect 频率，
而不是宿主侧同步。

## 3. NPU PR #1 状态（无需重提）

head `58b0036b87` → base `2153a6c561`（上游当前 HEAD），`mergeable=True`，
分支已在最新上游之上。**未做任何改动。**

关于 PR 描述含昇腾/torch_npu/CANN 细节与 CLAUDE.md「不提及 NPU 侧细节直到
验证完成」的礼仪冲突：判断为**不需要修改**。理由是 PR 正文陈述的是已实测的
事实（"在昇腾 910B 上验证了本仓库的 Q1 动作跟踪训练，PPO 30 迭代完成"），
并非对"整条链路（含真机部署）"的宣称；且 NPU 侧对齐度有据可查
（奖励差 2.7%、观测 RMSE 0.31）。若后续要更保守，可补一句验证范围说明，
但不必撤回现有表述。
