# 算子/图覆盖扫描与对抗门禁 1

## 扫描范围

- 业务源码：`ascend/src/q1_ascend/`
- 测试：`ascend/tests/`、`benchmark/tests/`
- 黄金证据：`reports/gpu_precision_replay_2026-12-24/`、`reports/npu_precision_replay_2026-12-24/`
- 官方参考：`primebot_rl_mjlab@c03c9c7`、`mjlab`
- 契约：`.npu-loop/contract.yaml`
- 场景：`.npu-loop/scenarios.md`

## 覆盖矩阵

| 模块/能力 | 当前实现 | 设备 | 证据 | 状态 |
|---|---|---|---|---|
| policy actor/critic/action | 官方 checkpoint + NPU torch | NPU | `policy_ppo_onnx.json` | PASS |
| PPO grad/parameter | 黄金初态缺失；由终态+梯度反推初值 | NPU | `replay_npu_precision.py:76-99` | NOT_VERIFIED；参数比对循环论证 |
| PPO loss | 未与黄金 loss 数值对账 | NPU | - | NOT_VERIFIED |
| GAE | Triton 失败时 auto 回 Torch NPU 算子 | NPU | `kernels/ppo_ops.py:105-113` | 同设备 backend fallback；非 CPU，但需显式披露 |
| ONNX | CPU provider 对账；NPU/OM 未测 | CPU | `tools/onnx_parity.py` | PARTIAL |
| obs + 9 reward | 融合 NPU 后处理；官方 mjlab 适配器动态对账 | NPU/CPU official | `accuracy_suite_2026-12-24.json`、`reports/npu_loop_2026-12-26/accuracy_suite.json` | 官方适配器动态 20 PASS；native vs Warp 动态 9 FAIL（参考） |
| full reset/done/delay | CPU MuJoCo/环境编排 | CPU | `envs/tracking_env.py`、`accuracy_suite_2026-12-24.json` | reset obs PASS；reward/done 首步动态 FAIL；非全 NPU |
| FK | Triton Ascend | NPU | `test_physics_ops.py`、`operator_trajectory_parity.json` | 随机与 108 黄金状态 PASS |
| RNEA | Triton Ascend | NPU | `test_dynamics_ops.py` | PASS |
| Mass | 28 次 RNEA；CRBA 实验 | NPU | `dynamics.py` | PASS；性能未达标 |
| Jacobian | Triton Ascend | NPU | `test_dynamics_ops.py` | PASS |
| 位置积分 | Triton Ascend | NPU | `kernels/integration.py` | 仅显式位置积分 |
| 关节限位 QP | CPU FP64 主动集 | CPU | `limits.py` | 精度 PASS；设备纯度 FAIL |
| 无接触混合步 | NPU 算子 + CPU FP64 solve | 混合 | `replay_no_contact.py` | 500 步 FAIL |
| contact/self-collision | normal-only PG 原型 | CPU/NPU | `constraint_solver.py` | 非官方完整语义 |
| friction/CCD/warmstart | 未实现 | - | - | MISSING |
| 官方全接触适配闭环 | MjlabVecEnv + 官方 CPU 物理 | CPU official | `reports/official_adapter_replay_2026-12-26/summary.json` | PASS：12×500 零差异 |
| NPU policy 官方闭环 | NPU policy + 官方 CPU 物理 | NPU policy/CPU sim | `reports/npu_policy_official_replay_2026-12-26/summary.json` | PASS：500 步，action max 3.81e-6，MDP 零差异 |
| NPU 全接触物理 | 未实现 | - | - | MISSING |
| native vs official 动态参考 | Q1TrackingEnv native MuJoCo vs mjlab Warp | CPU | `accuracy_suite_2026-12-24.json` | FAIL；不作为 NPU 适配器门禁 |
| 官方吞吐 S08 | 未运行 | - | `mjlab/scripts/benchmarks/measure_throughput.py` | NOT_RUN |
| policy↔CPU sim 边界 | `MjlabVecEnv` tensor API + 计量 | CPU/NPU | `.npu-loop/evidence/boundary_metrics.json` | tensor API 零 host transfer；numpy API 已计量 |
| 实时 SLA | 官方未定义 | - | 官方 benchmark 脚本 | NOT_DEFINED |

## 静态纯度扫描

发现但未隐藏的契约冲突：

1. `physics/no_contact.py:209-237`：热路径显式 `.cpu().numpy()`、CPU solve、H2D/D2H；属于隐藏 CPU solve，契约冲突。
2. `envs/tracking_env.py:824`、`envs/vec_env.py:377`：policy↔CPU sim 显式边界同步，官方允许，但缺少统一计量。
3. `training/ppo.py:516-633`：动作/梯度/指标 host 同步；需区分官方边界与隐藏同步，当前未统一计量。
4. `training/ppo.py:41-52`：设备解析，不是 GAE 回退；GAE 同设备 Torch fallback 见 `kernels/ppo_ops.py:105-113`。
5. `physics/benchmark.py`：基准脚本 host 拷贝属于测量路径，不属于推理热循环，但需在 profiling 中单列。

## 覆盖结论

- 已覆盖：policy actor/critic/action、ONNX CPU provider、reset 刚体算子与 obs 分量、108 状态 FK/RNEA/Mass/Jacobian、FP64 无接触 20/100/500、官方 mjlab 适配器动态 20 步、官方全接触适配闭环 12×500、NPU policy 官方闭环 500 步。
- 部分覆盖：PPO loss/grad/parameter（缺独立黄金初态）、ONNX NPU、无接触 NPU、normal-only contact。
- 未覆盖：全 NPU 接触/摩擦/CCD/warmstart 物理。
- 参考差异：native Q1TrackingEnv 与官方 mjlab/Warp 动态 9 步仍 FAIL；这是 CPU 物理实现差异，不再冒称 NPU 适配器失败。
- 未覆盖：官方全接触/摩擦/CCD/warmstart、完整 reset/done/delay 的 NPU 化、全链路 20/100/500。
- 当前业务代码**不满足** execution purity contract；该缺口已显式记录，不以“算子 PASS”冒充全链路 PASS。

## E01-E12 当前验收裁决

| 编号 | 当前裁决 | 依据 |
|---|---|---|
| E01 | PARTIAL | FP64 限位 500 步 PASS；NPU 限位数量一致，行集合未验证，长轨迹精度 FAIL |
| E02 | PARTIAL | FP64 饱和测试 PASS；NPU 单步覆盖，闭环未单独门禁 |
| E03 | NOT_NPU | 官方延迟路径在 CPU 环境，NPU 化未实现 |
| E04 | NOT_NPU | 自碰撞计数在 CPU 官方路径，NPU 未实现 |
| E05 | NOT_NPU | CCD 在 CPU 官方路径，NPU 未实现 |
| E06 | PARTIAL | NoContactStepper 有限值检查与回滚 PASS；全链路未覆盖 |
| E07 | PARTIAL | policy 多 batch PASS；物理多 env 部分覆盖；2304 全链路未测 |
| E08 | NOT_NPU | timeout/auto-reset 在 CPU 官方路径 |
| E09 | NOT_TESTED | 未注入 Inf/NaN gradient |
| E10 | PASS | 显式 NPU/CUDA 请求不可用时改为 RuntimeError，不再静默回退 CPU；2 项回归测试通过 |
| E11 | PARTIAL | MjlabVecEnv tensor API 零 host transfer，numpy API 已计量；no_contact 隐藏 CPU solve 仍存在 |
| E12 | PARTIAL | 证据指纹已读取 CCD/armature/solref/solimp/actuator 等运行字段；尚未在所有入口强制校验 |

## 过程证据

`.npu-loop/evidence/` 已包含契约要求的六类文件：`command.txt`、`stdout_stderr.log`、`precision_summary.json`、`trajectory.npz`、`profiling.csv`、`model_fingerprint.json`。其中 profiling 与 S08 明确标为 `NOT_COLLECTED/NOT_RUN`，不构成通过证据。

## 交付阻断

红队终审为 `BLOCKED`，最小解阻输入见 `blocked.md`：PPO 独立黄金初态、ONNX NPU provider、S08/L4 吞吐与 profiling、GPU 黄金动作基线确认、全 NPU 物理范围确认。

## 对抗门禁 1

- 挑战方输入：仅 `contract.yaml`、`scenarios.md`、本文件、`evidence/baseline_audit.json`、`git diff` 与源码原始路径。
- 挑战方任务：证伪覆盖矩阵是否漏报、虚报、混淆 CPU/NPU、隐藏回退或跳过异常场景。
- 首次裁决：**FAIL**。发现 reset 范围、PPO loss、ONNX NPU、FK 108 状态和 E01-E12 裁决不完整。
- 修正动作：拆分 PASS 范围，补充 NOT_VERIFIED/NOT_TESTED/NOT_NPU，增加 E01-E12 当前裁决表。
- 复裁：**PASS**。独立挑战方确认动态 9 步 FAIL、随机 3 步 NOT_VERIFIED、PPO 自对账 PASS，覆盖矩阵与原始证据一致。
