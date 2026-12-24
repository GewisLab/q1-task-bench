# GPU 黄金精度日志Schema与 NPU 对账说明

## 目的

本目录定义一类**可重放、可离线对账**的 GPU 精度日志。NPU 不要求安装 CUDA、mjlab 或 Warp CUDA，只需在相同输入上导出同字段 NPZ，再使用 `benchmark/compare_precision_npz.py` 比较。

## 黄金日志内容

每个 seed 目录包含：

- `zero_actions.npz`：零动作序列，`actions [T,22]`。
- `script_actions.npz`：固定正弦脚本动作，不依赖策略。
- `policy_actions.npz`：由固定 checkpoint 在 GPU 上生成的动作，NPU 必须重放该文件，不能自行重新推理后比较动力学。CUDA 策略前向与长轨迹可能存在运行间非确定性，因此每个采集目录的动作文件都是该次运行的唯一输入契约。
- `zero_{warp_cuda,warp_cpu,native_mujoco}_{20,100,500}.npz`：逐步状态快照。
- `script_*`、`policy_*`：同上。
- `warp_cuda_model.json` / `warp_cpu_model.json` / `native_mujoco_model.json`：物理选项和模型维度。

逐状态 NPZ 字段：

| 字段 | 形状 | 说明 |
|---|---|---|
| `action` | `[T,1,22]` | 该步输入动作 |
| `qpos/qvel/qacc` | `[T,1,29/28/28]` | 步进后的真实状态副本 |
| `xpos/xquat` | `[T,1,28,3/4]` | 所有 body 位姿 |
| `robot_xpos/robot_xquat` | `[T,1,26,3/4]` | 机器人 body 子集 |
| `obs` | `[T,1,119]` | actor 观测 |
| `obs_*` | 对应 block | 119 维观测分块 |
| `reward_total` | `[T,1]` | 官方缩放后的总奖励 |
| `reward_*` | `[T,1]` | 9 个奖励项，均已除以权重 |
| `done/timeout` | `[T,1]` | 终止与超时 |
| `nefc/solver_niter` | `[T,1]` | 约束数和求解迭代数 |
| `contact_count` | `[T,1]` | 有效接触数 |
| `contact_geom1/contact_geom2` | `[T,1,S]` | 接触 geom 对，S 为模型 contact slots |
| `contact_dist` | `[T,1,S]` | 接触距离，padding 为 0 |
| `qfrc_actuator/qfrc_constraint` | `[T,1,28]` | 执行器与约束力 |

`policy/replay_tensors.npz` 保存 policy 各 batch 输入/输出、PPO 输入/CPU 梯度与参数、ONNX 输入与三路输出，供 NPU 离线对账。

WarpBridge 接触字段位于 `data.contact.struct`，`geom` 需先转成 NumPy 再按环境分组；机器人 body 子集使用 `body_link_pos_w/body_link_quat_w`。采集器会记录 `contact_slots`，不要依赖固定 512 槽位以外的布局。

状态必须显式 `.copy()`，禁止保存 Warp 可复用缓冲区的视图。采集摘要记录 `frozen_steps`，用于发现状态未推进问题。

## NPU 对账边界

1. **策略/PPO/ONNX 对账**：使用 `policy/replay_tensors.npz` 中的固定输入和参考输出。比较 action、actor、critic、loss、gradients、parameters、GAE 与 ONNX 输出。
2. **native 动态对账**：重放 `*_actions.npz`，NPU 侧 native MuJoCo 应使用相同模型、`timestep=0.002`、种子和终止后 reset 语义。参考目录优先选 `native_mujoco`，不要默认与 Warp CUDA 比。
3. **官方物理解耦对账**：若 NPU 采用 `mjlab + Warp CPU`，物理参考应选 `warp_cpu`，NPU 只负责策略和后处理。
4. **跨后端对账**：Warp CUDA、Warp CPU、native MuJoCo 三者要分别报告，不能把 native-vs-Warp 的差异误标成 NPU 计算误差。

## 离线比较

```bash
python benchmark/compare_precision_npz.py \
  --reference reports/<golden>/dynamics/seed_42 \
  --candidate /path/to/npu_export \
  --atol 1e-5 --rtol 1e-2 \
  --output reports/<npu_comparison>.json
```

默认候选文件名将 `warp_cuda`/`warp_cpu` 替换为 `npu`；也支持同名文件。整数/布尔字段要求完全一致，浮点字段采用逐文件 `atol + rtol * max(abs(reference))` 门禁。缺失字段或缺失文件直接失败。

## 当前状态

- 采集器和比较器已完成语法与自对账测试；比较器单测 3 项通过。
- `benchmark/verify_precision_npz.py` 校验文件完整性、动作一致性、数组形状、有限值和状态推进。
- 黄金日志由 RTX 4080 SUPER 生成，不能把性能数字当作 RTX 4090D 基线。
- 本次不执行 30001 iter 正式训练，不宣称 GPU/NPU 端到端训练精度已对齐。
