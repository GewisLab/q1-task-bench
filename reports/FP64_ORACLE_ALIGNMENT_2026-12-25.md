# FP64 无接触 oracle 与 MuJoCo 对齐（2026-12-25）

## 结论

**FP64 oracle 已在 20/100/500 步闭环上与 MuJoCo 对齐。**

- 12 条轨迹：4 seed × `zero/script/policy`。
- 500 步最大误差：
  - `qpos = 3.41e-13`
  - `qvel = 7.17e-14`
  - `qacc = 1.63e-12`
- policy 轨迹从第 46 步开始激活关节限位，oracle 与 MuJoCo 保持一致。
- 最大 QP KKT 残差 `5.68e-14`。

本轮完成的是 **FP64 正确性 oracle**，不是 NPU 加速实现。NPU FP32 原型仍未达到 500 步严格门禁。

## 实现

新增 `ascend/src/q1_ascend/physics/fp64_oracle.py`：

1. 在禁用 contact/constraint/sensor 的诊断模型上调用 `mj_forward`，读取：
   - `qM`、`qfrc_bias`、`qfrc_actuator`、`qfrc_passive`、`qacc_smooth`。
2. 仅在真实激活关节限位时，才对仅禁用 contact/sensor 的模型调用 `mj_forward` 并读取 `efc_R`。
3. 独立生成关节限位行、阻抗与 `aref`。
4. 独立主动集求解：
   `min 0.5 f'Df + b'f, f>=0`，
   其中 `D=J M^-1 J^T + diag(R)`，`b=J qacc_smooth-aref`。
5. 独立计算 ImplicitFast 速度推进与 `mj_integratePos` 位置更新。
6. 力矩饱和时排除对应 actuator 的隐式阻尼导数，与 MuJoCo 一致。

## 验证

| 控制步 | qpos max abs | qvel max abs | qacc max abs | 结论 |
|---:|---:|---:|---:|---|
| 20 | 3.33e-16 | 3.11e-15 | 8.27e-13 | 通过 |
| 100 | 3.55e-15 | 1.07e-14 | 2.40e-12 | 通过 |
| 500 | 3.41e-13 | 7.17e-14 | 1.63e-12 | 通过 |

门禁：`qpos=1e-10`，`qvel/qacc=1e-8`。`pass` 同时要求 20/100/500 检查点和**全部 500 个控制步**均无超差；任何中间步超限都会失败。单步测试还覆盖多限位、力矩饱和、无限位和非法输入。

产物：

- `reports/fp64_oracle_alignment_2026-12-25/summary.json`
- `reports/fp64_oracle_alignment_2026-12-25/trajectories.npz`

## 2026-12-26 优化

- 直接复用诊断模型的 `qacc_smooth`，无限位步不再求解一次质量阵。
- 仅在激活限位时执行第二次 `mj_forward`；无限位步不再做约束前向。
- 诊断/约束模型均关闭未使用的 sensor。
- 12×500 步耗时从 `10.67 s` 降至 `7.63 s`，约快 `28.4%`。
- 计数：diagnostic forward 60,000 次、constraint forward 1,382 次、QP 1,382 次、线性求解 61,382 次。
- 精度门禁与 500 步最大误差保持不变。

teacher-forced 归因见 `reports/npu_precision_attribution_2026-12-26/summary.json`：NPU FP32 的主要误差来自 Mass 与 PD force；即使这两项改用 FP64，只要状态仍为 FP32，仍有 43 个超差元素。因此当前严格路线以 FP64 oracle 为准，NPU FP32 继续作为实验路径。

## 后续 NPU 移植顺序

1. 先移植限位行生成、`aref` 和主动集 QP，保持 FP32 误差可度量。
2. 将 Mass 的 28 次 RNEA 替换为 CRBA，减少累积误差与 launch 开销。
3. 评估双分量/补偿算术或关键路径 FP64；当前 NPU Triton 不支持 FP64 load，`torch_npu` FP64 matmul 不可用。
4. 每个移植阶段都重跑本报告的 20/100/500 步门禁；未通过前不接入默认训练后端。
