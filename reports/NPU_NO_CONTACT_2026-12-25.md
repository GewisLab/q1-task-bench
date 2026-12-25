# Q1 非 reset 算子对账与无接触混合动力学原型（2026-12-25）

## 结论

- 固定 Q1 的 NPU 刚体算子已在 **108 个非 reset  native 轨迹状态**上通过严格逐元素对账；Mass 基准已改为 `build_q1_model` 构建的完整 native 模型。
- 新增独立 `NoContactStepper`：NPU 负责 RNEA、Mass、PD 力与位置积分，CPU 显式执行 FP64 线性求解与关节限位 QP。单步和 20 步检查点通过。
- 关节限位语义已与 MuJoCo 一致：policy 轨迹均在候选与参考的第 46 步触限，无限位行错配，KKT 正常。
- 500 步严格门禁仍未通过：`qacc` 从第 17 步、`qvel` 从第 79 步开始出现 FP32 累积超差；`qpos` 在 20/100/500 检查点均通过。
- 默认 `Q1TrackingEnv` 的 `python/cpp` 后端未改动，训练路径不受影响。

## 非 reset 算子对账

来源：四个 seed × `zero/script/policy` × 9 个控制步，共 108 个状态。参考模型由 `build_q1_model` 构建，包含 native actuator、armature、terrain 与积分器配置。

| 算子 | 最大绝对误差 | 最大 scaled error | 失败元素 |
|---|---:|---:|---:|
| Mass | 8.54e-7 | 0.0135 | 0 |
| Jacobian linear | 1.63e-7 | 0.0063 | 0 |
| Jacobian angular | 4.92e-7 | 0.0240 | 0 |
| RNEA | 6.30e-5 | 0.1695 | 0 |

门禁：`atol=1e-5, rtol=1e-2`。产物见 `reports/npu_precision_replay_2026-12-24/operator_trajectory_parity.json`。

## 无接触混合步

实现：`ascend/src/q1_ascend/physics/no_contact.py`。

每个 2 ms 子步：

1. `rnea_npu(qpos,qvel,0)` 计算 bias。
2. `mass_matrix_npu` 计算含 armature 的质量阵。
3. 按 native actuator 参数计算位置伺服力与 passive damping/spring。
4. 显式 CPU FP64 生成限位行与 `aref`，读取 MuJoCo `efc_R` 正则化，独立主动集解 QP。
5. 显式 CPU FP64 求解 `M qacc = qfrc - bias + qfrc_constraint`。
6. 按 ImplicitFast 阻尼语义求解 `(M + dt·D) qacc_implicit = qfrc_total`；力矩饱和时移除对应 actuator 阻尼导数。
7. 用新速度更新位置，四元数在 NPU kernel 内归一化。

当前 `torch_npu.linalg.solve` 不可用，测试中会产生 NaN，因此原型显式使用 CPU solve，并记录 `cpu_solve_count`；没有静默设备回退。

## 闭环结果

12 条轨迹批量回放，参考为同模型关闭 contact 的 MuJoCo ImplicitFast。

| 控制步 | qpos max abs | qvel max abs | qacc max abs | 结论 |
|---:|---:|---:|---:|---|
| 20 | 1.39e-6 | 3.27e-6 | 3.96e-4 | 检查点通过；script 的 qacc 在第 17 步超差 |
| 100 | 4.16e-5 | 1.14e-4 | 8.79e-4 | 失败：qvel/qacc 超差 |
| 500 | 9.27e-4 | 1.18e-3 | 9.02e-4 | 失败：qvel/qacc 超差 |

- 全程门禁要求所有控制步均无超差，不再只检查 20/100/500 检查点。
- 四条 policy 轨迹均在候选与参考的第 46 步触发关节限位，激活数量一致。
- zero/script 未触发限位，但 FP32 Mass/RNEA 误差持续累积；最大 KKT 残差 `5.68e-14`。
- 12 轨迹候选耗时约 `94.3 ms/控制步`，参考约 `3.94 ms/控制步`；本阶段只验证正确性，不追求性能。

完整指标与原始轨迹：`reports/npu_no_contact_replay_2026-12-25/`。

## CRBA 评估

`mass_matrix_crba_npu` 已实现并通过 108 状态精度与对称性测试，但性能门禁未通过：

| N | RNEA ms | CRBA ms | 结论 |
|---:|---:|---:|---|
| 64 | 13.63 | 45.34 | CRBA 更慢 |
| 256 | 39.24 | 44.69 | CRBA 更慢 |
| 1024 | 141.35 | 47.11 | CRBA 约快 3× |

CRBA 在 20 步回放中的 `qacc` 误差为 `5.36e-4`，差于 RNEA 的 `3.96e-4`，且 12 轨迹耗时约 `440 ms/控制步`。因此默认仍使用 RNEA，CRBA 仅保留为可选实验后端。详见 `reports/npu_crba_evaluation_2026-12-25/summary.json`。

## 下一步

1. 降低 FP32 Mass/RNEA 的 `qacc` 误差；CRBA 已实现并通过精度测试，但 N=64/256 性能不达标，默认仍用 RNEA。
2. 评估补偿算术、关键路径 FP64 或更小误差的复合惯量实现。
3. 在 NPU 全程门禁通过后，再考虑固定 Q1 接触检测与求解；默认训练后端保持不变。

## 复现

```bash
PYTHONPATH=ascend/src \
Q1_XML=/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml \
Q1_MOTION=/workspace/q1/repos/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz \
python benchmark/replay_npu_precision.py --skip-dynamics

PYTHONPATH=ascend/src \
Q1_XML=/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml \
Q1_MOTION=/workspace/q1/repos/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz \
python benchmark/replay_no_contact.py
```
