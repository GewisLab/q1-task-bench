# Q1 非 reset 算子对账与无接触混合动力学原型（2026-12-25）

## 结论

- 固定 Q1 的 NPU 刚体算子已在 **108 个非 reset  native 轨迹状态**上通过严格逐元素对账；Mass 基准已改为 `build_q1_model` 构建的完整 native 模型。
- 新增独立 `NoContactStepper`：NPU 负责 RNEA、Mass、PD 力与位置积分，CPU 显式执行 FP64 线性求解。单步和 20 步闭环通过。
- 500 步结果 **不作为精度通过项**：四条 policy 轨迹在第 46 步触发关节限位，而原型尚未实现限位约束；zero/script 轨迹保持有限，但 FP32 动力学误差逐步累积。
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
4. 显式 CPU FP64 求解 `M qacc = qfrc - bias`。
5. 按 ImplicitFast 阻尼语义求解 `(M + dt·D) qacc_implicit = qfrc - bias`，用 `qacc_implicit` 更新速度。
6. 用新速度更新位置，四元数在 NPU kernel 内归一化。

当前 `torch_npu.linalg.solve` 不可用，测试中会产生 NaN，因此原型显式使用 CPU solve，并记录 `cpu_solve_count`；没有静默设备回退。

## 闭环结果

12 条轨迹批量回放，参考为同模型关闭 contact 的 MuJoCo ImplicitFast。

| 控制步 | qpos max abs | qvel max abs | qacc max abs | 结论 |
|---:|---:|---:|---:|---|
| 20 | 1.32e-6 | 3.27e-6 | 4.17e-4 | 通过 |
| 100 | 3.32e-3 | 1.04e-2 | 1.56e-1 | 失败：policy 已触发限位 |
| 500 | 2.94e-2 | 3.20e-2 | 1.42e-2 | 失败：policy 已触发限位 |

- 四条 policy 轨迹均在候选与参考的第 46 步触发关节限位；原型没有限位约束，不能宣称继续对齐。
- zero/script 500 步保持有限且未触发限位，但最大误差分别达到 `qpos=5.59e-4/qvel=1.19e-3` 与 `qpos=3.79e-4/qvel=9.73e-5`，说明 FP32 算子误差会累积。
- 12 轨迹候选耗时约 `228.9 ms/控制步`，参考约 `6.74 ms/控制步`；本阶段只验证正确性，不追求性能。

完整指标与原始轨迹：`reports/npu_no_contact_replay_2026-12-25/`。

## 下一步

1. 在无接触原型中实现关节限位约束，或先用显式限位安全动作过滤扩展 policy 轨迹。
2. 将 Mass 的 28 次 RNEA 替换为 CRBA，降低混合步开销。
3. 在限位安全轨迹通过后，再考虑固定 Q1 接触检测与求解；默认训练后端保持不变。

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
