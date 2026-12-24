# NPU 刚体动力学算子验证

日期：2026-12-24

## 实现

新增 `q1_ascend.physics.dynamics`：

- `mass_matrix_npu`：通过 RNEA 基向量加速度构造稠密质量矩阵；
- `jacobian_npu`：世界系 body-origin 线速度/角速度 Jacobian；
- `rnea_npu`：包含惯性、Coriolis/centrifugal、重力与 armature 的 RNEA。

实现使用 torch_npu/CANN 张量算子，状态为 FP32 SoA；MuJoCo 3.7 FP64 API 作为权威参考。

## 精度

16 组随机 Q1 状态：

| 算子 | 结果 |
|---|---|
| Mass Matrix 最大绝对误差 | `3.73e-5` |
| Mass Matrix 对称性误差 | `3.73e-5` |
| Jacobian 最大绝对误差 | `3.33e-7` |
| RNEA 最大绝对误差 | `7.88e-2` |
| RNEA normwise 相对误差 | `3.87e-4` |

Mass Matrix 与 Jacobian 达到研究原型精度门禁。RNEA 尚未达到 `1e-5` 逐元素门禁，主要受 FP32 累加和当前未融合实现影响；不能宣称严格无损替换 `mj_rne`。

## 性能

| env | 算子 | MuJoCo CPU | NPU | 结论 |
|---:|---|---:|---:|---|
| 64 | Mass | `3.99ms` | `548.86ms` | NPU 慢 |
| 64 | Jacobian | `6.71ms` | `150.67ms` | NPU 慢 |
| 64 | RNEA | `4.24ms` | `283.84ms` | NPU 慢 |
| 1024 | Mass | `50.02ms` | `616.92ms` | NPU 慢 |
| 1024 | Jacobian | `92.58ms` | `178.80ms` | NPU 慢 |
| 1024 | RNEA | `53.08ms` | `282.53ms` | NPU 慢 |

原因是当前实现由大量小 torch 算子组成，Mass Matrix 还展开 28 个 RNEA 基向量，kernel launch 和调度开销占主导。下一步必须做 Triton/Ascend C 融合与数据布局优化，不能直接把当前版本接入训练默认路径。

## 结论

- 算子已真实运行在 910B，并与 Native MuJoCo 对账；
- Mass/Jacobian 可作为后续融合基础；
- RNEA 仍需精度和性能优化；
- 当前动力学算子**不接入默认后端，不宣称端到端收益**。

原始结果：`reports/dynamics_benchmark_2026-12-24.json`。
