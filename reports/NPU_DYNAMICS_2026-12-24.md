# Q1 Ascend 刚体动力学算子验证（2026-12-24，优化后）

## 结论

- **RNEA 精度失败已修复**：黄金 reset 最大绝对误差由 `9.509` 降至 `2.03e-5`，通过 `atol=1e-5, rtol=1e-2` 逐元素门禁。
- **Mass Matrix 与 Jacobian 均通过**：黄金 reset 最大误差分别为 `2.16e-7`、`2.49e-7`。
- **RNEA 已融合为单个 Triton Ascend kernel**，N=1024 实测约 `5.03 ms`，相比 MuJoCo CPU 约 `10.6×`；相比优化前 NPU eager 实现约 `55×`。
- **Jacobian 已融合为单 kernel**，N=1024 实测约 `3.98 ms`，相比 MuJoCo CPU 约 `23.1×`；相比优化前 NPU eager 实现约 `40×`。
- Mass Matrix 相比优化前 NPU eager 实现提升约 `4.3–41×`，但仍慢于 MuJoCo CPU。
- 以上是**算子级**结果。完整接触/约束求解与端到端 NPU 动力学尚未接入，不能宣称端到端训练加速。

## 根因与修复

原始 RNEA 在黄金 reset 上失败主要由两个问题造成：

1. **参考语义错误**：MuJoCo `mj_rne` 不包含 `armature*qacc`，原实现却加了该项。reset 的关节 `qacc` 最大约 2378，被 `0.004` armature 放大后形成约 `9.51` 误差。现在 RNEA 与 `mj_rne` 一致；Mass Matrix 单独包含 armature。
2. **hinge 递归参考点错误**：父体递推应使用“父体原点到关节原点”的位移，而不是“父体原点到子体原点”。同时补全 `2ωp×(ωj×lever)`，slide 补全 `2ωp×(axis·q̇)`。
3. **多余力矩项**：删除 `cross(cross(ω,c), m·v_com)`，保留标准 `Iα + ω×Iω + c×F`。

Mass Matrix 的 28 个基向量在融合 kernel 内以零重力直接计算，避免“基向量 RNEA 减 bias”的消减误差；黄金 reset 误差因此降到 `2.16e-7`。

## 实现

- `ascend/src/q1_ascend/physics/dynamics.py`
  - 修复 RNEA 递归与 armature 语义。
  - 缓存拓扑常量、重力、轴、杠杆和基向量。
  - RNEA 复用同次 FK；Jacobian 可接收 FK poses。
  - Mass Matrix 使用 28 次融合 RNEA 基向量计算。
- `ascend/src/q1_ascend/physics/kernels/rnea.py`
  - 单 kernel 完成 FK、Newton–Euler 前向递归、力/力矩计算和后向 Jacobian 投影。
  - 每个环境一个 program，全部计算与常量驻留 NPU。
- `ascend/src/q1_ascend/physics/kernels/jacobian.py`
  - 单 kernel 填充根平移/角速度及各祖先关节的 Jacobian 列；根角速度列由同次 FK poses 初始化。
- `ascend/src/q1_ascend/tools/benchmark_dynamics.py`
  - 增加逐元素精度门禁、冷/热启动、同步后延迟、吞吐和 CPU 对照。
- `ascend/tests/physics/test_dynamics_ops.py`
  - 增加黄金 reset、armature 语义和加速度线性回归测试。

## 黄金 reset 精度

参考：`reports/gpu_precision_replay_2026-12-24/dynamics/reset_native_mujoco.npz`。

| 算子 | 最大绝对误差 | 结果 |
|---|---:|---|
| Mass Matrix | `2.16e-7` | PASS |
| Jacobian linear | `8.47e-8` | PASS |
| Jacobian angular | `2.49e-7` | PASS |
| RNEA | `2.03e-5` | PASS |

## 批量性能

优化前 NPU eager 基线来自本次优化前的同机测量；最终数据见 `reports/npu_precision_replay_2026-12-24/dynamics_benchmark_optimized.json`。

| N | 算子 | 优化前 NPU | 优化后 NPU | MuJoCo CPU | 对 CPU 加速比 |
|---:|---|---:|---:|---:|---:|
| 64 | RNEA | 261.18 ms | 0.50 ms | 4.24 ms | 8.46× |
| 256 | RNEA | 300.54 ms | 1.43 ms | 15.71 ms | 10.95× |
| 1024 | RNEA | 278.56 ms | 5.03 ms | 53.32 ms | 10.61× |
| 64 | Mass | 582.70 ms | 13.66 ms | 4.11 ms | 0.30× |
| 256 | Mass | 608.17 ms | 39.33 ms | 15.47 ms | 0.39× |
| 1024 | Mass | 629.25 ms | 141.45 ms | 53.57 ms | 0.38× |
| 64 | Jacobian | 170.67 ms | 1.23 ms | 6.16 ms | 5.00× |
| 256 | Jacobian | 182.48 ms | 1.62 ms | 23.96 ms | 14.81× |
| 1024 | Jacobian | 166.09 ms | 3.98 ms | 92.04 ms | 23.14× |

N=64/256/1024 的所有算子均通过统一 `atol=1e-5, rtol=1e-2` 精度门禁。

## Profiling

`torch_npu.profiler` 对 N=1024 RNEA 的 trace 显示：

- `_rnea_kernel`：1 个 kernel，`5033.12 µs`。
- 其余为 zeros/free 等短事件。
- trace：`reports/npu_precision_replay_2026-12-24/rnea_profile_trace.json`
- 摘要：`reports/npu_precision_replay_2026-12-24/rnea_profile_summary.json`

## 验证

- 动力学与约束测试：`10 passed`。
- 黄金 policy/PPO/ONNX 与算子回放：全部通过。
- 统一严格 benchmark：PASS。
- 之前完成的 4 seeds × 3 动作模式 × 20/100/500 步 Warp CPU 重放对账仍为 36/36，通过。

## 明确未做

- 未接入完整 NPU contact/constraint solver。
- 未宣称端到端 PPO 或物理 rollout 加速。
- Mass Matrix 尚未快于 MuJoCo CPU；后续应评估 CRBA 融合，而不是直接接入训练默认路径。
