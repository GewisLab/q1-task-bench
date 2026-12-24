# Q1 Ascend 物理算子原型验证报告

日期：2026-12-24

## 1. 本次交付

1. `reports/MUJOCO_HOTSPOT_AUDIT.md`：全链路热点与 CPU/NPU 边界审计；
2. `ascend/physics/PHYSICS_OPERATOR_CATALOG.yaml`：7 个物理算子的结构化契约；
3. `ascend/src/q1_ascend/physics/operators.py`：
   - `Q1BatchedFK`
   - `Q1Integration` 显式位置积分子步
4. `ascend/src/q1_ascend/tools/physics_benchmark.py`：可复现 benchmark；
5. `ascend/tests/test_physics_ops.py`：真实 NPU 与 Native MuJoCo 对账；
6. `reports/physics_benchmark_2026-12-24.json` 与 `reports/physics_profile_2026-12-24/`：性能和 msprof 产物。

## 2. 硬件与软件

```text
NPU:        Ascend910_9382 (910B), 24 Cube / 48 Vector
CANN:       9.2.0
driver:     26.2.rc1
torch:      2.14.0+cpu
torch_npu:  2.14.0
triton:     3.6.0 / triton-ascend 3.6.0.post3
MuJoCo:     3.7.0
precision:  FP32
```

这是本机实际运行组合，不代表 910C/950 已认证。

## 3. Q1BatchedFK

### 实现范围

- 输入：`qpos [N,29]`；
- 静态拓扑：26 个机器人 body、1 个 free joint、22 个 hinge、3 个固定 body；
- 输出：`body_pose [N,26,7]`，布局为 `position_xyz + quaternion_wxyz`；
- 每个 NPU program 处理一个环境，按静态拓扑递推；
- 请求 NPU 但 Triton 不可用或输入不在 NPU 时直接报错，不静默回退。

### 数值结果

随机 128 组 qpos 与 `mujoco.mj_kinematics` 的 `xpos/xquat` 对账：

| 指标 | 最大绝对误差 |
|---|---:|
| body position | `5.30e-7` |
| body quaternion | `1.86e-7` |

额外通过：

- 父子骨长恒定测试；
- 拓扑顺序与 joint 类型测试；
- 100 步显式积分轨迹 CPU/NPU 对账；
- 非 NPU 输入严格失败测试；
- 非连续 `qpos/qvel/out` 严格失败，避免 kernel 错寻址；
- 空批次与跨 NPU 设备输入严格失败。

### 性能

| env | MuJoCo loop ms | NPU ms | 加速 |
|---:|---:|---:|---:|
| 64 | 1.766 | 0.326 | 5.4× |
| 256 | 4.809 | 0.563 | 8.5× |
| 1024 | 17.154 | 1.457 | 11.8× |
| 4096 | 65.437 | 5.229 | 12.5× |

NPU 时间为预热后连续 launch 的摊销墙钟时间，包含 launch 开销，末尾统一同步。

## 4. Q1Integration

### 明确边界

本原型只实现给定新速度后的显式位置积分子步：

- free base 位置：`p += v_linear * dt`；
- free base 四元数：复现 `mju_quatIntegrate` 的有限旋转并归一化；
- 22 个 hinge：`q += qvel * dt`。

它**不实现** MuJoCo `implicitfast` 的速度更新、`qDeriv`、接触约束、执行器、限位或 warmstart，因此不能替换完整 `mj_step`。

### 数值结果

与 `mujoco.mj_integratePos` 对账：

| 指标 | 最大绝对误差 |
|---|---:|
| qpos | `1.11e-7` |

覆盖零角速度、大角速度、`q/-q` 和 100 步轨迹。

### 性能

| env | NumPy ms | MuJoCo loop ms | NPU ms | 相对 MuJoCo |
|---:|---:|---:|---:|---:|
| 64 | 0.095 | 0.141 | 0.056 | 2.5× |
| 256 | 0.122 | 0.556 | 0.065 | 8.5× |
| 1024 | 0.224 | 2.260 | 0.144 | 15.7× |
| 4096 | 0.726 | 8.959 | 0.444 | 20.2× |

## 5. msprof 结果

命令示例：

```bash
msprof op \
  --kernel-name=_batched_fk_kernel \
  --launch-count=1 --warm-up=0 \
  --output=/tmp/q1-msprof-fk \
  /workspace/q1/venv/bin/python -m q1_ascend.tools.physics_benchmark \
  --output /tmp/q1-msprof-benchmark.json --iterations 1
```

| kernel | Task Duration | Block Dim |
|---|---:|---:|
| `_batched_fk_kernel` | `125.18us` | 48 |
| `_explicit_integrate_kernel` | `16.14us` | 48 |

两者均被识别为 vector 算子。msprof 提示：

- MTE2/MTE3 活跃带宽利用率低于 80%；
- AI Vector 计算利用率低于 20%。

说明当前原型主要受 launch、标量控制流和少量数据搬运限制，尚未做多 env tiling、数据布局和流水优化。不能据此宣称已达到 Ascend C 的性能上限。

原始 CSV 保存在 `reports/physics_profile_2026-12-24/`。

## 6. 端到端结论

本次原型**尚未接入 `Q1TrackingEnv.step`**，因此：

- 不宣称端到端 SPS 提升；
- 不宣称 CPU physics 已退出关键路径；
- 不宣称 NPU-native physics backend 已完成。

当前价值是证明了两个关键子问题可以在真实 910B 上以 FP32 复现 Native MuJoCo，并获得可测量的单算子加速。下一步应将 FK 与显式位置积分接入一个独立的 hybrid physics step，先验证无接触场景，再逐步加入 RNEA、Mass Matrix、Jacobian 和接触求解。

## 7. 验证状态

- 物理算子专项测试：**11 passed**；
- 仓库完整测试：**46 passed**；
- Ruff：通过；
- 独立复核发现的非连续 NPU 输入错寻址问题已修复，并新增对抗测试。

## 8. 复现

```bash
export Q1_XML=/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/workspace/q1/repos/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz
export PYTHONPATH=/workspace/q1/repos/q1-task-bench/ascend/src

/workspace/q1/venv/bin/python -m pytest -q \
  /workspace/q1/repos/q1-task-bench/ascend/tests/test_physics_ops.py

/workspace/q1/venv/bin/python -m q1_ascend.tools.physics_benchmark \
  --output /workspace/q1/repos/q1-task-bench/reports/physics_benchmark_2026-12-24.json
```
