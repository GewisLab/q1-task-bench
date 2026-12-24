# Q1 MuJoCo 全链路热点审计

日期：2026-12-24

## 1. 范围与方法

审计路径：

```text
PPO rollout
  → H2D observation
  → normalizer / actor-critic / action sampling
  → D2H action
  → MultiProcessVecEnv barrier + shared memory
  → Q1TrackingEnv.step
      → 10 × mj_step
      → reference / robot state / reward / observation
  → reward、done、timeout 回传 PPO
```

本报告使用真实 2×Ascend 910B 环境，不使用 mock 数据。性能数据来自：

1. 生产形状训练：`2304 env / 64 workers / 24 steps`，连续 2 次迭代；
2. 单进程 CPU 路径 `cProfile`：`64 env × 20 step`；
3. worker 扩展基准：固定 `2304 env`，分别使用 32/48/64/96 workers；
4. 既有 policy 与 GAE benchmark。

当前容器 cgroup 配额为 32 CPU 核、128GB 内存；`nproc=640` 不是可用配额。

## 2. 端到端时间分解

生产形状稳态第 2 次迭代：

| 阶段 | 秒 | 占迭代 |
|---|---:|---:|
| `collect` | 2.280 | 93.1% |
| `learn` | 0.170 | 6.9% |
| 总迭代 | 2.450 | 100% |

`collect` 内部：

| 阶段 | 秒 | 占迭代 |
|---|---:|---:|
| 环境物理、后处理、IPC | 2.1544 | 88.0% |
| NPU normalizer + policy + sampling | 0.0814 | 3.3% |
| H2D | 0.0082 | 0.3% |
| D2H | 0.0036 | 0.1% |

结论：当前是 CPU 环境侧瓶颈。即使移除全部 NPU policy、传输和 PPO 更新，理论上限也只有约 `1.12×`。

## 3. 单进程函数级热点

`Q1TrackingEnv(nenv=64)`，20 个控制步，每个控制步 10 个物理子步：

| 函数/阶段 | 调用次数 | 累计秒 | 占比 | 数据形状/说明 |
|---|---:|---:|---:|---|
| `Q1TrackingEnv.step` 自身 Python 循环 | 20 | 0.247 | 18.5% | `nenv=64` |
| `mujoco.mj_step` | 12800 | 0.619 | 46.2% | `64 env × 10 substeps × 20 steps` |
| `relative_reference` | 1280 | 0.157 | 11.7% | 每 env 14 个 body |
| `_robot_state` | 1408 | 0.102 | 7.6% | `xpos/xquat` + 14 次 `mj_objectVelocity` |
| `quat_apply_batch` | 1280 | 0.061 | 4.6% | `(14,3)` |
| `_obs_row` | 1408 | 0.016 | 1.2% | `(119,)` |
| NumPy `mean/sum/reduce` | 多次 | 约 0.14 | 约 10.5% | 奖励与约简临时数组 |

`mj_step` 是最大单项热点；Python 主循环、参考重锚定和 robot state 合计也占约 38%。这说明两条优化路线都成立：

1. 减少每个环境的物理计算成本；
2. 将可批处理的参考重锚定、奖励和观测迁出 CPU worker。

现有 NPU 融合后处理已将 64 env 单步从约 `59.9ms` 降到 `46.3ms`，但 `mj_step` 本身无法通过该算子消除。

## 4. worker 扩展实测

固定 `2304 env`，每个 worker 使用独立 `Q1TrackingEnv`：

| workers | env/worker | ms/global step | env-step/s |
|---:|---:|---:|---:|
| 32 | 72 | 117.37 | 19630 |
| 48 | 48 | 88.73 | 25968 |
| 64 | 36 | 99.74 | 23099 |
| 96 | 24 | 112.51 | 20478 |

48 workers 在本次隔离基准中最好，64 workers 与生产训练接近。建议默认值在 48–64 之间按动作库、seed 和训练阶段标定，而不是继续增加进程数。

## 5. CPU / NPU / 传输边界

| 模块 | 当前位置 | 输入 → 输出 | 评估 |
|---|---|---|---|
| PPO normalizer/actor/critic/sampling | NPU | obs `[N,119]` → action `[N,22]` | 已迁移，非当前瓶颈 |
| H2D/D2H | Host ↔ NPU | obs/action/reward/done | 已批量 packed，当前占比 <1% |
| GAE | NPU Triton | `[T,N]` → advantages/returns | 已迁移，约 10× Torch |
| PD / integration | CPU MuJoCo C | `qpos/qvel/ctrl` → 新状态 | 当前关键路径 |
| FK / robot state | CPU MuJoCo C + Python | `qpos` → body pose/velocity | 可抽取，下一批原型 |
| Reference / reward / observation | CPU worker，可选 NPU worker 后处理 | ref + robot state → obs/reward | 已证明 NPU 融合有效 |
| Contact / constraint solver | CPU MuJoCo C | dynamic contacts | 最高难度，最后迁移 |
| Barrier / shared memory / lifecycle | CPU Host | `[N,*]` buffers | 系统协调语义，保留 Host |

## 6. 优化优先级

### P0：保留可复现基线

- Native MuJoCo CPU 作为唯一数值参考；
- 所有新物理算子记录 shape、dtype、精度、调用次数和 profiling 产物；
- kernel 加速不等于端到端加速。

### P1：CPU runtime

1. workers 在 48–64 间标定；
2. CPU affinity / NUMA 绑定；
3. worker 内 `OMP_NUM_THREADS=1`；
4. 将逐 env Python 循环逐步下沉到 C++/OpenMP；
5. 评估阶段跳过已结束 env（已实现）。

### P2：NPU 基础物理算子

优先实现可独立验证的：

1. `Q1BatchedFK`；
2. `Q1Integration` 的显式位置/四元数积分子步；
3. PD controller；
4. observation/reward/reset 融合。

`Q1Integration` 第一阶段只覆盖显式积分子步，不冒充 MuJoCo `implicitfast` 的完整积分语义。

### P3：结构化刚体动力学

FK → RNEA → Mass Matrix → Jacobian。先固定拓扑、静态 shape、FP32，再考虑 Ascend C 深度优化。

### P4：接触动力学

固定候选碰撞对、定长 contact buffer、mask、固定迭代 PGS/Projected Gradient。该后端必须标记为独立 physics backend，不能声明与 MuJoCo Newton solver 无损等价。

## 7. 软件版本门禁

本次实际运行环境：

```text
SoC:        Ascend910_9382 (910B)
CANN:       9.2.0
driver:     26.2.rc1
torch:      2.14.0+cpu
torch_npu:  2.14.0
triton:     3.6.0
package:    triton-ascend 3.6.0.post3
Python:     3.12.15
MuJoCo:     3.7.0
```

该组合已在真实 910B 上完成现有 Triton 算子和本轮原型的运行验证，但它不等于官方兼容矩阵中的全部认证组合。跨 910C/950 必须重新实跑并标记 `uncertified`，不能沿用本机结论。

## 8. 复现命令

```bash
export Q1_XML=/workspace/q1/repos/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/workspace/q1/repos/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz
export PYTHONPATH=/workspace/q1/repos/q1-task-bench/ascend/src

/workspace/q1/venv/bin/python /workspace/q1/repos/q1-task-bench/ascend/scripts/train.py \
  --device npu:0 --num-envs 2304 --workers 64 \
  --iterations 2 --steps-per-env 24 --profile-rollout \
  --logdir /tmp/q1-profile-production --save-every 100
```

函数级热点使用 `cProfile.Profile()` 包裹 `Q1TrackingEnv.step`，再通过 `pstats.Stats.sort_stats("cumulative")` 输出。
