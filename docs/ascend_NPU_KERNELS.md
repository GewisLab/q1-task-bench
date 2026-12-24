# Q1 Ascend Triton 算子

## 生产算子

### Native 环境后处理

实现：`ascend/src/q1_ascend/kernels/native_ops.py`

融合：

- 参考帧重锚定；
- 9 项奖励；
- 119 维 observation；
- 常驻 CPU staging 与 NPU packed input/output；
- 单次 H2D + 单次 D2H。

真实 910B、64 env：

| 路径 | 单步 | 吞吐 |
|---|---:|---:|
| CPU 后处理 | `59.9ms` | `1069 env-step/s` |
| NPU 后处理 | `46.3ms` | `1383 env-step/s` |

端到端提升约 29%。CPU/NPU 对账：obs 约 `1.2e-7`、reward 约 `1.0e-7`、terms 约 `6.2e-6`。

### PPO GAE

实现：`ascend/src/q1_ascend/kernels/ppo_ops.py`

- 一个 Triton program 处理一个环境；
- 静态展开 `T=24` 的反向递推；
- 输出 advantages 与 returns；
- 保留 `gae_torch()` 作为语义参考。

真实 910B、`T=24, N=2304`：

| 指标 | 结果 |
|---|---:|
| max advantage abs error | `1.91e-6` |
| max return abs error | `1.91e-6` |
| Torch | `4.28ms` |
| Triton | `0.38ms` |
| speedup | `11.35×` |

训练入口：`--gae-backend auto|torch|triton`。请求 Triton 但条件不满足时显式失败；只有 `auto` 允许回退 Torch。

## 物理算子原型

实现：`ascend/src/q1_ascend/physics/`

- `Q1BatchedFK`：26 body 静态拓扑批量正运动学；
- `Q1Integration`：显式自由基/hinge 位置积分子步；
- 不替代 MuJoCo `implicitfast` 的完整速度更新、接触与约束求解；
- 请求 NPU 时禁止静默 CPU fallback。

详细精度、性能和 msprof 结果见 `reports/PHYSICS_PROTOTYPE_2026-12-24.md`。

## 历史负结果

早期独立 `reward_ops.py` 在 2304 env 下受 H2D/D2H 限制，NPU 路径慢于 CPU；该重复实现已删除。结论不是“奖励不能上 NPU”，而是必须使用常驻 packed buffer，并把参考重锚定、奖励和观测融合到同一个 kernel。

## 复现

```bash
q1-ascend-physics-bench --output reports/physics_benchmark.json
python -m q1_ascend.tools.accuracy_suite --device npu:0 --skip-official
```
