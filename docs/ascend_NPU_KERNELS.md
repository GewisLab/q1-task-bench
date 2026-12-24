# 仿真侧 Triton 算子实验（Ascend）

> 目标：评估把仿真环境中的奖励/观测计算放到 NPU、用手写 Triton 算子加速的可行性。
> 结论先说：**物理仿真无法上 NPU**（MuJoCo 是 CPU C 库，warp 无 NPU 后端）；
> 奖励计算可以写成 Triton 算子并在 NPU 上正确运行，但在本项目的批量规模下
> **H2D/D2H 传输开销大于计算收益**，因此默认仍走 CPU/NumPy，算子作为实验模块保留。

## 实现

`src/q1_ascend/kernels/reward_ops.py`

把 body 位姿奖励的两项（位置误差、朝向误差）融合为一个 NPU kernel：

```
body_pos = exp(-mean_b ||p_rel_b - p_robot_b||² / std_pos²)
body_ori = exp(-mean_b quat_err(q_rel_b, q_robot_b)² / std_ori²)
quat_err = 2 * acos(|dot(q_rel, q_robot)|)
```

- 一个 program 处理一个环境，内部静态展开 14 个 body
- `acos` 使用 `triton.language.extra.cann.libdevice.acos`（triton-ascend 3.2 的
  `tl.math` 没有 acos）
- 输入 `(N, 14, 3/4)` float32，输出 `(N,)` 两项奖励

## 数值验证

随机数据（N=512），CPU 参考实现与 NPU kernel 对比：

```
max_abs_err = 1.5e-06
```

## 性能基准（Ascend 910B，含 H2D/D2H 与服务同步）

| 环境数 | CPU/NumPy | NPU/Triton | 相对速度 |
|---|---|---|---|
| 512 | 0.26 ms | 0.54 ms | 0.49× |
| 2304 | 0.93 ms | 1.42 ms | 0.66× |
| 8192 | 3.49 ms | 3.31 ms | 1.05× |

结论：批量到 8192 环境时才打平；本项目训练用 2304 环境，NPU 路径更慢。
瓶颈是每步四组张量的 H2D 拷贝（约 1.5 MB）和同步开销，不是 kernel 本身。

## 打包传输尝试（负结果）

把四组张量 `concat` 成一个连续缓冲、一次 H2D + 一次 D2H：

| 环境数 | CPU | 四传输版 | 打包版 |
|---|---|---|---|
| 2304 | 1.11 ms | 1.12 ms | 1.12 ms |
| 8192 | 3.18 ms | 2.66 ms | 3.35 ms |

打包没有收益：`np.concatenate` 本身要复制约 1.5 MB，而且打包后 kernel 的访存
变成大跨度分段读取。此路不通，不再继续优化 kernel 侧的传输。

## 何时会启用

- 环境数 ≥ 8192 的大规模训练（例如多卡并行时单卡批量更大）
- 或者把奖励计算与观测编码合并成单个算子、并复用常驻 NPU 的缓冲区，
  减少每次拷贝的数组数量

当前默认不启用，训练走 CPU 奖励计算；算子保留在包内并通过
`python -m q1_ascend.kernels.reward_ops` 可复现基准。

## PPO GAE 融合 kernel（2026-12-23）

实现：`ascend/src/q1_ascend/kernels/ppo_ops.py`

- 一个 Triton program 处理一个环境，静态展开 `T=24` 的 GAE 反向递推。
- 输出 `advantages` 与 `returns`，避免 Torch 循环中的 24 次 kernel dispatch。
- 保留 `gae_torch()` 作为官方语义参考与 CPU 回退。
- 本机 Ascend 910B、`T=24, N=2304` 实测：

| 指标 | 结果 |
|---|---:|
| max advantage abs error | `1.91e-6` |
| max return abs error | `1.91e-6` |
| Torch | `4.28 ms` |
| Triton | `0.38 ms` |
| speedup | `11.35×` |

训练入口通过 `--gae-backend auto|torch|triton` 控制；非 NPU 或 Triton 不可用时自动回退 Torch。

## 复现

```bash
python -m q1_ascend.kernels.reward_ops
```