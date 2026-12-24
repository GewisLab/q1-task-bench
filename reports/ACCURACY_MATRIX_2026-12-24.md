# Q1 逐项精度对齐矩阵

日期：2026-12-24

## 判定标准

- 绝对容差：`1e-5`。
- 相对容差：`1%`。
- 动态物理项同时记录绝对与相对误差；不因总体平均值通过而掩盖单项失败。

## 结果总览

| 项目 | 结果 | 最大误差/说明 |
|---|---|---|
| 模型维度/执行器/碰撞参数 | PASS | nbody/ngeom/nu/nq 与官方一致 |
| reset qpos/qvel | PASS | qpos `3.0e-8`，qvel `3.9e-7` |
| reset 119 维观测 | PASS | 最大约 `3.9e-7` |
| 参考关节位置/速度 | PASS | 逐步 `0` |
| 参考 anchor 重力 | PASS | 约 `6.0e-8` |
| 上一动作 | PASS | `0` |
| native CPU vs NPU 后处理 | PASS | obs `1.2e-7`，reward `1.0e-7`，terms `6.2e-6` |
| 观测噪声语义 | PASS | CPU/NPU 同 seed 对齐 |
| PPO GAE Torch vs Triton | PASS | `1.9e-6` |
| Policy CPU vs NPU 前向 | PASS | actor `2.2e-7`，critic `1.4e-7` |
| PPO loss/梯度/参数更新 | PASS | loss `1.2e-7`，grad `1.5e-8`，param `6.3e-6` |
| Checkpoint/resume | PASS | iter、optimizer、normalizer、RNG 恢复 |
| ONNX 对账 | PASS | 最大约 `6e-4`，低于 1% |
| 单卡/双卡 HCCL | PASS | 双卡真实训练完成 |
| getUp→lie 微调 | PASS | native 与官方 Warp CPU 均可评估 |
| Warp CPU vs native 动态物理 | FAIL | 见下方 |
| 动态 done 判定 | FAIL | 第 9 步出现差异 |

## 动态物理失败项

官方 Warp CPU 与 native MuJoCo 在 20 步零动作对账中：

| 项目 | 最大绝对差 | 最大相对差 |
|---|---:|---:|
| projected_gravity | `0.362` | `368%` |
| base_ang_vel | `3.116` | 巨大 |
| joint_pos_rel | `0.0864` | 巨大 |
| joint_vel | `1.510` | 巨大 |
| qpos | `0.118` | 巨大 |
| qvel | `3.116` | 巨大 |
| total reward | `0.0275` | `39.1%` |
| root_pos reward | `0.120` | `12.0%` |
| root_ori reward | `0.518` | `53.3%` |
| body_pos reward | `0.156` | `15.8%` |
| body_ori reward | `0.177` | `43.6%` |
| body_lin_vel reward | `0.860` | `87.6%` |
| body_ang_vel reward | `0.459` | `60.9%` |

### 对照实验

依次关闭：

1. 接触；
2. 关节限位；
3. 执行器；
4. 切换 Euler 积分器。

官方 Warp CPU 与 native MuJoCo 仍不逐位一致。Warp CPU 物理为 float32 实现，native MuJoCo 为 float64，且约束/接触实现不同。因此 native 动态物理无法声明与官方 Warp CPU 达到 1% 逐步对齐。

## 推理性能

| 路径 | batch=1 P50 | batch=64 吞吐 |
|---|---:|---:|
| CPU policy | `4.00ms` | `866 samples/s` |
| NPU policy | `0.42ms` | `153861 samples/s` |

NPU batch=1 约快 `9.4×`，batch=64 约快 `178×`。

## 审计后补充验证

- `joint_limit` 已改为使用实际机器人关节角，参考角违规/实际角正常的用例通过。
- 多卡 KL 与 LR 已全局同步；双卡日志中两 rank 的 KL/LR 一致。
- Triton `backend="triton"` 在条件不满足时严格失败，不再静默回退。
- ONNX 三组对比均纳入门禁，并增加动态 batch 1/2/63/64/129 测试。
- checkpoint 精确 CPU 续训、NPU RNG、normalizer eps、best reward 恢复已补齐。
- normalizer 使用本轮局部增量与全局累计统计分离的 Chan/Welford 合并；两轮不等 count 实测 count=32，不重复累计。
- HCCL 梯度平均与单卡 global batch 参考通过。
- PPO 指标改为 NPU 累加，迭代末一次回读。
- native 后处理改为常驻 staging + packed buffer，单次 H2D/D2H。
- 当前完整测试：**33 passed**。

## 结论

- 算子、策略、PPO 更新、checkpoint、ONNX、微调、多卡同步：精度达标。
- 官方 Warp CPU 与 native MuJoCo 的动态物理：未达到 1%。
- 严格官方精度验收必须使用 `--backend mjlab`；大规模吞吐训练使用 `--backend native --post-devices npu:0`。
- 本机无 NVIDIA GPU，GPU 逐步精度对比未实跑；不使用 mock 数据替代。
