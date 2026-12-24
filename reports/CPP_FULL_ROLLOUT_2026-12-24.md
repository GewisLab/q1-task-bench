# C++/OpenMP 完整 Rollout 集成

日期：2026-12-24

## 实现

- C++ 控制批步进已通用化：不再硬编码 22 关节、29 qpos 或 28 qvel；
- 支持每子步绝对控制目标，可接入 actuator delay；
- 输出 qpos/qvel/qacc/xpos/xquat、contact/constraint 计数、solver iteration 和 self-collision 计数；
- `Q1TrackingEnv` 新增 `physics_backend="python|cpp"` 与 `cpp_threads`；
- `MultiProcessVecEnv`、PPO 配置和 CLI 已接通；
- 默认仍为 `python`，C++ 为显式可选后端。

## 精度

真实 Q1 模型、同 seed、同动作：

| 场景 | 结果 |
|---|---|
| 无噪声/无延迟/无 auto-reset，20 步 | qpos/qvel/obs/reward/done/terms 逐位一致 |
| 噪声 + delay=10 + auto-reset，30 步 | 逐项逐位一致 |
| C++ 1/2/4/8 线程 | 与 Python 一致 |
| 短程 NPU PPO 训练 | 通过 |

C++ 只负责物理子步、控制写入、接触统计和状态导出；motion、RNG、noise、reward、termination、adaptive sampling、auto-reset 与 NPU 后处理仍由 Python 编排。

## 性能

### 单进程完整环境，64 env

| 后端 | 中位 control-step/s |
|---|---:|
| Python | `16.24` |
| C++ 8 threads | `38.59` |
| 加速 | `2.38×` |

### MultiProcessVecEnv，256 env / 8 workers

| 后端 | 中位 env-step/s |
|---|---:|
| Python | `7393` |
| C++ 2 threads/worker | `11221` |
| 加速 | `1.52×` |

达到端到端 `1.5×` 目标。C++ 路径保持默认关闭，正式训练需显式使用：

```bash
q1-ascend-train --device npu:0 --num-envs 2304 --workers 48 \
  --physics-backend cpp --cpp-threads 2 --iterations 3000
```

## 上游边界

- 通用 C++/OpenMP 控制批步进可提上游，但需改为正式 CMake/setup 构建；
- Q1 维度、资产映射、NPU 后处理和 SHM 编排留 q1-task-bench；
- 上游 backend/data-view 协议已单独准备在 `upstream/mjlab/`。
