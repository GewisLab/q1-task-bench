# C++/OpenMP MuJoCo Rollout 原型

日期：2026-12-24

## 实现

- `ascend/src/q1_ascend/physics/cpp/rollout.cpp`
- `ascend/src/q1_ascend/physics/rollout.py`
- `ascend/src/q1_ascend/tools/benchmark_cpp_rollout.py`

每个环境持有独立 `MjData`，OpenMP 线程只访问自己的数据；模型只读。控制循环直接调用 MuJoCo C API `mj_step`，不近似物理、不模拟数据。编译或运行失败显式报错，无静默 fallback。

当前范围：

- 22 个 position actuator 控制；
- 每个控制步 10 个物理子步；
- 输出 qpos/qvel/xpos/xquat；
- 不含 reward、reference、reset、噪声、延迟和接触统计；
- 默认未接入 `Q1TrackingEnv.step`。

## 精度

4 env、3 个控制步、相同动作序列，C++ 4 线程与 Python 环境逐步对账：

| 项目 | 最大绝对误差 |
|---|---:|
| qpos | `0` |
| qvel | `0` |
| xpos | `0` |
| xquat | `0` |

说明在当前测试范围内，C++/OpenMP 与 Python 调用的是同一 MuJoCo C 路径，结果逐位一致。

## 性能

64 env、每控制步 10 个物理子步、5 次重复中位数：

| 模式 | control-step/s | 相对 Python |
|---|---:|---:|
| Python | `2096` | `1.00×` |
| C++ 1 thread | `2260` | `1.08×` |
| C++ 2 threads | `3691` | `1.76×` |
| C++ 4 threads | `4247` | `2.03×` |
| C++ 8 threads | `8326` | `3.97×` |

这是 **physics-only** 基准，不代表完整环境或 PPO 端到端加速。完整接入仍需处理 reference、reward、reset、RNG、延迟和 auto-reset，并重新做端到端 A/B。

## 结论

C++/OpenMP 物理循环原型真实可用、数值逐位一致，8 线程下物理循环约快 4×。下一步应在默认关闭的前提下接入完整环境步进，先做无噪声、无延迟、无 auto-reset 的逐项对账，再逐步开放训练路径。

原始结果：`reports/cpp_rollout_benchmark_2026-12-24.json`。
