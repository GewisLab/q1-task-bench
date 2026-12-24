# 集中 NPU 后处理 A/B 验证

日期：2026-12-24

## 实现

新增 `--post-mode worker|main`：

- `worker`：现有模式，每个 worker 在自己的 NPU 上执行 native 后处理；
- `main`：worker 只通过 shared memory 写 packed 状态，主进程一次 H2D、批量 NPU 后处理、一次 D2H；
- 保留 auto-reset 后的 observation 与观测噪声语义；
- 请求 NPU 失败不静默回退。

## 精度

8 env、2 workers、6 步、同 seed、同动作序列：

| 场景 | 结果 |
|---|---|
| `obs_noise=False` | PASS |
| `obs_noise=True` | PASS |

对账项：observation、reward、done、timeout、9 项 reward terms。

## 性能

### 256 env / 8 workers

| 模式 | 中位吞吐 |
|---|---:|
| worker | `9058 env-step/s` |
| main | `8090 env-step/s` |
| main/worker | `0.893×` |

### 1024 env / 32 workers

| 模式 | 中位吞吐 |
|---|---:|
| worker | `25617 env-step/s` |
| main | `23234 env-step/s` |
| main/worker | `0.907×` |

## 结论

本轮两组基准中 main 模式分别慢约 10.7% 和 9.3%，但独立复测存在波动（0.951×–1.039×），因此不能宣称稳定劣势。由于 main 模式尚未证明端到端收益：

- 默认保持 `--post-mode worker`；
- `main` 保留为实验入口，不设为推荐；
- 不宣称端到端收益；
- 下一轮优先做 C++/OpenMP rollout，而不是继续扩大 shared-memory 后处理。

原始结果：`reports/post_mode_benchmark_2026-12-24.json`、`reports/post_mode_benchmark_1024_2026-12-24.json`。
