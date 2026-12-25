# 启元上游最小侵入对齐记录（2026-12-25）

## 上游状态

- 仓库：`QyroTech/qyro_rl_mjlab`
- Issue #1：vendor-neutral `DevicePlan` 提案，open。
- PR #2：导入 device/benchmark/parity 四文件 bundle，open。
- PR head：`e2dc92091671335a1c3cac494dfe6523222878cb`
- Base：`c03c9c76358d2a75c425200f4cef80fd4f02e8a6`

## 逐字节对齐

本地 `upstream/primebot_rl_mjlab/` 与 PR #2 的四个文件 Git blob SHA 完全一致：

| 文件 | Git blob SHA |
|---|---|
| `src/device_plan.py` | `e41dbdcb282e19988ad5754a89fa1b69f831d840` |
| `src/benchmark_schema.py` | `7dfab9926b08b82dd3dc121011afb19dd0baf315` |
| `src/parity_metrics.py` | `784678f922619f054332ee7371a641d6c3873b35` |
| `tests/test_generic_contracts.py` | `fa065f6547b26350fc8ea4ce9c15ed800fd23b3b` |

新增 `MANIFEST.json` 与 `benchmark/tests/test_upstream_bundle.py`，锁定精确文件集合、字节数、SHA256、Git blob SHA，并禁止 vendor SDK 运行时导入。manifest/test 不进入上游 PR 四文件。

## 最小侵入边界

PR 不包含：

- `scripts/train.py` 修改；
- Triton Ascend、HCCL、TorchAir、CANN；
- NPU 物理、接触/约束求解或性能报告；
- 默认训练行为变化。

下游 `devices.py`/`benchmark.py` 与 bundle 的语义差异记录为“上游合并后 adapter 收敛”，本轮不重构。

## 发布策略

- AtomGit 是唯一发布源。
- 已删除 `.github/workflows/mirror.yml`，停止 GewisLab GitHub 自有仓库自动镜像。
- GitHub 仅保留启元上游 PR/Issue。
- 当前环境缺少 `gh`、GitHub token 与可用直连，外部 PR/Issue 更新需用户提供通道；本轮只提交 AtomGit。
