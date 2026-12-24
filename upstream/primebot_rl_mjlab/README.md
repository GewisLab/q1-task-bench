# Upstream contribution bundle

This directory contains vendor-neutral code proposed for
`PrimebotTech/primebot_rl_mjlab`. It is not installed by `q1-ascend` and does not
modify the upstream working tree.

## Proposed files

- `src/device_plan.py`: policy/simulation device resolution.
- `src/benchmark_schema.py`: versioned benchmark report schema.
- `src/parity_metrics.py`: element-wise atol/rtol comparison.
- `tests/test_generic_contracts.py`: CPU-only contract tests.

## Deliberately excluded

- Triton Ascend kernels, HCCL, TorchAir, CANN detection.
- Native MuJoCo VecEnv and Ascend hardware reports.
- NPU-only checkpoint schema and performance tuning.

Copy these files into a temporary upstream fork only after opening an issue and
confirming the maintainer's preferred module layout.
