# BLOCKED：交付阻断与解阻输入

## 当前结论

NPU Loop 处于 `BLOCKED`，不得标记 `READY_FOR_PR`。官方 NPU-policy/CPU-sim 混合架构已有强证据，但尚未满足 GPU 黄金全链路与完整 L4 举证。

## 阻断项

### B01：PPO 独立黄金初态缺失

- 现状：`benchmark/replay_npu_precision.py` 用黄金终态参数和梯度反推初态，参数比对循环论证。
- 影响：PPO loss/gradient/parameter 不能独立验证。
- 最小复现：查看 `replay_npu_precision.py:76-99` 与 `policy/replay_tensors.npz`。
- 解阻输入：GPU 黄金 PPO 更新前参数快照（含 optimizer/RNG 状态）或可复现的黄金初态 checkpoint。

### B02：ONNX NPU provider 未测

- 现状：只验证 CPU ONNX Runtime provider 与 NPU torch policy；没有 ONNX NPU/OM 运行证据。
- 影响：端侧部署链路未闭环。
- 解阻输入：ONNX Runtime NPU plugin 或 ATC/OM 工具链、目标硬件与转换日志。

### B03：S08 官方吞吐与 L4 profiling 未运行

- 现状：`profiling.csv` 为 `NOT_COLLECTED`，S08 为 `NOT_RUN`。
- 影响：无法证明性能、资源与同步开销。
- 最小复现：运行 `mjlab/scripts/benchmarks/measure_throughput.py`，4096 env、预热 50、测量 200。
- 解阻输入：完整 benchmark 原始日志、profiling CSV、峰值内存与同步/拷贝统计。

### B04：NPU policy 与 GPU 黄金动作诊断失败

- 现状：NPU/CPU policy 在同输入下 max abs `3.81e-6` 通过；但 NPU policy 在 CPU 官方物理上的动作与 GPU 黄金序列 max abs `0.0131`，失败 2700 元素。
- 影响：不能宣称 GPU→NPU 全链路动作一致。
- 解阻输入：明确验收基线是 GPU 黄金全链路，还是官方 CPU-sim + NPU-policy 混合架构；若后者，需用户正式缩窄 contract/done_definition，不能由实现方自行删掉诊断门禁。

### B05：全 NPU 接触物理未实现

- 现状：contact/friction/CCD/warmstart 仅在官方 CPU 物理覆盖；自研 NPU 路径不支持。
- 影响：若目标要求全 NPU 物理，则当前实现不具备交付条件。
- 解阻输入：明确目标为官方混合架构，或立项实现 NPU 接触/摩擦/CCD/warmstart 并逐阶段对账。

## 已修复但不再阻断

- E10 显式 `npu:0`/`cuda:0` 不可用时曾静默回退 CPU；现已改为显式 `RuntimeError`，回归测试 2 项通过。
- 108 状态 FK、reset obs、官方适配器 12×500、NPU policy 500 步证据已补齐。
