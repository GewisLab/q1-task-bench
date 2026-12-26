# 对抗门禁 2：交付裁决

## 待裁决声明

- L1：104 项测试通过；改动文件 Ruff 通过；全仓 Ruff 仍有 69 个存量问题，未虚报通过。
- L2：reset/108 状态算子、FP64 oracle 20/100/500 通过。
- L3：官方适配器 12×500 零差异；NPU policy 官方闭环 500 步通过。
- L4：tensor API 零 host transfer；官方吞吐与 NPU profiling 未运行。

## 红队质疑点

1. PPO 黄金初态缺失，grad/parameter 不能独立验证。
2. ONNX NPU provider/OM 未测。
3. S08 官方吞吐未运行，L4 不完整。
4. 全 NPU 接触物理未实现；本轮目标是否为官方混合架构而非全 NPU 物理。
5. NPU policy 与 GPU 黄金动作存在 CPU/GPU 物理漂移诊断值，不能冒充 NPU 误差。

## 终审结论

**BLOCKED，非 READY_FOR_PR。**

红队确认：

- L1 测试日志命令包含上游 bundle，共 102 项；状态元数据已修正为 dirty。
- L2/L3 官方混合架构证据成立，但不能替代 GPU 黄金全链路或全 NPU 物理。
- NPU policy 对 GPU 黄金动作的诊断误差仍然失败，不能从门禁中删除。
- PPO 独立黄金初态/loss、ONNX NPU provider、S08/L4 吞吐与 profiling 仍缺失。
- 红队故障注入发现显式 `npu:0` 不可用会回退 CPU；已修复为显式抛错，并新增 2 项回归测试。

最小解阻输入见 `blocked.md`。
