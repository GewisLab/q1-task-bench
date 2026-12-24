# 上游贡献边界与提交计划

## 目标仓库

- `PrimebotTech/primebot_rl_mjlab`：Q1 任务、资产与运行入口，优先接收通用设备解析、benchmark schema、parity 工具和 checkpoint 契约。
- `PrimebotTech/mjlab`：通用框架，仅接收无厂商依赖的小接口改进；新功能先开 issue，并通过 `make test-all` 与 changelog 检查。

## 可上游

1. policy/sim 设备解耦与设备优先级；
2. 版本化 benchmark 报告、指标定义与有限值处理；
3. 逐元素 atol/rtol parity 工具；
4. 官方 checkpoint 的迁移/校验接口与测试；
5. mjlab backend/data-view 协议、真实 MuJoCo-C 参考后端与共同测试。

## 保留在 q1-task-bench

- Triton Ascend、HCCL、TorchAir、CANN/910B 能力探测；
- native MuJoCo VecEnv、worker 标定、C++/OpenMP 原型；
- NPU 原生物理算子、Ascend 性能报告；
- `q1-ascend-checkpoint-v2` 的 NPU RNG/optimizer 扩展。

## 提交顺序

1. 开 issue，说明问题、接口、兼容性与测试计划；
2. 从 `upstream/primebot_rl_mjlab/` 与 `upstream/mjlab/` 复制通用文件到临时 fork；
3. 添加 CPU/CUDA 共同测试，确保不依赖 Ascend；
4. 提交小 PR，不混入 Ascend 专属代码；
5. 合并后再让 q1-task-bench 通过 adapter 复用上游实现。

## 当前状态

通用贡献包与 backend 协议已准备，但尚未修改上游仓库、尚未创建 issue 或 PR。GPU 精度采集已跑通；正式训练后的同 seed GPU/NPU 复评完成后再发第一个 PR。
