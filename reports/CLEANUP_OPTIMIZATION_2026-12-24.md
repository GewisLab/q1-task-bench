# 仓库清理与真实优化总结

日期：2026-12-24

## 1. q1-task-bench 结构

- `envs/q1_model.py`：资产解析、模型构建、motion 校验；
- `envs/math_utils.py`：四元数与参考帧数学；
- `envs/tracking_env.py`：只保留环境编排、step/reset 与后处理；
- `envs/worker_calibration.py`：真实 worker 标定；
- `physics/topology.py`、`reference.py`、`kernels/`、`benchmark.py`：物理算子分层；
- 删除无生产调用的 `kernels/reward_ops.py`；
- 测试按 `unit/envs/kernels/physics/runtime` 分组，增加 `npu`/`integration` marker；
- 新增 `q1-ascend-train`、`q1-ascend-eval`、`q1-ascend-bench`、`q1-ascend-doctor`、`q1-ascend-physics-bench` entry points。

## 2. 真实优化结果

### Worker 自动标定

- 读取 cgroup CPU 配额，不使用宿主 `nproc`；
- 对真实环境运行 32/48/64/96 workers 候选，3 次中位数；
- 2304 env 实测选中 48 workers，约 `27.8k env-step/s`；
- 标定结果按输入 hash 缓存，`--recalibrate-workers` 可强制重跑；
- 单 NPU + 多 worker 自动切换 main 批量后处理，避免大量 NPU context。

### 集中 NPU 后处理

- 实现 `worker|main` 两种模式；
- obs/reward/done/timeout/terms 同 seed 对账通过，含观测噪声；
- 本轮 main 模式未证明稳定收益，复测存在波动；
- 默认保持 worker 模式，main 作为实验入口。

### C++/OpenMP rollout

- 真实 MuJoCo C API，独立 `MjData`，OpenMP 线程不共享可变状态；
- qpos/qvel/xpos/xquat 与 Python 逐位一致；
- 64 env、8 线程 physics-only 约 `4×`；
- 默认未接入完整环境，不宣称端到端加速。

## 3. q1-docker

- 发布镜像消费 `git archive` 生成的不可变 wheel + SHA256；
- 新增 `locks/versions.lock`；
- Compose 拆为 `compose/base.yml` 与 `compose/dev.yml`；
- 修复 CI `chmod`、hadolint 与 Compose fallback；
- GPU/NPU workflow 改为自托管真机构建、wheel 校验和端到端冒烟；
- 当前嵌套容器仍缺 `CAP_SYS_ADMIN`，实际镜像构建未执行，静态检查全部通过。

## 4. 上游贡献

- 新增 `docs/UPSTREAM_CONTRIBUTION.md`；
- `upstream/primebot_rl_mjlab/` 包含无 Ascend 依赖的设备解析、benchmark schema、parity 工具与测试；
- 尚未修改上游仓库、尚未创建 issue/PR。

## 5. 验证

- Ascend 与上游通用契约联合测试：**56 passed**；
- Ruff、compileall、hadolint、shellcheck、Compose、AtomGit workflow 校验通过；
- wheel 构建并确认包含 C++ 源码；
- GPU 精度报告到达后补 CUDA 共同测试与正式训练复评。
