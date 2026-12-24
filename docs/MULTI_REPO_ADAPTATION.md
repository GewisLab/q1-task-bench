# Q1 多仓库训推微调适配矩阵

## 结论

不是每个仓库都需要写 NPU 代码。需要适应的是 **设备契约、checkpoint 契约、观测/动作契约和运行入口**，而不是把 NPU 逻辑复制到每个仓库。

推荐分层：

```text
官方 mjlab / primebot_rl_mjlab / rsl_rl
        ↑ 适配器，不改官方源码
q1-task-bench/ascend
  - contracts / runtime / envs / kernels / benchmark
        ↑ 安装与运行
q1-docker
  - 镜像 / Compose / CI / 多卡启动
        ↑ 部署
q1-sdk
        ↑ 数据
GMR
```

## 仓库矩阵

| 仓库 | 训练 | 推理 | 微调 | 需要做什么 |
|---|---|---|---|---|
| `q1-task-bench` | 主入口 | 主入口 | 主入口 | 设备抽象、native/mjlab 后端、Triton、checkpoint、benchmark、多卡 |
| `q1-docker` | 镜像 | 镜像 | 镜像 | 安装运行时、CANN/torch_npu、资产挂载、CI、多卡入口 |
| `mjlab` | 官方参考 | 官方参考 | 官方参考 | 不直接改；通过 `MjlabVecEnv` 适配。长期可上游 PR 分离 sim/policy device |
| `primebot_rl_mjlab` | 官方任务 | 官方任务 | 官方任务 | 不直接改；复用任务配置、MDP、ONNX 元数据，checkpoint 由 adapter 转换 |
| `rsl_rl` | 官方 PPO | 官方 runner | 官方 runner | 不直接改；对齐 timeout bootstrap、normalizer、KL、checkpoint 语义 |
| `q1-sdk` | 不需要 | 真机部署 | 不需要 | 关节 name mapping、IMU、50/100Hz、安全状态机 |
| `GMR` | 数据生成 | 不需要 | 数据生成 | CPU/GPU 设备选项，无需 NPU |

## 两种后端的使用原则

### 官方精度后端

```bash
python scripts/train.py --backend mjlab --sim-device cpu \
  --motion-file "$Q1_MOTION" --device npu:0
```

- 物理：官方 `mujoco_warp` CPU。
- 策略：NPU。
- 优点：官方观测、奖励、终止、域随机化。
- 缺点：CPU 物理慢，不适合大规模吞吐训练。

有 NVIDIA GPU 时：

```bash
python scripts/train.py --backend mjlab --sim-device cuda:0 \
  --motion-file "$Q1_MOTION" --device cuda:0
```

### NPU 加速后端

```bash
python scripts/train.py --backend native --device npu:0 \
  --num-envs 64 --workers 1 --post-devices npu:0
```

- 物理：native MuJoCo float64 CPU。
- 重锚定/奖励/观测：Triton NPU。
- 策略/PPO：NPU。
- 优点：吞吐高。
- 缺点：与 Warp CPU 的接触动力学不逐位一致。

## Checkpoint 与微调

两种后端共用：

- `q1-ascend-checkpoint-v2`
- `model + normalizer + optimizer + RNG`
- `DeterministicPolicy`

微调示例：

```bash
python scripts/train.py --backend native --device npu:0 \
  --motion-file /path/to/q1_lie.npz \
  --resume /path/to/model_3.pt --iterations 4 \
  --num-envs 32 --workers 1 --post-devices npu:0
```

已实跑 `q1_getUp → q1_lie`：resume iter 3，训练到 iter 4，native 与官方 Warp CPU 评估均可执行。

## 不需要重复适配的部分

- 关节顺序、119/22 契约：只在 `contracts.py` 定义一次。
- 观测/动作/奖励：官方后端直接复用；native 后端用 Triton 对齐。
- checkpoint：统一 adapter，不让每个仓库各写一套。
- 性能报告：统一 schema，不分别在 mjlab、docker、sdk 中实现。
- SDK 关节映射：只在部署 adapter 做，不进入训练代码。

## 上游协作建议

1. 先在 `q1-task-bench` 完成适配与验证。
2. 将通用 device abstraction、checkpoint adapter、benchmark schema 提 PR 到 mjlab/rsl_rl。
3. 不在官方仓库长期维护 NPU fork。
4. NPU 专属 kernel 保留在 `q1-task-bench/ascend/kernels`。
