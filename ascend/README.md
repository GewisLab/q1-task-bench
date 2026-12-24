# Q1 Ascend — 统一入口（GPU / NPU 双栈）

启元 Q1（探索版）训练与评测的**统一入口**：设备抽象、统一 benchmark、sim2sim。

> 非官方项目。本仓库由 GewisLab 维护，与启元机器人官方无隶属关系。
> 上游资产（URDF/MJCF/motion）遵守各自仓库的许可与使用声明，本仓库只引用不分发。

## 架构：一个事实来源，两个设备栈

```
PrimebotTech/primebot_rl_mjlab   ← 官方环境、任务与精度基准
        │
        ▼
q1_ascend/
├── contracts.py                 ← 22DOF / 119 obs / 22 action / schema
├── devices.py                   ← policy_device / sim_device 分离
├── hardware.py                  ← Ascend 能力探测与认证边界
├── envs/
│   ├── q1_model.py              ← 资产解析、模型构建、motion 校验
│   ├── math_utils.py            ← 四元数与参考帧数学
│   ├── tracking_env.py          ← native 环境编排（Python/C++ 物理后端）
│   ├── vec_env.py               ← 多进程 shared-memory + worker 标定
│   └── mjlab_env.py             ← 官方 Warp CPU/CUDA adapter
├── runtime/                     ← checkpoint、policy、evaluation、ONNX
├── training/                    ← PPO 与可安装训练 CLI
├── kernels/                     ← 生产 Triton：native 后处理、GAE
├── physics/                     ← FK、integration、Mass/Jacobian/RNEA、约束求解研究
├── benchmark.py                 ← GPU/NPU 同构报告
├── doctor.py                    ← NPU/CANN/资产/反向传播自检
└── tools/                       ← evaluate / parity / benchmark CLI
```

## 目录

```
src/q1_ascend/
├── contracts.py         # Q1 本体、观测、动作、checkpoint/report schema
├── devices.py           # 设备抽象层（policy_device / sim_device 分离）
├── hardware.py          # Ascend 能力探测
├── envs/                # q1_model、math_utils、native/mjlab 后端、VecEnv
├── runtime/             # checkpoint、确定性策略、评估、ONNX 导出
├── training/            # PPO 训练器与 CLI
├── kernels/             # native 后处理与 GAE Triton 算子
├── physics/             # topology、CPU 参考、Triton kernel、算子 benchmark
├── benchmark.py         # 统一 benchmark
├── doctor.py            # 环境自检
└── tools/               # 精度与评测 CLI
tests/                   # unit / envs / kernels / physics / runtime
scripts/                 # 开发包装器与 smoke
```

## 快速开始

```bash
# NPU 最小依赖（不安装 Warp/mjlab/CUDA Torch）
pip install -r requirements-native.txt
pip install torch-npu==2.7.1.post10 triton-ascend==3.6.0.post3
pip install --no-deps -e .

# 0) 官方 Q1 资产（MJCF/motion，仅引用不分发）
export Q1_XML=/path/to/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/path/to/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz

# 1) NPU 训练：真实短程标定选择 worker 数
q1-ascend-train --device npu:0 --num-envs 2304 --workers auto \
    --iterations 3000 --gae-backend triton --logdir logs/training

# 1.1) 显式 worker 数仍然优先
q1-ascend-train --device npu:0 --num-envs 2304 --workers 48 \
    --iterations 3000 --logdir logs/training

# 1.1b) 可选 C++/OpenMP 物理后端（默认 python）
q1-ascend-train --device npu:0 --num-envs 2304 --workers 48 \
    --physics-backend cpp --cpp-threads 2 --iterations 3000

# 1.2) 单卡 NPU 后处理（重锚定/奖励/观测融合到 Triton）
q1-ascend-train --device npu:0 --num-envs 64 --workers 1 \
    --post-devices npu:0 --iterations 100 --logdir logs/training

# 1.3) 双卡 HCCL 数据并行（每卡 32 env、1 worker、1 个 NPU 后处理设备）
MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 HCCL_NPU_SOCKET_PORT_RANGE=26700-26800 \
python -m torch.distributed.run --nproc_per_node=2 -m q1_ascend.training.cli \
    --num-envs 32 --workers 1 --post-devices npu:0,npu:1 \
    --iterations 100 --logdir logs/training

# 2) 评估 / sim2sim / ONNX
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt --device npu:0
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt \
    --backend mjlab --sim-device cpu --motion "$Q1_MOTION" --device npu:0
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt \
    --device npu:0 --graph-mode torchair
python -m q1_ascend.sim2sim --checkpoint logs/training/<run>/model_3000.pt --device npu:0
python -m q1_ascend.sim2sim --checkpoint logs/training/<run>/model_3000.pt \
    --backend mjlab --sim-device cpu --motion-file "$Q1_MOTION" --device npu:0
python -m q1_ascend.sim2sim --checkpoint logs/training/<run>/model_3000.pt \
    --device cpu --export-onnx logs/training/<run>/policy.onnx

# 3) 官方 Warp CPU 物理 + NPU 策略
q1-ascend-train --backend mjlab --sim-device cpu --device npu:0 \
    --motion-file "$Q1_MOTION" --num-envs 64 --iterations 100

# 4) 官方 Warp CUDA 物理 + CUDA 策略（需要 NVIDIA GPU）
q1-ascend-train --backend mjlab --sim-device cuda:0 --device cuda:0 \
    --motion-file "$Q1_MOTION" --num-envs 4096 --iterations 30001

# 5) 物理算子与端到端冒烟
q1-ascend-physics-bench --output reports/physics_benchmark.json
Q1_ASCEND_HOME="$PWD" Q1_SMOKE_RUN_DIR="$PWD/../runs/smoke" bash scripts/smoke.sh
```

资产解析顺序：`Q1_XML` / `Q1_MOTION` 环境变量 > 本机缓存
`/workspace/q1-ascend/assets/q1/` > `~/primebot_rl_mjlab`。
parity 对标还需要官方 mjlab + primebot_rl_mjlab 两个 clone，跑前现拉：
`git clone https://atomgit.com/PrimebotTech/{mjlab,primebot_rl_mjlab}.git /workspace/q1-ascend/upstream/`

## 设备解析规则

| 输入 | 结果 |
|---|---|
| `--device npu:0` | 策略 npu:0，仿真 cpu |
| `PRIMEBOT_DEVICE=cuda:0` | 策略 cuda:0，仿真 cuda:0（本仓库训练路径物理固定走原生 MuJoCo CPU，该字段仅表征解析结果） |
| `CUDA_VISIBLE_DEVICES=0` | 策略 cuda:0，仿真 cpu（原有行为） |
| `ASCEND_RT_VISIBLE_DEVICES=0` | 策略 npu:0，仿真 cpu |
| 均未设置 | cpu |

与上游 PR #1 的 `resolve_training_device()` 优先级一致，便于逐项对齐。

## benchmark 指标

与 mjlab 官方 `scripts/benchmarks/generate_report.py` 对齐：

`success_rate` / `mpkpe` / `r_mpkpe` / `ee_pos_error` / `ee_ori_error` / `joint_vel_error`

另加吞吐：`env_steps_per_sec` / `physics_steps_per_sec` / `device_utilization`

native benchmark 使用固定 `--quality-episodes` 回合计算六项质量指标，并单独记录
`episodes_started/completed/unfinished`，避免只统计已完成回合造成幸存者偏差。

官方 Warp 后端 benchmark：

```bash
python -m q1_ascend.benchmark --backend mjlab --sim-device cpu \
  --checkpoint logs/training/<run>/model_3000.pt --device npu:0 \
  --motion-file "$Q1_MOTION" --num-envs 64 --quality-episodes 16
```

## 物理后端与精度

- `native`：原生 MuJoCo 多进程，吞吐高，但与官方 Warp CPU 存在接触动力学偏差。
- `mjlab + cpu`：官方 `mujoco_warp` CPU 环境，保留官方观测、奖励、终止和域随机化，适合精度对标。
- `mjlab + cuda:0`：官方 `mujoco_warp` CUDA 环境，需要 NVIDIA GPU；无 GPU 时显式报错，不会静默回退。

策略设备与物理设备解耦：可以组合为 `npu:0 + Warp CPU`、`cuda:0 + Warp CUDA` 或 `cpu + Warp CPU`。

## 通用 NPU 能力层

`q1_ascend.hardware` 自动识别 910B/910C/950，记录 SoC、Cube/Vector、L2、HBM、CANN、驱动、torch_npu、Triton、BF16/FP16 和 HCCL 能力；明确排除 310P。未实测家族会标记为 uncertified，不会沿用 910B 的精度结论。

```bash
python -m q1_ascend.doctor --require-npu
```

## Checkpoint 与精度契约

- 新 checkpoint schema：`q1-ascend-checkpoint-v2`。
- 保存 `model`、`normalizer`、`optimizer`、RNG、迭代数与配置。
- 兼容历史 `model`/`policy` 键名与 22 维 `log_std`，加载时迁移为官方 scalar std。
- 评估、sim2sim、ONNX 共用 `DeterministicPolicy`，避免 normalizer/action clip 语义分裂。
- 奖励按官方 `dt=0.02` 缩放；timeout 按 rsl_rl 语义 bootstrap。

## Triton 优化

`kernels/ppo_ops.py` 将 PPO 的 GAE 反向递推融合为单次 NPU kernel：

- 输入 `rewards/dones/values/last_value`，输出 `advantages/returns`。
- Torch 参考实现保留为 CPU/回退路径。
- 本机 2×910B 实测：24×2304 规模最大误差约 `1.9e-6`，相对 Torch 约 `11.3×`。
- reward kernel 已合并到 `kernels/native_ops.py`，不再保留重复实验实现。

`kernels/native_ops.py` 将 native 环境的参考帧重锚定、9 项奖励和 119 维观测融合为单次 NPU kernel：

- 通过 `--post-devices npu:0` 启用，worker 与主进程交替使用同一卡，无并发争用；
- 真实环境 5 步对账：观测最大差约 `1.2e-7`，奖励约 `1e-7`，各项奖励约 `6e-6`；
- 64 env 单步：CPU 后处理约 `59.9ms`，NPU 后处理约 `46.3ms`，环境吞吐提升约 `29%`；
- 双卡 HCCL 数据并行已实测；32 env/卡、2 步/迭代的稳态吞吐约 `1.5×` 单卡。

## 统一精度套件

```bash
python -m q1_ascend.tools.accuracy_suite \
  --device npu:0 \
  --checkpoint logs/training/<run>/model_3000.pt \
  --onnx logs/training/<run>/policy.onnx \
  --motion "$Q1_MOTION" \
  --output reports/accuracy_suite.json
```

默认验证硬件能力、Triton native_ops、PPO 更新和 ONNX；加入 `--strict` 时官方 Warp CPU 动态物理也必须通过。

## 文档

| 文档 | 内容 |
|---|---|
| `../docs/ascend_ADAPTATION_PLAN.md` | 分层适配方案与工程量 |
| `../docs/ascend_CONTRIBUTION_PLAN.md` | 上游贡献边界与计划 |
| `../docs/ascend_NPU_KERNELS.md` | 生产 Triton 算子与基准 |
| `../docs/MULTI_REPO_ADAPTATION.md` | 多仓库训练/推理/微调适配矩阵 |
| `../reports/ascend_END_TO_END_2026-12-23.md` | 910B 端到端优化、精度对标与冒烟结果 |
| `../reports/ACCURACY_MATRIX_2026-12-24.md` | 逐项精度对齐矩阵与 Warp CPU/native 动态边界 |
| `../docs/UPSTREAM_CONTRIBUTION.md` | 上游通用能力边界与 PR 计划 |
| `../reports/MUJOCO_HOTSPOT_AUDIT.md` | 全链路热点与 CPU/NPU 边界 |
| `../reports/PHYSICS_PROTOTYPE_2026-12-24.md` | FK/Integration 真实 NPU 原型 |
| `../reports/CPP_FULL_ROLLOUT_2026-12-24.md` | C++/OpenMP 完整 rollout 与端到端 A/B |
| `../reports/NPU_DYNAMICS_2026-12-24.md` | Mass/Jacobian/RNEA 精度与负性能结果 |
| `../reports/CONSTRAINT_SOLVER_RESEARCH_2026-12-24.md` | 独立接触约束求解研究原型 |
| `../reports/POST_MODE_AB_2026-12-24.md` | 集中 NPU 后处理 A/B |
| `../reports/CPP_OPENMP_ROLLOUT_2026-12-24.md` | C++/OpenMP 物理循环原型 |
| `../reports/GPU_PRECISION_COLLECTION_PLAN.md` | GPU 精度日志采集方案 |
| `../reports/AUDIT_2026-12-24.md` | 全链路审计与通用 NPU 优化 |

## 上游与致谢

启元 Q1 SDK / URDF / 训练链（`PrimebotTech`）、`mjlab`、`mujoco_warp`、`rsl_rl`。
配套仓库：`GewisLab/q1-task-bench`（任务清单 + 数据集 + benchmark 协议）。
