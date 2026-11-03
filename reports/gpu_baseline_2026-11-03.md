# GPU 基线：Q1-Tracking-No-State-Estimation

> 实测时间：2026-11-03 ｜ 机器：AutoDL RTX 4080 SUPER（32G）+ 16 核 CPU
> 目的：建立 Q1 官方栈在 NVIDIA GPU 上的**黄金基线**，作为 NPU 侧对标的基准。

## 1. 环境组合（实测可用）

| 组件 | 版本 | 说明 |
|---|---|---|
| Python | 3.11.18 | conda 环境 `q1-official` |
| mujoco | **3.7.0** | 不能用新版，见 §3 |
| mujoco-warp | 3.7.0.1 | PyPI 版即官方锁定的 `ea7f05b` |
| warp-lang | **1.12.1** | 不能用 1.19，见 §3 |
| torch | 2.11.0+cu128 | CUDA 12.8 |
| onnx | **1.18.0** | 与 protobuf 5.29.6 绑定 |
| protobuf | **5.29.6** | 不能用 6.x/7.x，见 §3 |
| wandb | **0.17.9** | 新版移除 `Settings(start_method=)` |
| tensorboard | **2.20.0** | 新版要求 protobuf 6.x，冲突 |

安装命令（`uv pip`，目标解释器 `q1-official`）：

```bash
conda create -n q1-official python=3.11 -y
uv pip install --python $CONDA/envs/q1-official/bin/python -e mjlab[cu128]
uv pip install --python $PY -e primebot_rl_mjlab
# 版本修正（uv pip 不读 [tool.uv.sources] 的 git 锁定，需手动对齐）
uv pip install --python $PY mujoco==3.7.0 warp-lang==1.12.1 \
    onnx==1.18.0 protobuf==5.29.6 wandb==0.17.9 tensorboard==2.20.0 scipy
```

## 2. 冒烟训练结果

命令：

```bash
python scripts/train.py Q1-Tracking-No-State-Estimation \
  --agent.max-iterations 5 --env.scene.num-envs 64 --agent.logger tensorboard \
  --motion-file src/assets/motions/q1/q1_getUp.npz
```

| 指标 | 值 |
|---|---|
| 状态 | ✅ 5/5 iterations 完成，checkpoint 正常落盘 |
| 总步数 | 7,680 env-steps（64 envs × 24 steps × 5 iter） |
| 总耗时 | 8.84 s |
| 吞吐（含学习） | **869 env-steps/s** |
| 吞吐（仅采集） | **1,026 env-steps/s** |
| 物理吞吐 | **10,256 physics-steps/s**（decimation=10） |
| collection/learning | ~97% / ~3% |
| 设备 | cuda:0（RTX 4080 SUPER） |

> 注：这是 64 envs 的小规模冒烟值，仅证明链路可用。官方配置为 4096 envs，
> 吞吐会高得多。正式基线需补 4096 envs × 30001 iterations 的完整跑批。

## 3. 踩坑记录（按遇到顺序）

| # | 现象 | 原因 | 解法 |
|---|---|---|---|
| 1 | `uv sync` 拉 nightly dev 版 mujoco 404 | mjlab 的 `[tool.uv] override-dependencies` 允许 `mujoco>=3.7.0.dev0`，指向 py.mujoco.org nightly，而该 URL 已失效 | 用 `uv pip install` 代替 `uv sync`（不读 git/nightly 锁定） |
| 2 | `mujoco._enums.mjtEnableBit has no attribute 'mjENBL_MULTICCD'` | mujoco-warp 3.7.0.1 配 mujoco 3.17.0，新版 mujoco 删了该枚举 | 锁定 `mujoco==3.7.0` |
| 3 | `ModuleNotFoundError: scipy` | mjlab terrains 依赖 | `pip install scipy` |
| 4 | Warp codegen `Referencing undefined symbol: xmat` | warp-lang 1.19.0 与 mujoco-warp 3.7.0.1 的 kernel 不兼容 | 锁定 `warp-lang==1.12.1` |
| 5 | wandb `Settings(start_method='thread')` extra_forbidden | wandb 新版（0.31）移除该参数，rsl_rl 5.0.1 仍在使用 | 锁定 `wandb==0.17.9` |
| 6 | onnx `Protobuf gencode 6.31.1 runtime 5.29.6` | 新版 onnx 需要 protobuf 6.x | 锁定 `onnx==1.18.0` |
| 7 | wandb `cannot import name 'Deprecated'` | protobuf 6.x/7.x 破坏 wandb 0.17.9 的 proto 模块 | 锁定 `protobuf==5.29.6` |
| 8 | tensorboard `gencode 6.31.1 runtime 5.29.6` | tensorboard 2.21 需要 protobuf 6.x，与 wandb 0.17.9 冲突 | 锁定 `tensorboard==2.20.0` |
| 9 | wandb `api_key not configured (no-tty)` | rsl_rl 默认 logger=wandb，容器内无 TTY | `--agent.logger tensorboard` |

**版本组合结论**：`mujoco 3.7.0 + mujoco-warp 3.7.0.1 + warp-lang 1.12.1 +
torch 2.11.0+cu128 + onnx 1.18.0 + protobuf 5.29.6 + wandb 0.17.9 + tensorboard 2.20.0`
是当前**实测可用**的组合。注意：这套与 `primebot-ascend` 的
`docs/VERSION_MATRIX.md`（NPU 侧 torch 2.7.1 + torch_npu 2.7.1.post10）** torch 大版本不同**，
两侧的 torch 无法共用环境，需分别维护（见 `docs/VERSION_MATRIX.md` 补充说明）。

## 4. 下一步

1. 补正式基线：4096 envs × 30001 iterations（官方配置），记录完整收敛曲线
2. 跑 mjlab 官方 benchmark：`python mjlab/scripts/benchmarks/measure_throughput.py`
3. 同任务 NPU 侧跑同一套配置，出对标报告（`reports/`）
4. sim2sim 验证 checkpoint：`python primebot_rl_mjlab/scripts/play.py`

## 5. 复现

```bash
conda activate q1-official
cd primebot_rl_mjlab
python scripts/train.py Q1-Tracking-No-State-Estimation \
  --agent.max-iterations 5 --env.scene.num-envs 64 --agent.logger tensorboard \
  --motion-file src/assets/motions/q1/q1_getUp.npz
```
