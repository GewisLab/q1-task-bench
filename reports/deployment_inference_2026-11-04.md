# 真机/边缘部署 benchmark：ONNX 推理延迟、内存、数值对账

对应 `/loop` 计划第 4 项。测量对象是**官方栈自己导出的** `policy.onnx`
（不是我们另搓的导出路径），checkpoint 为 `q1_tracking/2026-11-04_00-20-17`
的 `model_6000.pt`（训练 6000 迭代的策略）。

脚本：`benchmark/inference_benchmark.py`（两 phase，见下）。

## 结论速览

| 指标 | 实测 | 判据 |
|---|---|---|
| torch ↔ onnxruntime 最大偏差 | **1.43e-06** | tol 1e-5 → ✅ |
| bit-exact 比例 | 22.65% | fp32 累加顺序差异，见下 |
| 推理延迟 P50 / P99（batch=1，CPU） | **0.046 / 0.059 ms** | 控制周期 20ms → 占 **0.29%** |
| 进程峰值 RSS | **81.7 MB** | — |
| 模型文件 / 参数量 | 895 KB / 228,740 | — |
| 部署 venv 体积 | 0.24 GB | — |

**判定：该策略可以放心用 ONNX 部署到真机。** 推理只占控制周期 0.29%，
内存 82 MB，任何边缘计算单元都跑得动；数值与 torch 参考一致到 1.4e-6。

## 为什么要分两个环境跑

| phase | 环境 | 依赖 |
|---|---|---|
| `reference` | `q1-official` conda | torch + mjlab（建 env 采真实 obs、跑官方 `as_onnx()`） |
| `onnx` | `q1-deploy` venv | **只有** onnxruntime + numpy + psutil |

真机上不会装 torch。把对账和延迟测量放进一个**故意不带 torch**的干净 venv，
测出来的才是部署侧的真实数字；和训练环境混跑会测成 torch/onnxruntime 混用的结果。

`q1-deploy` venv 是新建的（`/root/autodl-tmp/venvs/q1-deploy`，onnxruntime 1.31.1
+ onnx 1.18.0 + numpy 2.4.6 + psutil）。**没有动 `q1-official` 的任何包**——
那个环境的 onnx 1.18.0 / protobuf 5.29.6 / wandb 0.17.9 是被 CLAUDE.md §5
锁死的组合，pip 一动就可能连锁破坏正在跑的 4096-env 训练。

## 数值对账：比的是同一个函数

对账最怕"拿另一个等价实现来对"。所以参考侧不是自己搭 MLP，而是：

```python
runner = runner_cls(env, asdict(cfg.agent), device="cpu")       # 照抄官方 play.py:158
runner.load(pt, load_cfg={"actor": True}, strict=True, ...)      # 官方加载方式
onnx_model = runner.alg.get_policy().as_onnx(verbose=False)      # 与 export_policy_to_onnx 同一模块
```

`as_onnx()` 正是官方 `export_policy_to_onnx()` 内部用的模块，forward 是
`obs_normalizer(x) → mlp(x) → deterministic_output(x)`——
**观测归一化统计量也烘焙进了 ONNX**，所以对账覆盖了归一化。

输入是**真实 obs**：在 CPU 上建 64-env 环境跑 40 步，采到 2560 个 119 维样本
（范围 -32.98 ~ 30.86，均值 0.022，std 1.395），不是合成零值。
观测组的选取也没猜键名，而是问策略自己：`policy.obs_groups` 给出已解析的组名列表
（这里是 `['actor']`，逐维核对 119 ✓，与 CLAUDE.md 记载一致）。

| 偏差 | 数值 |
|---|---|
| max abs diff | 1.431e-06 |
| mean abs diff | 8.388e-08 |

bit-exact 只占 22.65%，这是**预期的**，不是问题：onnxruntime 的 MatMul/Gemm 与
torch 的累加顺序不同，fp32 下末位有差异。动作值量级约 ±9，
相对误差 ~1.6e-7，远小于任何控制意义上的影响。判据用"max abs diff < tol"
而不是 `torch.equal`，就是这个原因。

## 推理延迟

batch=1（真机单实例），onnxruntime CPUExecutionProvider，500 次取分位：

| 指标 | 数值 | 占 20ms 控制周期 |
|---|---|---|
| P50 | 0.0456 ms | 0.23% |
| P99 | 0.0585 ms | 0.29% |

**测量时机器并不空闲**：CPU load 13~18、GPU 69%（4096-env 全量训练正在跑）。
所以这是**偏保守**的数字；空闲机器上会更快。

策略每控制周期（20ms）必做一次，0.29% 的占用意味着即使换成慢 10 倍的边缘 CPU
也只剩 3% 预算，离真机部署的硬约束极远。

## 内存

| 项 | 数值 |
|---|---|
| 进程峰值 RSS | 81.7 MB |
| policy.onnx 文件 | 894.9 KB |
| 参数量 | 228,740 |
| 部署 venv 整体 | 0.24 GB |

82 MB 峰值 RSS 里绝大部分是 onnxruntime 运行时本身，模型只占 895 KB。

## 一个部署约束：官方导出是静态 batch=1

官方 `export_policy_to_onnx()` 用 `dynamic_axes={}`，所以 `policy.onnx` 的
batch 维是**静态 1**（`obs[1, 119]`）。

- 对真机：**这是正确选择**。单实例推理，静态 shape 让 onnxruntime 能做更激进的优化。
- 副作用：**这个文件不能做批量推理**。喂 batch>1 会直接
  `InvalidArgument: Got invalid dimensions for input: obs ... Got: 2048 Expected: 1`。

若将来要批量推理（sim2sim 加速、多机器人），需另导一个动态 batch 版本；
本次不做——部署目标就是单台 Q1。

脚本已内置这个识别：读模型的输入 shape，静态 batch 为 1 时对账自动逐样本循环，
延迟表会跳过不支持的 batch 并说明原因，不会静默出错。

## ONNX 产物的两种，别搞混

官方 `save()` 在每个 `save_interval`（本任务 500）会导出两个文件：

| 文件 | 大小（77 动作 run） | 内容 | 用途 |
|---|---|---|---|
| `policy.onnx` | **895 KB** | 纯策略：`obs[1,119] → actions[1,22]` | **真机部署用这个** |
| `<run_name>.onnx` | **714 MB** | 策略 + 整个动作参考库（joint_pos/vel、body 位姿、速度…） | 仅 sim2sim 回放 |

714 MB 那个把 826,584 帧的参考动作全打包进去了，是给 sim2sim 用的，
**不是**真机部署产物。部署时只取 `policy.onnx`。

## 复现

```bash
# 1) 参考（q1-official）
python benchmark/inference_benchmark.py --phase reference \
    --checkpoint <run_dir> --motion-file src/assets/motions/q1/q1_getUp.npz \
    --num-envs 64 --collect-steps 40 --max-samples 2048 \
    --output /root/autodl-tmp/artifacts/deploy_ref.npz

# 2) 对账 + 延迟 + 内存（q1-deploy venv，故意不带 torch）
/root/autodl-tmp/venvs/q1-deploy/bin/python benchmark/inference_benchmark.py \
    --phase onnx --policy <run_dir>/policy.onnx \
    --reference /root/autodl-tmp/artifacts/deploy_ref.npz \
    --batches 1 --warmup 50 --iters 500
```

## 已知边界

- 只测了 **MLP 策略**（Q1 tracking 任务用的是 MLP，无 RNN/CNN）。
- 只测了 onnxruntime CPU provider；TensorRT/边缘 NPU 未测（机器上也没装）。
- checkpoint 是 6000 迭代的策略；等 77 动作全量训练（`q1_full_77motions_v2`）
  出模型后应重跑一遍，因为动作维度/网络规模可能不同（本任务恰好同为 22 维 119 观测）。
