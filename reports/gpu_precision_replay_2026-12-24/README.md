# Q1 GPU 可重放精度黄金日志（2026-12-24）

- 状态：**日志完整性 PASS；跨后端动态精度未对齐**
- 设备：NVIDIA GeForce RTX 4080 SUPER 32GB（不是旧报告的 RTX 4090D 48GB）
- checkpoint：正式 `model_30000.pt`，SHA256 `d8fed6cc44468349ec3b6fdc70fb65f2c379361fd8882693bc94e448b0db02de`
- motion SHA256：`133e79d897eef3d7a2988019245f75b460e5cfac2d7571b4447345aa71db4344`
- seeds：`42 / 0 / 123 / 2026`
- 输入契约：每个目录保存本次实际使用的 `zero/script/policy_actions.npz`；NPU 必须重放动作文件，不能自行重新推理后比较动力学。

## 1. 内容与校验

- 4 seeds × 3 动作模式 × 3 后端 × 20/100/500 步，共 108 份动态 NPZ；另含 reset、动作、policy/ONNX 产物。
- 36 份 500 步轨迹通过 `benchmark/verify_precision_npz.py`：字段、形状、有限值、动作一致性、状态推进全部通过。
- `policy/replay_tensors.npz` 含 75 个数值数组，无 object dtype，全部有限。
- `compare/offline_compare_selftest.json`：36 组同文件对账通过。
- `SHA256SUMS`：原始产物校验和。
- `manifest.json`：完整采集配置、reset、逐项动态指标、policy/PPO/ONNX、环境信息。
- `summary.json`：跨后端汇总、首个差异步、回放张量清单。
- `source_provenance.json`：提交与版本来源。远端上传不含 `.git`，故 manifest 的 commits 为 null，以该文件为准。

## 2. 正式 checkpoint GPU 评测

32 env、32 episodes、seed 42：

| 指标 | 结果 |
|---|---:|
| 成功率 | 100% |
| episode 长度 | 500 / 500 |
| mean return | 45.2477 |

这仅证明该正式 checkpoint 在本机可评估，不代表 GPU/NPU 训练精度已对齐。

## 3. Policy / PPO / ONNX

| 对账 | 最大绝对误差 |
|---|---:|
| Policy CPU vs CUDA（各 batch action） | `1.049e-5` |
| PPO loss CPU vs CUDA | `0` |
| GAE advantages / returns | `0` |
| ONNX CPU vs Torch CPU | `1.907e-6` |
| ONNX CUDA vs Torch CPU | `7.153e-6` |
| checkpoint round-trip | `0` |

Policy action 最大误差略高于 `1e-5` 绝对阈值，但低于 1% 相对门禁；应按项目既有 `abs <= atol + rtol*abs(ref)` 逐元素判定，不能只看单个 max_abs。

## 4. 动态物理（500 步）

### Warp CUDA vs Warp CPU

| seed | 动作 | qpos max_abs | qvel max_abs | obs max_abs | nefc max_abs | done 一致 |
|---:|---|---:|---:|---:|---:|---|
| 42 | zero | 0.0002498 | 0.01105 | 0.01105 | 4 | 是 |
| 42 | script | 0.0004482 | 0.05509 | 0.05509 | 8 | 是 |
| 42 | policy | 0.92251 | 9.69977 | 9.69977 | 76 | 否（首差 step 354） |
| 0 | zero | 0.0002267 | 0.01394 | 0.01394 | 4 | 是 |
| 0 | script | 0.0004810 | 0.05254 | 0.05254 | 8 | 是 |
| 0 | policy | 0.90864 | 9.71037 | 9.71037 | 76 | 否（首差 step 320） |
| 123 | zero | 0.0002505 | 0.01177 | 0.01177 | 4 | 是 |
| 123 | script | 0.0005289 | 0.05964 | 0.05964 | 8 | 是 |
| 123 | policy | 0.93611 | 9.70561 | 9.70561 | 60 | 否（首差 step 316） |
| 2026 | zero | 0.0002402 | 0.00977 | 0.00977 | 4 | 是 |
| 2026 | script | 0.0006102 | 0.04506 | 0.04506 | 8 | 是 |
| 2026 | policy | 0.95732 | 9.71281 | 9.71281 | 60 | 否（首差 step 322） |

结论：零动作/脚本动作差异较小，但**不是零误差**；策略动作在长轨迹上发生分叉。CUDA 策略前向和长轨迹存在运行间非确定性，因此不能只用 seed 宣称动作一致，必须重放日志动作。

### Warp CPU vs native MuJoCo

| 动作 | qpos max_abs | qvel max_abs | obs max_abs | nefc max_abs | done 一致 |
|---|---:|---:|---:|---:|---|
| zero | 0.20468 | 5.84909 | 5.84909 | 92 | 否 |
| script | 0.23122 | 6.55679 | 6.55679 | 92 | 否 |
| policy | 1.6856–1.6914 | 30.983–31.014 | 30.983–31.014 | 80–84 | 否 |

native 与 Warp 使用不同接触/约束实现和精度，不能作为逐步 bit 一致参考。native-vs-Warp 的 FAIL 不应直接归因于 NPU。

## 5. 与旧 fixed 报告的关系

旧 `gpu_precision_2026-12-24_fixed` 的 Warp CPU `qpos/qvel/qacc` 在 500 步内完全不变，属于状态快照/推进问题，其 `0.2057` 不能作为真实 GPU 动力学结论。本报告所有 500 步轨迹均通过状态推进校验。

## 6. NPU 对账方法

1. 策略/PPO/ONNX：读取 `policy/replay_tensors.npz` 的固定输入，与 NPU 输出逐元素比较。
2. native NPU 物理：重放 `dynamics/seed_*/policy_actions.npz` 等动作文件，导出同字段 NPZ。
3. 官方 Warp CPU 物理解耦：物理参考选 `warp_cpu`，不要选 native。
4. 使用：

```bash
python benchmark/compare_precision_npz.py \
  --reference reports/gpu_precision_replay_2026-12-24/dynamics/seed_42 \
  --candidate /path/to/npu_export \
  --atol 1e-5 --rtol 1e-2 \
  --output reports/npu_vs_gpu_seed42.json
```

默认候选文件名将 `warp_cuda/warp_cpu` 替换为 `npu`，也支持同名文件。整数/布尔字段要求完全一致；浮点字段逐元素采用 `atol + rtol*abs(reference)`。

## 7. 明确未做

- 未执行 30001 iter 正式训练。
- 未执行 NPU 实测；本报告是 GPU 输入与参考日志，不是 NPU 通过证明。
- 未将 RTX 4080 SUPER 性能与 RTX 4090D 基线直接比较。
- 未把 native-vs-Warp 差异标记为 NPU 计算误差。
