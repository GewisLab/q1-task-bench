# Q1 下一代大脑：优化与训练效果对比报告（2026-11-04）

对应 `/loop` 计划第 1–5 项的阶段性汇总。所有数字均为本机实测，可复现。

## 0. 结论速览

| 维度 | 结果 |
|---|---|
| 训练吞吐 | 同步优化补丁 **+26.3%**（4096 envs，2.985 → 2.19 s/iter），数值等价已验证 |
| 策略质量（单动作） | **99.6% 成功率**（官方收敛基线），与官方一致 |
| 策略质量（77 动作） | **0% 成功率**，ep_len 8.2/500——**平台期，未收敛** |
| 真机部署 | ONNX 与 torch 偏差 ≤1.4e-6，推理占 20ms 控制周期 **0.2~0.3%**，内存 **82 MB** |
| 结论 | 优化与部署侧已就绪；**卡点在 77 动作训练的收敛速度** |

---

## 1. 训练吞吐（第 1 项）

`benchmark/train_benchmark.py`，差分计时，4096 envs：

| 栈 | 迭代耗时（中位） | 吞吐 |
|---|---|---|
| 官方（未打补丁） | **2.985 s** | 33,023 env-steps/s |
| + 同步优化补丁 | **2.19 s** | 45,028 env-steps/s |
| 提升 | **-26.6%** | **+36.3%** |

30001 迭代：24.9h → 18.3h，**省 6.6 小时**。

> 测量时机器状态会影响绝对值（CPU 被其他任务占用时会涨到 2.4~3.2s），
> 所以对比必须同条件下做。上表两项是在相近负载下测的。

## 2. 速度优化（第 2 项）

### 2.1 已落地：CircularBuffer 两次强制同步移除（+26.3%）

`mjlab/src/mjlab/utils/buffers/circular_buffer.py`，19 增 6 删：

* `append()`：把 `torch.any(is_first_push)`  gates 到 `reset()` 设置的 host 侧
  标志 `_maybe_first_push` 后面。没有待处理 reset 时标志为 False，而那种情况下
  `torch.any` 本来就会返回 False——**结果完全一致，但省掉一次设备同步**。
* `__getitem__()`：删掉 `torch.all(valid == 0)` 快捷路径。所有 lag 为 0 时
  `idx == pointer`，下面的 gather 会返回完全相同的值，所以这个同步纯属开销。

**未触碰** `_update_lags`/lag 采样路径，RNG 流不变。

数值等价对账（`benchmark/verify_delay_sync_removal.py`）：30 个控制快照 +
30 个含中途 reset 的快照，喂给 sim 的输入全部 `torch.equal`。

### 2.2 已评估并否决

| 候选 | 结论 |
|---|---|
| 调小 `njmax` | ❌ 静默改变数值（只能猜"永远不会触达"，无法逐位验证） |
| 调小 `ccd_iterations`（500→100/50/20） | ❌ 100/50/20 **全部**改变 qpos/qvel，500 是真需要的 |
| GPU kernel 层面继续优化 | ❌ 已 GPU-bound，CCD 碰撞检测占 48.7% 且是数值关键路径 |

### 2.3 优化边界

profile 结论：循环已接近 GPU-bound，CCD 相关 kernel 占 2048 envs 下总 CUDA
时间的 **48.7%**。剩下的都是数值关键路径，动它就是动精度。
**在"不重构官方 + 精度严格一致"的约束下，优化空间已基本探明。**

---

## 3. 策略质量（第 3 项）

`benchmark/eval_policy.py`，固定 seed=0 / 256 envs，统一协议：

| 模型 | checkpoint | ep_len | 成功率 | err_body_pos | err_anchor_pos | err_joint_pos |
|---|---|---|---|---|---|---|
| 官方 M1 基线**收敛** | `model_30000` | 499.8 | **99.6%** | 0.0237 | 0.1126 | 0.380 |
| 单动作 run | `model_6000` | 486.0 | 95.7% | 0.0289 | 0.1443 | 0.515 |
| **77 动作** | `model_1500` | **8.2** | **0.0%** | 0.1195 | 0.1388 | 1.302 |

### 3.1 77 动作平台期（未解决，需决策）

症状：`time_out` 始终为 0，`ee_body_pos` 终止占绝对主导（~410/1000），
ep_len 稳定在 ~10 步，err_body_pos 在 iter 115 从 1.45 降到 0.096 后
**又涨回 0.130 并走平**。

**已实测排除六类原因**（详见 `reports/eval_protocol_and_plateau_2026-11-04.md`）：

1. 配置不同 → 逐项对比 `MotionCommandCfg` 完全一致
2. reset 即刻终止 → 单动作/77 动作触发率均 **0.0%**
3. 关节噪声过大 → 实测 Q1 配置 **±0.1 rad**（非代码默认 ±0.52）
4. 数据损坏 → 826,584 帧全过骨长/限位校验
5. 采样器退化 → entropy 0.845→0.940 越来越均匀，毫无集中
6. 训练崩溃 → surrogate loss 全程稳定 -0.004~-0.008，无爆炸/NaN

剩下唯一成立的解释：**77 个长动作（每个 101~305 秒，共 ~5.2 小时动作数据）
比单动作难一个量级**。官方单动作 iter 559 即起飞到 236 步，77 动作跑到
2654 步仍在 ~10 步。

**未擅自修改官方配置**（改阈值/采样模式属偏离官方，需用户决策）。
正在跑一个隔离实验（单 LAFAN1 动作）来区分"动作数量"与"LAFAN1 数据"两个变量。

---

## 4. 推理与边缘部署（第 4 项）

`benchmark/inference_benchmark.py`，两 phase 分环境（参考侧有 torch，
对账侧只有 onnxruntime，**故意不带 torch**——真机不装 torch，混环境测出的
不是部署侧真实数字）：

| 模型 | max abs diff | bit-exact | P50 | P99 | 占 20ms 预算 | 峰值 RSS |
|---|---|---|---|---|---|---|
| getUp `model_6000` | 1.43e-06 | 22.65% | 0.046 ms | 0.059 ms | 0.29% | 81.7 MB |
| 77 动作 `model_1000` | **7.15e-07** | 17.73% | 0.035 ms | 0.039 ms | **0.20%** | 81.6 MB |

模型：895 KB / 228,740 参数 / opset 18。部署 venv 整体 0.24 GB。

**判定：可放心部署到真机。** 推理只占控制周期 0.2~0.3%，内存 82 MB，
任何边缘计算单元都跑得动；数值与 torch 参考一致到 ~1e-6。

bit-exact 只有 ~20% 是**预期的**：onnxruntime 的 MatMul/Gemm 与 torch 的
fp32 累加顺序不同，末位有差异。动作量级 ±9，相对误差 ~1.6e-7，
远小于任何控制意义上的影响。判据用 `max abs diff < tol` 而非 `torch.equal`。

**部署约束**：官方 `export_policy_to_onnx()` 用 `dynamic_axes={}`，
`policy.onnx` 是**静态 batch=1**。对真机（单实例）是正确选择，
但该文件不能批量推理。另注意 714 MB 的 `<run>.onnx` 是打包动作参考库
供 sim2sim 用的，**不是**部署产物。

---

## 5. 超高清视频（第 5 项）

已有 3 段：1920×1080 / 30 秒 / 已验证内容非重复（抽帧均值指纹 L1 距离 > 0）。

⚠️ **但这 3 段录于 03:35，来自旧的单动作 run，早于 v2 训练（04:08）启动，
不代表 77 动作模型。** 规格达标但内容过时。

**决策：等 77 动作模型收敛后再录。** 现在补录有两个问题：
① 渲染吃 GPU 会拖慢主训练；② 当前模型 0% 成功率，录出来是机器人摔倒的画面，
不适合"阐述结果"。

---

## 6. 复现入口

```bash
# 吞吐对比
python benchmark/train_benchmark.py --motion-file <npz> --num-envs 4096 ...

# 策略质量评测
python benchmark/eval_policy.py --checkpoint <run_dir> \
    --motion-file <npz> --episodes 200 --seed 0

# 部署对账 + 延迟 + 内存
python benchmark/inference_benchmark.py --phase reference \
    --checkpoint <run_dir> --motion-file <npz>
/root/autodl-tmp/venvs/q1-deploy/bin/python benchmark/inference_benchmark.py \
    --phase onnx --reference <ref.npz>
```
