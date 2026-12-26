# NPU Loop 场景与异常清单

验收基准：启元官方 `QyroTech/qyro_rl_mjlab@c03c9c7`、GPU 黄金日志 `reports/gpu_precision_replay_2026-12-24`、checkpoint SHA256 `d8fed6cc44468349ec3b6fdc70fb65f2c379361fd8882693bc94e448b0db02de`。当前闭环范围先使用 20/100/500 控制步。

## 常规工况

| 编号 | 场景 | 输入条件 | 预期行为 | 判定标准 |
|---|---|---|---|---|
| S01 | policy 单步 | batch 1/2/63/64/129，GPU 黄金 obs | NPU actor/critic/action 与 GPU 一致 | `atol=1e-5, rtol=1e-2`，零失败元素 |
| S02 | PPO 单次更新 | 黄金 obs/actions/old_logp/advantages/returns/old_values | loss、梯度、参数与 GPU 黄金一致 | 逐元素 `atol=1e-5, rtol=1e-2` |
| S03 | ONNX 导出与推理 | 正式 checkpoint，黄金 onnx_input | 导出结构不变，NPU/CPU provider 输出一致 | 逐元素黄金门禁；禁止把 CPU provider 当 NPU 通过 |
| S04 | reset 算子/观测 | `reset_native_mujoco.npz` 与官方 dynamic reset | qpos/qvel/obs 与 native 一致；reward/done 不属于官方 reset API，在首步验证 | qpos/qvel/obs 逐元素黄金门禁 |
| S05 | 非 reset 刚体算子 | 4 seed × 3 mode × 9 帧，共 108 状态 | FK/RNEA/Mass/Jacobian 与 native 一致 | `atol=1e-5, rtol=1e-2`，零失败元素 |
| S06 | 无接触混合步 | 同初值同动作，20/100/500 步 | qpos/qvel/qacc 与 FP64 oracle/native 一致 | qpos/qvel `atol=1e-5,rtol=1e-3`；qacc `atol=5e-4,rtol=1e-4`；全部步无超差 |
| S07 | 官方全接触闭环 | 同初值同动作，20/100/500 步 | qpos/qvel/qacc/obs/reward/done 与官方 native 一致 | 黄金逐元素门禁；当前未实现，不得跳过 |
| S08 | 官方吞吐基准 | 4096 env，预热 50，测量 200 步 | 复现官方 `measure_throughput.py` 口径 | 报告 env-steps/s、physics-steps/s、overhead；不编造 SLA |
| S09 | 长时稳定 | 20/100/500 连续无 reset 轨迹 | 无 NaN/Inf、无限位错配、无静默回退 | 全步门禁；1000 步暂不作为本轮放行条件 |

## 边界与异常工况

| 编号 | 场景 | 输入条件 | 预期行为 | 判定标准 |
|---|---|---|---|---|
| E01 | 关节限位边界 | 限位内/边界/越界，单限位/多限位 | 激活行、aref、QP 力与官方一致 | 行集合一致，KKT<1e-8，无静默裁剪 |
| E02 | 执行器饱和 | 大力矩目标、正反向饱和 | 力截断正确，饱和时隐式阻尼导数为 0 | 与官方 `qfrc_actuator/qfrc_passive` 对齐 |
| E03 | 执行器延迟 | delay 0/10，非均匀 group lag | 延迟历史与官方一致 | 同 seed 动作输入逐元素一致 |
| E04 | 自碰撞 | pelvis 子树接触力 >10N | 接触计数/奖励/终止与官方一致 | contact 数量、geom 对、force 对齐 |
| E05 | CCD 穿透 | 高速脚底穿透地面 | CCD 迭代与官方一致 | 穿透深度、接触点、求解迭代对齐 |
| E06 | NaN/Inf 输入 | qpos/qvel/action/target/obs 含 NaN/Inf | 明确失败并回滚，不继续污染状态 | 异常类型可复现，状态不变 |
| E07 | 动态 batch | N=1/2/3/63/64/129/2304 | 形状、性能、精度稳定 | 无隐式 squeeze/broadcast，逐 batch 门禁 |
| E08 | timeout/auto-reset | episode 到期、NaN、姿态/末端越界 | timeout 与 failure 分离，reset 正确 | done/time_outs/reset obs 与官方一致 |
| E09 | 梯度激增 | 大 loss、Inf/NaN gradient | 明确失败，不静默跳过 optimizer step | 梯度有限性与参数更新可审计 |
| E10 | CPU fallback 注入 | 禁用 Triton/NPU 算子 | 显式 `BLOCKED` 或契约冲突回退 | 不允许隐式 CPU fallback 后仍报 NPU PASS |
| E11 | host sync 注入 | 热循环出现 `.cpu()/.item()/numpy()` | 显式官方 policy↔CPU sim 边界允许但必须计量；隐藏/未计量同步阻断 | `allow_explicit_official_policy_cpu_sim_boundary=true` 且 `forbid_unmeasured_host_sync=true` |
| E12 | 模型/配置漂移 | XML、checkpoint、选项哈希变化 | 拒绝混用黄金基线 | 指纹不一致即 FAIL |

## 非本轮门禁但需记录

- 传感器丢帧、时间戳抖动、外部推力：官方 Q1 tracking 主链路未定义，不冒称官方特性；如后续加入，需另立契约。
- p99/p999/jitter/4ms/6ms/4096MB：官方未定义 SLA，本轮不启用。
- 910C/950：未实跑，标记 `uncertified`。
