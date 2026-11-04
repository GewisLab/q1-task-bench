# 设计决策记录

> 记录**当前方案为什么是这样**（架构、版本、对齐依据）。
> 调参迭代过程不在此记录。

## 1. 路线：CPU 仿真 + NPU 训练

- 依据：mjlab 依赖 mujoco_warp，Warp 无 NPU 后端；原生 MuJoCo（C 库）在
  40 核配额下的多进程吞吐实测为 257k 物理步/s，是 warp CPU 后端的 49 倍。
- 华为官方具身智能配方（CANN `cann-recipes-embodied-ai` 的 LQC 样例）采用
  同样的"CPU C 库 MuJoCo + torch_npu 训练"形态，属于已验证架构。
- 端侧部署链路（启元 ROS2 SDK、真机）完全不变。

## 2. 环境实现：原生 MuJoCo，公式 1:1 移植 mjlab

已对齐项（依据官方 `tasks/tracking/mdp` 源码）：

| 项 | 官方实现 | 本实现 |
|---|---|---|
| 执行器 | MJCF 力矩电机外包位置伺服 | 同（kp/kd/effort/armature 四组） |
| 默认关节角 | `HOME_KEYFRAME` | 同（MJCF 无 keyframe） |
| 奖励/观测 body 子集 | 14 个（`motion_cmd.body_names`） | 同 |
| 相对帧 | 跟随机器人的 yaw 对齐重锚定 | 同 |
| `motion_anchor_ori_b` | 参考 anchor 系重力（3 维） | 同 |
| actor 观测 | 119 维 | 同 |
| 物理参数 | timestep 0.002 / decimation 10 / implicitfast / newton | 同 |

对标方法见 `docs/PARITY_REPORT.md`。

## 3. PPO 超参与官方配置对齐

网络 512-256-128 ELU；经验 obs 归一化；init_std=1.0；epochs 5 / minibatches 4；
lr 1e-3 + adaptive(desired_kl=0.01)；gamma 0.99 / lam 0.95；clip 0.2；
clipped value loss；entropy_coef 0.005；max_grad_norm 1.0；steps_per_env 24。

额外安全项（工程性，不改变算法目标）：动作限幅 ±5、单步奖励限幅 ±50、
KL 早停、best checkpoint、`--resume`。

> checkpoint 必须同时保存 obs 归一化统计量（mean/var/count），否则离线评估
> 无法正确复现策略输入。

## 4. 版本组合（实测可用）

见 `docs/VERSION_MATRIX.md`。关键约束：

- torch 必须 2.7.1（torch_npu 2.7.1.post10 绑定）
- tensordict 0.9.1 / torchvision 0.22.1（新版会把 torch 顶到 2.15）
- wandb 0.17.9（rsl_rl 5.0.1 使用 `Settings(start_method=...)`）
- onnx 1.18.0 + protobuf 5.29.6 + tensorboard 2.20.0（版本联动）
- mujoco 3.7.0 + mujoco-warp 3.7.0.1 + warp-lang 1.12.1（代码生成兼容）
- triton-ascend 3.2.1 的 cp312 wheel 需从 gitcode release 附件安装

## 5. 仓库组织

- `GewisLab/primebot-ascend`：统一入口（本仓库）
- fork：`mjlab`、`primebot_rl_mjlab`、`GMR`，与上游 HEAD 一致，用于回馈 PR
- 上游资产（Q1 MJCF/motion）无 LICENSE，只引用不分发，路径由 `Q1_XML` /
  `Q1_MOTION` 指定

## 6. 对外原则

- PR / issue **必须在整条链路验证完成后**提交
- 公开文档只呈现最终版本与可复现配置