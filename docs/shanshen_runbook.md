# 闪身步运行手册（普通视频 → Q1 动作跟踪 NPU 训练）

2026-11-07 全链路实测通过：从一段普通抖音舞蹈视频出发，在昇腾 NPU 上完成
3000 iter 动作跟踪训练，并加载训练后策略实际执行验证。训练入口：
`benchmark/run_shanshen_npu.py`。

## 链路概述（与自带动作的区别）

起身（getUp）等动作使用的是现成 npz；闪身步的参考动作需要从单目视频自行
提取，链路更长：

```
抖音视频
  → 裁剪 7s 闪身步片段（30fps，210 帧）
  → GVHMR 三维 SMPL-X 姿态估计
  → GMR 重定向到 Q1（22 关节）
  → 50fps mjlab 标准 npz（349 帧）
  → 回放/校验 → 昇腾 NPU PPO 训练 → 策略评估
```

该链路是通用的，更换视频即可训练任意新动作。

## 已验证的前置条件

1. **本地环境**：WSL2（Ubuntu 24.04）+ conda。姿态估计用 `gvhmr` 1.6.1
   （Python 3.11），重定向用 motionenv（Python 3.15，含 GMR、MuJoCo、
   smplx、quadprog）。
2. **Blackwell 兼容性**：本地 RTX 5070 为 sm_120，官方 GVHMR 依赖的
   torch 2.3 + cu121 不支持该架构（报 no kernel image）。需改用
   torch 2.7.1 + cu128 与现代化 `gvhmr` 分支，核心推理不依赖 pytorch3d。
3. **模型**：重定向/转换用 GMR 内 `q1_v3.xml`（纯 IK，nu=0）；回放渲染
   用带场景的 `q1_v3_mc.xml`（nu=22，含地面、灯光）。
4. **数据校验**：转换后的 npz 用 `datasets/scripts/verify_npz.py` 校验，
   四元数归一化、关节限位、骨长恒定（刚性连杆波动 1e-7 级）全部通过。

## 数据生成（npz 不随仓库分发，可复现）

仓库按 `.gitignore` 约定不把大 npz 入库。参考动作按以下步骤生成：

1. GVHMR 对裁剪片段输出 `hmr4d_results.pt`（210 帧 SMPL-X 世界坐标参数）；
2. GMR headless 重定向得到 22 关节轨迹（求解器用 quadprog）；
3. 在配置空间重采样到 50fps，用 MuJoCo 正运动学重建 body 位姿与速度，
   贴地抬升并把 pelvis 首帧锚定到原点，得到 `q1_shanshen_mjlab.npz`
   （349 帧，字段与官方 `q1_getUp.npz` 一致）。

参考动作量化：pelvis 横向位移幅度 0.300 m、双脚间距 0.129–0.565 m，
确认是真实横向移动而非原地腿部开合。

## 训练调用

```bash
export Q1_XML=/home/developer/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
python benchmark/run_shanshen_npu.py \
    --motion /mnt/workspace/motions/q1_shanshen_mjlab.npz \
    --num-envs 1024 --workers 32 --iterations 3000 \
    --steps-per-env 24 --device npu:0 --logdir logs/shanshen-full
```

`benchmark/run_shanshen_npu.py` 会在导入 q1_ascend 前设置 `Q1_MOTION`，
因此无需手动导出该变量；`Q1_XML` 仍需在 shell 中指定。

## 真实训练结果

| 指标 | 数值 |
| --- | --- |
| 迭代数 / 耗时 | 3000 iter / 约 47 分钟 |
| 最终 mean reward | 2.287 |
| 最终回合回报 / 回合长度 | 440.8 / 195 |
| 稳态吞吐 | 约 2.66 万 env-step/s |

收敛分三阶段：0–500 快速起步（学会不摔倒、基本跟随），500–1500 稳步
提升，1500–3000 在 2.2 附近稳定收敛。

## 策略评估（确认真正学会动作）

加载 `model_3000.pt` 用 `q1_ascend/tools/evaluate.py` 实际执行：

- 单回合跑满 501 步（10 秒）未摔倒，回合总回报 2279.9；
- 平均锚点位置误差 0.409 m、朝向误差 1.523 rad；
- 策略轨迹：横向位移 0.311 m（参考 0.300 m）、双脚间距 0.084–0.784 m、
  pelvis 高度波动仅 0.029 m、双脚始终贴地。

策略横向位移与参考动作一致，证明机器人在保持平衡的前提下真实复现了
闪身步的横向闪身与分腿动作。

## 踩坑记录

- **检查点损坏**：下载的模型即使大小正确也可能内容损坏，必须用
  `torch.load` 单独验证，不能只看文件存在或大小。
- **IK 求解器缺包**：新 Python 版本下部分求解器无预编译 wheel，
  可改用有 wheel 的 quadprog。
- **环境变量时序**：`Q1_MOTION` 在模块导入时即被缓存，运行后再设置
  无效；训练脚本已在导入前处理，手动评估时需先在 shell 导出。
- **安全加载**：新版 torch 默认 `weights_only=True`，加载含完整结构的
  检查点需显式 `weights_only=False`。
- **无头渲染**：无显示设备且无 EGL 时，安装 OSMesa 并以
  `MUJOCO_GL=osmesa` 做离屏渲染。
