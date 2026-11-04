# 值得发推文的内容清单（持续更新）

## 现在就能发的（全部本机实测，有数据背书）

1. **"PPO 训练栈在昇腾上已经能跑了"**
   实测：torch_npu 2.7.1 + CANN 9.1.0-beta.3，matmul/autograd、gather/scatter、
   autocast fp16、PPO-clip loss 反传、双 910B HCCL all_reduce 全部通过。
   附一张 npu-smi 截图 + loss 反传 grad 非零的终端输出。

2. **"triton-ascend 自写 kernel 跑通"**
   30 行 vec_add kernel 编译到 910B，误差 0。triton 生态进 NPU 的实锤，
   国内做 RL/科学计算的团队会关心。

3. **"启元 Q1 训练链路上昇腾：路线图公开"**
   原生 MuJoCo 多进程（40 核配额）扛物理 + 2×910B 扛策略，真机部署不动。
   配 docs/ADAPTATION_PLAN.md 的架构图。@启元机器人 @昇腾社区

4. **"mujoco-warp 的 pin 解密"**
   mjlab fork 的 git rev 锁定其实是官方 3.7.0.1 release —— 排障过程本身就是
   好内容（git 考古 + uv.lock 解读）。

5. **GMR 设备抽象 PR**（提交后发）
   "给 GMR 提了个 PR：去掉硬编码 cuda:0，一条环境变量切换 cuda/npu/cpu。
   这是启元生态第一个 NPU 适配 PR。"（需要先实际提交）

## 与官方路线一致性的素材

6. **华为官方具身智能配方同构**：CANN `cann-recipes-embodied-ai` 的 LQC 样例
   采用"CPU C 库 MuJoCo + torch_npu 训练"，与我们实测选择一致。
7. AMD 在 MI300X 上的公开实测同样选择 CPU 物理 + 加速卡训练。

## 待发布

8. 原生仿真吞吐实测（对比 warp CPU 后端）
9. Q1 tracking 在 NPU 上训练的完整曲线与评估指标

## 发推节奏建议

- 1/2/3 可打包成一个"昇腾具身智能训练栈验证"系列，隔天发；
- 5 跟 PR 链接同发，@ 启元官方求 review；
- 8 是最终爆款候选，攒够数据再发。

## 补充：启元官方侧热点（2026-10-30 调研）

- 第 5000 台个人机器人下线（10-25，发售一个月内）
- 1024 Developer Playground 上海站：40 余名开发者真机产出 300+ Skill
- **AtomGit × 启元具身智能原创内容征文**（送真机，2026-12-31 截止）——
  我们的适配系列可以直接参赛
- 官方开源节奏密集：10-26~29 连续上新 6 个仓库，q1-sdk 是 G-Star 项目
- AtomGit 站内有 CANN 算力卡时兑换入口 —— "无 GPU 团队做具身智能"叙事的佐证

## 引流钩子建议

每条推文挂 primebot-ascend 仓库链接；征文投稿与推文共用一套素材；
第一个 PR 合入后单独发一条"启元生态第一个 NPU 适配 PR"。
