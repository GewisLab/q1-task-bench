# 贡献计划（对外回馈）

> 原则：**整条链路验证完成后才提交**，不提前轰炸上游 issue/PR。
> 以下每一项都标注了"验证状态"，只有 ✅ 的才允许提交。

## 一、可以回馈上游的（按验证状态排序）

### 1. GMR 设备抽象（✅ 已验证，待提交）

- 内容：`resolve_device()`（`GMR_DEVICE` 环境变量 > cuda > npu > cpu）+ 4 个脚本去硬编码
- 验证：本机 910B 上解析到 `npu:0`；FK 张量运算正常
- 形态：PR 到 `PrimebotTech/GMR`（MIT，改动 <100 行）
- 注意：此前曾提前提交 PR #1，已按要求关闭；重新提交时附完整验证日志

### 2. 已提交的对外 issue（均为建设性、带证据）

| 仓库 | issue | 内容 |
|---|---|---|
| primebot_rl_mjlab | #1 | Ascend NPU 训练后端支持提案（910B 实测 + 最小改动） |
| q1-sdk | #3 | 跟进论坛反馈：关节限位表与 URDF/MJCF 逐关节比对（官方邀请提交） |
| SuperMimic | #1 | 复现所需 q1_v2 资产/动作库获取途径与 v3 支持计划 |

### 3. record_audio 通道映射（⏳ 需先做补丁）

- 官方在论坛已确认并承诺下版本修复
- 形态：若有可用补丁，提 PR；否则不重复 issue

### 4. primebot_rl_mjlab 设备抽象 PR（⏳ 待上游回应）

- 我们的 `train.py` 改动（PRIMEBOT_DEVICE + sim/policy 设备分离 + select_gpus NPU fallback）
- 验证状态：M2 形态已在 910B 上跑通 30 iters；需在完整验证后整理成干净 PR

## 二、不回馈、但作为独立成果的

### 6. 原生 MuJoCo + NPU 训练栈（`src/q1_ascend/`）

- 原因：mjlab 官方定位是 mujoco_warp（NVIDIA），接受"非 warp 后端"的概率低；
  这个栈的价值在于**证明昇腾可训练**，作为我们自己的项目维护更合适
- 形态：`GewisLab/primebot-ascend` 仓库主体，或后续拆分为独立仓库
- 亮点：49× 于 warp CPU 的吞吐、与官方公式逐项对齐、完整日志

### 7. 昇腾适配文档与踩坑集

- 版本矩阵（torch_npu/tensordict/wandb/mujoco/warp 的精确组合）
- 依赖版本联动经验（triton-ascend wheel 来源、torch 版本约束）
- 这些是社区普遍会踩的坑，适合发文章/推文，也可回馈昇腾社区

## 三、复现与验收材料（提交时附）

- `docs/PARITY_REPORT.md`：与官方实现 step10 奖励差 3.5%
- `docs/TRAINING_LOG.md`：正式训练的命令与结果
- `docs/TRAINING_RESULTS.md`：最终训练曲线与评估指标
- `logs/training/<run>/`：train.csv、tensorboard events、args.yaml、曲线 SVG

## 四、时间线

| 阶段 | 内容 | 状态 |
|---|---|---|
| 现在 | 完成正式训练 + 评估 | 进行中 |
| +1 | 整理 GMR PR（带验证日志）重新提交 | 待 |
| +1 | 提交 License issue | 待 |
| +2 | 关节限位 issue + 对照表 | 待 |
| +2 | primebot_rl_mjlab 设备抽象 PR | 待 |
| +3 | 推文/技术文章（昇腾训练栈、踩坑集） | 待 |