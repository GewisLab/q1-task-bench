# 多动作模型：当前状态与下一步

> 2026-11-12 ｜ 机器：Ascend 910B ×2 + 40 核 CPU 配额
> 目标：完成多动作跟踪模型训练，能高清录制还原 MP4

## 0. 一句话

动作库已从 1 个动作扩到 **2088 段（LAFAN1）+ 8108 个 AMASS 源动作**（重定向中），
多动作训练链路全通，第一轮 6000 迭代已跑完，MP4 高清录制已交付。
当前在等 AMASS 重定向收尾，随后建全库并起 30000 迭代正式训练。

## 1. 已完成

### 1.1 数据

| 来源 | 规模 | 状态 |
|---|---|---|
| LAFAN1 | 77 个 BVH / 29 类动作 | ✅ 重定向完成，切成 2088 段 |
| AMASS | 8108 个 npz / 13 个数据集 | 🔄 重定向中（约 49 个/分钟） |

AMASS 取的是 `realdream-ai/AMASS`（开放访问），只取全身/运动类数据集
（KIT / BMLmovi / BioMotionLab_NTroje / CMU / EKUT / Transitions / DanceDB /
SFU / TotalCapture / HumanEva / Eyes_Japan / ACCAD / MPI_HDM05 / SOMA），
跳过手部主导的 GRAB / TCD_handMocap / BMLhandball / HUMAN4D。

数据落在 `/workspace/q1-ascend/data/`：`lafan1/`（原始 BVH）、`amass/raw/`
（原始 npz）、`q1_motions/{gmr_raw,amass_pkl,mjlab,amass_mjlab}/`（各级产物）。

### 1.2 第一轮训练（LAFAN1 2088 段，已完成）

```
6000 迭代 / 2304 env / 64 worker / 2.3s per iter
ep_ret  11.7 → 90.1（峰值 184）
ep_len  12.2 → 65.4（峰值 127）
KL 0.0139（目标 0.01）   collect 2.27s / learn 0.11s
```

对比单动作基线（v15，3000 iter 才到 ep_len 45），这轮 727 iter 就到 55-78。
曲线到尾段仍在涨，未收敛完——所以下一步是更大库 + 更多迭代。

### 1.3 多动作环境

`ascend/src/q1_ascend/envs/` 下：

- `motion_library.py` —— 动作库读取层。**落盘成 .npy 目录而非 .npz**：
  `np.load(mmap_mode="r")` 对 npz 不生效（zip 归档每次切片都重新解压），
  实测占 73% step 时间；改 .npy 后库里开销降到约 4%
- `tracking_env.py` —— 两级采样（先按失败率采动作，再在动作内按失败 bin
  采起始帧），对齐官方 MotionCommand
- 库里 26 个 body 全存不子集化：参考数组与单文件路径同构，
  直接用模型 body 下标索引，零索引重映射风险

### 1.4 算子：实测结论

用户问"算子没有可以自己写，triton 或者tilelang 无所谓"。先把账算清再动手：

| 方案 | 实测 | 结论 |
|---|---|---|
| triton 奖励算子（NPU） | 数值对（1.49e-06），N=2304 时 **0.65x** | 比 CPU numpy 慢，瓶颈是 H2D/D2H 不是 kernel |
| 批量 numpy reward | **21x**（36 env）/ 46x（144）/ 67x（2304），数值零偏差 | 真正有效 |
| 全改 batch 的总收益 | reward 只占 step 的 2ms / 34.5ms | 再快 5.6%，不值得为它重构已过 parity 的环境循环 |

**这个负载的瓶颈是 MuJoCo 物理（43%）+ Python 循环（24%）**，NPU 算子帮不上。
NPU 侧 learn 只占 4.6%。SuperMimic 的世界模型/BPTT 和后续 VLA 才是
NPU 算子真正的战场。

已做的 env 优化（`scripts/profile_env_step.py` 可复现）：
37.57ms → 34.34ms（-8.6%），行为完全不变（reward 逐项一致）。

### 1.5 高清 MP4 录制 ✅

`ascend/scripts/render_policy.py`：左策略（钢蓝）/ 右参考（橙）同机位分屏，
HUD 显示 step / 关节 RMSE / 根位置误差，0.5m 地面网格，libx264 + yuv420p。

```bash
MUJOCO_GL=osmesa python3 scripts/render_policy.py \
    --ckpt logs/training/<run>/model_best.pt \
    --motion data/q1_motions/mjlab/walk1_subject1.npz \
    --out videos/walk1.mp4 --fps 25 --panel 960x540
# 多动作库随机抽一个：--motion-library <库> [--motion-index N]
# 机位：--camera side|front|top|iso
```

三个环境坑（本机特有，已写进注释）：
1. Q1 的 MJCF 没有 plane/light/visual 段，Renderer 直接出来一片黑
   → 手工补两盏平行光 + 每帧重建地面网格
2. `update_scene` 每帧重置 scene，init 时建的网格会被冲掉 → 必须每帧重加
3. 71 个 geom 只有 1 个带 matid，主色必须写 `geom_rgba`
   （改 `mat_rgba` 对 70/71 个 geom 无效）
4. 离屏 framebuffer 默认 640x480，>640 直接报错 → 抬到目标尺寸 1.5 倍

渲染后端：本机没有 EGL/GLX，**OSMesa 能用**（`dnf install mesa-libOSMesa`）。

### 1.6 SuperMimic 已在 Q1 上跑通

官方 `HybridRobotics/supermimic` 的三段循环里，只有①数据采集走 mjlab 物理，
②世界模型拟合和③BPTT 是纯 torch，可直接上 NPU。已产出
world_model.pt / actor.pt / critic.pt。细节见 `supermimic/` 目录与
commit b19e83d。

## 2. 下一步（按依赖顺序）

1. **AMASS 重定向收尾**（约 80 分钟，`scripts/retarget_amass_parallel.sh`，
   40 并行。之前 16 并行只用 16 核，40 核里空了 24 核，提到 40 后
   吞吐 9 → 49 个/分钟）
2. **建全库并起训练**：`bash scripts/build_full_library_and_train.sh`
   （幂等，四段：AMASS→mjlab npz → 合并 LAFAN1 → 建库 → guardian 起训练）
3. **正式训练 30000 迭代**：`scripts/train_guardian.sh` 守护，崩溃自动续训
4. 训练出模型后用 `render_policy.py` 录一批动作的还原视频

## 3. 守护

`scripts/hourly_guardian.sh` 每小时查一次：训练/重定向掉了就拉起来，
磁盘 ≥90% 清旧 checkpoint。状态落 `logs/guardian_hourly.status`。

## 4. 已知偏离

- SuperMimic 采样模式用 `adaptive`（默认的 `return`/`external` PrimebotTech
  的 MotionCommand 不支持）
- torch 2.7.1 无 `optim.Muon`，SuperMimic 隐藏层退 AdamW
- SuperMimic 物理仍是 mjlab 的 warp CPU 后端（8 环境 168ms/步），
  我们的原生 MuJoCo 同规模快约 20 倍，换过去是下一个优化点
