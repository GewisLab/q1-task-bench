# 机器级运维脚本（Ascend 910B 训练机）

这些脚本是**这台机器的运维胶水**：路径硬编码为 `/workspace/q1-ascend`，
不是跨机器可移植的库代码。仓库里的副本是权威版本，部署到机器上：

```bash
cp /workspace/q1-ascend/gewislab/q1-task-bench/scripts/* \
   /workspace/q1-ascend/scripts/
```

## 守护（目标：1 小时一次巡检 + 崩溃自愈）

| 脚本 | 作用 |
|---|---|
| `hourly_guardian.sh` | 每小时巡检：训练/重定向掉了就拉起来，磁盘 ≥90% 清旧 checkpoint |
| `train_guardian.sh` | 训练崩溃自动用最新 checkpoint 续训；按 `cfg.hidden` 过滤，不兼容就从头训 |
| `auto_render_on_finish.sh` | 等训练跑满目标迭代，自动录一批还原 MP4（无人值守交付） |

## 数据流水线（AMASS → 动作库）

| 脚本 | 作用 |
|---|---|
| `download_amass.sh` | 下 AMASS 开放子集（只取全身/运动类数据集） |
| `retarget_amass_parallel.sh` | AMASS npz → GMR IK → Q1 pkl，40 并行，带帧率下采样 |
| `convert_amass_to_mjlab.sh` | AMASS pkl → GMR npz → mjlab npz |
| `convert_gmr_to_mjlab.sh` | LAFAN1 同链路 |
| `build_full_library_and_train.sh` | 四段一把梭：转换 → 合并 → 建库 → 起训练（幂等） |
| `fix_amass_naming_v2.py` | 旧命名 `<DATASET>__<stem>` 撞名的产物搬家成带 subject |
| `smpl_pkl_to_npz.py` | SMPL 官方 .pkl → .npz（受限反序列化，见文件注释） |

## 环境与基准

| 脚本 | 作用 |
|---|---|
| `install_gmr_env.sh` | 隔离 venv 装 GMR 依赖（不碰锁死的 NPU 环境） |
| `profile_env_step.py` | 拆解 env.step 的时间分布，决定算子该写在哪 |
| `bench_reward_batched.py` | per-env vs 批量 reward 的加速比与数值一致性 |
| `smoke_library.py` | 多进程 VecEnv + 动作库冒烟 |
| `supermimic_q1_smoke.sh` | SuperMimic Q1 训练循环冒烟 |

## 已知踩过的坑（都在各自文件的注释里）

- `while read` 循环里的 python 会吃 stdin，把索引文件读掉几行 → 加 `< /dev/null`
- `reset_all()` 会重采样动作，冲掉指定的 motion index → 用 `_reset_one(0, mid=...)`
- 追加写的日志里旧 `[DONE]` 会让下游误判训练完成 → 启动时截断 + 解析迭代数
- `Q1_XML` 用 export 会漏进训练进程（建库器和环境要的不是同一个 XML）
- `np.load(mmap_mode="r")` 对 .npz 不生效，动作库必须落成 .npy 目录
