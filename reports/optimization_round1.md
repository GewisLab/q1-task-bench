# Q1 训练栈优化报告（第 1 轮）

> 实测时间：2026-11-04 凌晨 ｜ 机器：AutoDL RTX 4080 SUPER 32G，GPU 无争用
> 目标：在**不改变任何数值结果**的前提下缩短训练迭代时间（用户要求精度与官方严格一致）
> 结论：**迭代时间 -26.3%**（4096 envs 生产档，3 次重复取中位数）

## 1. 基准（官方栈，未打补丁）

| 指标 | 值 |
|---|---|
| 配置 | 4096 envs × 24 steps/env，seed 42，官方 `q1_getUp.npz` |
| stack | primebot_rl_mjlab `58b0036`（= 上游 `2153a6c` + 本地 NPU 提交） |
| 迭代耗时（中位，3 次） | **3.270 s** |
| 墙钟（中位，12 迭代） | 58.41 s |
| 进程显存 | 11.35 GiB（torch 分配器仅 0.67 GiB，其余是 MuJoCo Warp 内存池） |
| 启动开销 | 16.5 s |

> 注意：迭代耗时**随训练进度变化**——早期（随机策略，乱扑、接触多）约 4.4 s，
> 收敛后（动作平滑、接触少）约 2.3 s。对比必须同 iteration 数、同 seed。

## 2. 优化内容

`CircularBuffer` 每次 `append()` / `__getitem__()` 各做一次强制 GPU→CPU 同步：

```python
# append()
if torch.any(is_first_push): ...      # 同步点 1

# __getitem__()
if torch.all(valid == 0):             # 同步点 2
    return self._buffer[self._pointer]
```

Q1 的 4 个执行器全是 `DelayedActuatorCfg`（走 custom actuator 分支，各自一套
delay buffer），而 `scene.write_data_to_sim()` 每个 decimation 子步都被调用
（约 11 次/env step）——于是每次迭代付 **约 2100 次同步**。

改法（`patches/mjlab-circular-buffer-no-sync.patch`，只改一个文件 4 个 hunk）：

1. `append()`：用 Python 侧标志 `_maybe_first_push` 代替 `torch.any()`。
   `reset()` 会把 `_num_pushes` 对应位置 0（需要 backfill），由它置位标志；
   无待处理 reset 时标志为 False，直接跳过——此时 `torch.any()` 本来也恒为 False。
2. `__getitem__()`：去掉 `torch.all(valid == 0)` 捷径。全 0 时
   `idx = (pointer - 0) % max_len = pointer`，gather 取到同样的值；
   而 lag 在 [0,10] 均匀取、4096 envs 时全 0 概率约 (1/11)^4096 ≈ 0。

## 3. 等价性证据

**本栈不是逐位可复现的**（对照实验：官方栈跑两次、同 seed，reward 序列在
iteration 0 就分歧，最大差 0.44；根因是 GPU 物理接触求解的并行归约）。
所以「全训练 reward 轨迹逐位一致」**不能**作为判据。有效判据是：

| 证据 | 结果 |
|---|---|
| 补丁写入 sim 的 ctrl 快照逐位对比（30 个） | ✅ 全部 `torch.equal` |
| 含中途 reset 的 30 个快照 | ✅ 全部 `torch.equal` |
| 补丁是否改变数值计算 | 否（只移除宿主侧同步） |
| 补丁是否改变 RNG 消耗 | 否（`_update_lags`/`_sample_lags` 未改，调用次数不变） |

## 4. 实测提速

| 实验 | 官方 | fork | 提速 |
|---|---|---|---|
| 4096 envs，单动作，12 迭代 ×3 次取中位 | 3.270 s/iter | 2.410 s/iter | **+26.3%** |
| 2048 envs，77 动作合并库，12 迭代 ×2 次取中位 | 2.245 s/iter | 1.965 s/iter | **+12.5%** |

第二个实验同时验证了 **M2→M3 桥梁**：826,584 帧 / 1.1 GB 的合并动作库可以正常
加载并训练（MotionLoader 扩展到 826,824 帧）。

## 5. 打完补丁后的新热点（下一轮候选）

fork 上的循环拆解：

| 段 | 占比 | 每次 |
|---|---|---|
| 终止判定 | 36.6% | 48.74 ms |
| `scene.write_data_to_sim` | 14.6% | **1.77 ms**（原 3.58 ms） |
| PPO.update | 8.6% | 273 ms |
| 物理 step | 0.4% | 0.06 ms |

但终止判定的 48.74 ms **不是它自己的工作**——单独测 5 个终止项整轮只要 1.195 ms
（nan_term 0.341 ms，sensordata 仅 (4096,64)）。那是 CPU 在此阻塞等待前面排队的
物理步，说明打完补丁后循环已接近 **GPU-bound**。继续抠 Python 开销收益有限。

**已评估但主动放弃的候选**：调小 `njmax` / `contact_sensor_maxmatch`（现为 500）。
这能减少物理计算的 GPU 工作量，但属于**高风险静默数值改变**——只要任一环境在
任一步触达上界，物理结果就变且不报错；要证明「永不触达」需覆盖整个训练过程，
无法廉价证明。与「精度必须与官方严格一致」冲突，暂不做。

## 6. 复现命令

```bash
# 等价性（补丁写入 sim 的输入逐位相同）
python benchmark/verify_delay_sync_removal.py \
  --motion-file <q1_getUp.npz> --num-envs 512 --iters 200 --with-reset

# 提速对比（中位数，可加 --control 量噪声底线）
python benchmark/compare_fork_vs_official.py \
  --num-envs 4096 --iters 12 --repeat 3 --motion-file <q1_getUp.npz>

# 循环拆解
python benchmark/profile_train.py --num-envs 4096 --max-iterations 12 --deep \
  --motion-file <q1_getUp.npz>
```
