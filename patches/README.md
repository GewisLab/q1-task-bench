# mjlab 优化补丁：去掉 CircularBuffer 的两次强制同步

**状态：已验证数值等价，尚未应用到 mjlab 工作区（见文末「为什么还没 apply」）。**

## 问题

`CircularBuffer` 每次 `append()` / `__getitem__` 都做一次强制 GPU→CPU 同步：

```python
# append()
is_first_push = self._num_pushes == 0
if torch.any(is_first_push):        # ← 同步点 1：0 维 CUDA 张量取布尔值
    ...

# __getitem__()
if torch.all(valid == 0):           # ← 同步点 2：同理
    return self._buffer[self._pointer]
```

Q1 的 4 个执行器全是 `DelayedActuatorCfg`，走 custom actuator 分支，
每个都有自己的一套 delay buffer，于是每次 `scene.write_data_to_sim()`
要付 **8 次同步**。而 `write_data_to_sim()` 在每个 decimation 子步都被调用
（decimation=10，外加 1 次），每个 env step 约 11 次。

## 实测影响

逐级计时（512 envs，robot entity，CPU 绑定）：

| 层级 | 耗时 |
|---|---|
| `scene.write_data_to_sim()` | 3.583 ms |
| └ 4 个 custom actuator 循环 | 3.754 ms |
| &nbsp;&nbsp;&nbsp;&nbsp;└ 单个 `DelayedActuator.compute()` | 0.787 ms |

而 `BuiltinPositionActuator.compute()` 只是 `return cmd.position_target`，
所以那 0.787 ms 全在 delay buffer 里。按调用频率算：
3.15 ms × 11 次/env step × 24 步 ≈ **每迭代 830 ms，占 3.179 s/迭代的 26%**。

## 改法

1. `append()`：用 Python 侧标志 `_maybe_first_push` 代替 `torch.any()`。
   `reset()` 会把 `_num_pushes` 对应位置 0（需要 backfill），由它置位该标志；
   无待处理 reset 时标志为 False，直接跳过检查——此时 `torch.any()` 本来也恒为
   False，结果完全相同。
2. `__getitem__()`：去掉 `torch.all(valid == 0)` 捷径。全 0 时
   `idx = (pointer - 0) % max_len = pointer`，下面的 gather 取到的是同样的值，
   两条路径等价；而 lag 在 [0,10] 上均匀取、512 个 env 时全 0 概率约
   (1/11)^512 ≈ 0，该分支几乎不命中却每次都付同步代价。
3. `__init__` / `reset()`：维护该标志。

## 验证

`benchmark/verify_delay_sync_removal.py`（monkey-patch，不碰安装）：

```
原版   write_data_to_sim: 墙钟 3.583 ms / CPU 3.585 ms
优化版 write_data_to_sim: 墙钟 1.450 ms / CPU 1.451 ms   (-59.5%)

数值等价性（逐位 torch.equal）：
  [OK] 30 个 ctrl 快照全部逐位相同
  [OK] 带中途 reset 的 30 个快照全部逐位相同
```

等价性覆盖了 reset 的情况——那正是同步点 1 的唯一有语义的场景。

按调用频率，本补丁预计每迭代省 **2.133 ms × 11 × 24 ≈ 563 ms**，
即 **约 17.7%** 的训练迭代时间。

### 实测（干净环境，4096 envs 生产档，3 次重复取中位数）

| | 官方 | fork（补丁） |
|---|---|---|
| 墙钟（中位） | 58.41 s | **49.49 s** |
| 迭代耗时（中位） | 3.270 s | **2.410 s** |

**迭代提速 +26.3%**。比按 512 envs 外推的估计更高，因为 4096 envs 下每次
`write_data_to_sim` 的绝对耗时更大，省的绝对值更多（约 0.86 s/迭代）。
复现：`benchmark/compare_fork_vs_official.py --num-envs 4096 --iters 12 --repeat 3`。

> 判据说明：本栈非逐位可复现（GPU 物理接触求解并行归约），所以**不能**用全训练
> reward 轨迹逐位一致来判定等价——未打补丁跑两次同样会分歧。有效判据是补丁写入
> sim 的输入逐位相同（上文已证）加上补丁不改变数值计算与 RNG 消耗。

复现：

```bash
python benchmark/verify_delay_sync_removal.py \
  --motion-file <q1_getUp.npz> --num-envs 512 --iters 200 --with-reset
```

## 应用

```bash
cd /root/autodl-tmp/repos/mjlab
git apply -p1 ../q1-task-bench/patches/mjlab-circular-buffer-no-sync.patch
```

补丁只改 `src/mjlab/utils/buffers/circular_buffer.py` 一个文件，4 个 hunk。

## 为什么还没 apply

1. **上游是只读引用**（`/root/CLAUDE.md` §3）：改动走临时 fork + PR，
   不直接改工作区。用户也明确要求现阶段不向上游提 PR。
2. **基线训练必须保持官方栈原样**：M1 基线是后续一切优化的对照基准，
   guardian 在 timeout 截断后会 resume 它。若那时 mjlab 已被改动，
   「官方基线」就不再是官方——即使本补丁数值等价，也会让基准失去清白性。

因此本补丁作为交付物暂存，待 M1 基线跑完后再应用到优化版训练栈。
