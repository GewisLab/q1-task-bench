# 环境指针陷阱：优化补丁静默失效（2026-11-04）

## 一句话

`q1-official`  conda 环境的 mjlab editable 安装指针指向 **overlay 陈旧副本**，
导致打了 26% 提速补丁的代码在正式训练里**根本没被加载**，且**表面毫无异常**。
修正后实测迭代时间 2.985 s → 2.19 s（**-26.6%**），30001 迭代少花约 6.6 小时。

## 现象

`full_train_guardian.sh` 头部写着"mjlab 已打同步优化补丁：迭代时间 -26.3%"，
但跑起来的全量训练实测只有 **2.985 s/iter**（最近 30 次中位），
而补丁后同配置（4096 envs）的既有实测是 **2.355 s/iter**。
差了 0.63 s/iter，正好是补丁该有的量级——**补丁没生效**。

## 根因

```
site-packages/mjlab.pth            -> /autodl-tmp/repos/mjlab/src     ← overlay！
site-packages/__editable__.primebot_rl_mjlab-0.0.1.pth
                                   -> /autodl-tmp/repos/primebot_rl_mjlab/src
```

`/autodl-tmp` 是 overlay 普通目录（`/root/CLAUDE.md` §1 明确"❌ 不要放大文件"、
代码应在 `/root/autodl-tmp`），但 pip editable 安装发生在路径迁移之前，
指针没跟着改。两份 `mjlab`  checkout 同 HEAD（4a19cb6），
`diff -rq` 显示**只差 `circular_buffer.py` 一个文件**——正是补丁所在。

为什么看不出异常：

- 训练命令是 `cd /root/autodl-tmp/repos/primebot_rl_mjlab && python scripts/train.py`，
  脚本目录在 `sys.path[0]`，所以 `import src.tasks`（Q1 任务定义）**走的是本地副本**，正确；
- 但 `mjlab` 不在该 repo 里，只能经 site-packages 的 `.pth` 解析 → **落到 overlay 的未打补丁版本**；
- 结果：一半代码新、一半代码旧，没有任何报错，只是**慢**。

这正是最坏的一类故障——不报错，只丢性能，且丢的正好是我们最在乎的那个数。

## 实测证据

| 配置 | 迭代耗时（中位） | 说明 |
|---|---|---|
| v1（overlay 未打补丁） | **2.985 s** | n=30，P10 2.950 / P90 3.020 |
| v2（本地已打补丁） | **2.19 s** | 最近 10 次 2.16~2.31 |
| 差 | **-26.6%** | 与既有独立实测 +26.3% 吻合 |

30001 迭代：v1 需 ~24.9h，v2 需 ~18.3h，**差 6.6 小时**。
（v1 在 iter 382 处弃用，只损失 20 分钟；`v1` run 目录保留作证据，未删除。）

## 修正

三处元数据一起改，保持自洽（只改 `.pth` 会让 `pip` 的 RECORD 哈希失配）：

| 文件 | 改动 |
|---|---|
| `site-packages/mjlab.pth` | `/autodl-tmp/repos/mjlab/src` → `/root/autodl-tmp/repos/mjlab/src` |
| `site-packages/mjlab-1.3.0.dist-info/RECORD` | 更新 `mjlab.pth` 的 sha256 与字节数 |
| `site-packages/mjlab-1.3.0.dist-info/direct_url.json` | `file:///autodl-tmp/repos/mjlab` → `file:///root/autodl-tmp/repos/mjlab` |

备份：`/root/autodl-tmp/{mjlab.pth.bak,direct_url.json.bak,mjlab_RECORD.bak}`。

**没有动任何依赖版本**：mujoco 3.7.0 / onnx 1.18.0 / protobuf 5.29.6 /
wandb 0.17.9 / tensorboard 2.20.0 / torch 2.11.0+cu128 全部原样
（`pip install -e` 试过两次都因 `uv_build` 后端不可用而失败，故改用直接改元数据，
零构建、零网络、零依赖解析，且对已在跑的进程无影响）。

## 防护：`preflight()`

这类故障没有症状，所以 `full_train_guardian.sh` 加了启动前断言，**不满足就拒绝启动**：

```python
import mjlab.utils.buffers.circular_buffer as cb
src = open(cb.__file__).read(); path = cb.__file__
assert "_maybe_first_push" in src                      # 补丁在
assert path.startswith("/root/autodl-tmp/repos/mjlab") # 在本地盘
assert not path.startswith("/autodl-tmp/")             # 不是 overlay
assert "idx = torch.remainder(self._pointer - valid, self._max_len)" in src  # 索引数学没被改
assert "if torch.all(valid == 0):" not in src          # 快捷路径真删了
```

写这个断言时自己连错三次，都被**正反向测试**当场抓住，值得记下来：

1. `"/autodl-tmp/repos/mjlab" not in path` —— **子串误判**：
   `/root/autodl-tmp/repos/mjlab` 本身就含这个子串，正向测试直接挂。
   → 改成按前缀 `startswith("/autodl-tmp/")`。
2. `assert "_update_lags" in src and "_sample_lags" in src` —— **方法名根本不存在**，
   lag 采样是内联在 `__getitem__` 里的。凭记忆写断言必错。
3. `"torch.all(valid == 0)" not in src` —— 补丁的**注释**里为解释原因提到了这个字符串，
   源码里当然还在。→ 判据必须带 `if `，即完整代码行 `if torch.all(valid == 0):`
   （补丁版 0 次、overlay 版 1 次，是干净判据）。

教训：**断言必须正反各跑一遍**。只跑正向会以为有防护，其实防护本身是坏的。

## 复现与自查

```bash
# 任何时候怀疑"我们的改动没生效"，第一件事：
cd /root/autodl-tmp/repos/primebot_rl_mjlab
/root/miniconda3/envs/q1-official/bin/python -c \
  "import mjlab; print(mjlab.__file__)"
# 必须打印 /root/autodl-tmp/repos/mjlab/src/mjlab/__init__.py
```

## 影响范围

**此前的基准测量不受影响**：`compare_fork_vs_official.py` / `sweep_num_envs.py`
对 fork 显式设 `PYTHONPATH=<fork>/src`、对 official 不设（于是解析到 overlay 未打补丁版，
恰好就是正确的官方基线），+26.3% 的结论成立。
受影响的只有**未经 PYTHONPATH 干预的直接 `scripts/train.py` 调用**，
即 M1 基线与 v1 全量训练。
