# 昇腾 NPU 训练栈版本对齐表（本机实测）

> 实测机器：aarch64，40 核 CPU 配额（cgroup cpu.max=4000000/100000；宿主机 640 核，容器受限），
> 2 × Ascend 910B（9382，HBM 64GB/卡），驱动 26.1.1，固件 9.0.0.9.220。
> CANN 9.1.0-beta.3（aarch64 toolkit，路径 /usr/local/Ascend/cann-9.1.0-beta.3）。
> 实测时间：2026-10-30。

## 1. 已装且已验证可用

| 组件 | 版本 | 验证内容 | 结果 |
|---|---|---|---|
| Python | 3.12.13 | — | — |
| torch | 2.7.1+cpu（宿主） | — | — |
| torch_npu | 2.7.1.post10 | matmul+autograd backward、index/gather、index_add_、entropy、autocast fp16、PPO-clip 风格 loss 反传、einsum、AdamW foreach、masked mean | ✅ 全部通过 |
| triton（triton_ascend 3.2.1 提供后端插件） | import 后报 3.2.0 | 自写 vec_add kernel 编译+运行在 npu:0，误差 0 | ✅ |
| torchair | 经 torch_npu.dynamo.torchair 导入 | import 成功 | ✅（图模式待验证） |
| HCCL | 随 CANN | 双卡 all_reduce（mp.spawn, world=2） | ✅ 和为 3.0 |

已知小坑：
- `torch.logcumsumexp` 无 dim 参数时会报错，带 `dim=0` 时正常但**走 CPU fallback**
  （`aten::_logcumsumexp` 不在 NPU 后端），rsl_rl 若用到需关注性能或替换实现。
- NPUCachingAllocator 提示 "32 padding size" 警告，属 CANN 行为，无害。
- triton kernel 必须从真实 .py 文件运行（`inspect.getsourcelines` 限制），heredoc/stdin 不行。

## 2. 训练链路依赖的 aarch64 wheel 可得性（华为云 pip 镜像实测）

| 包 | 结论 |
|---|---|
| mujoco 3.9.0 | ✅ cp312 manylinux_2_27_aarch64 原生 wheel |
| warp-lang 1.18.0 | ✅ manylinux_2_34_aarch64 wheel（CPU 后端随包可用） |
| mujoco_warp 3.9.0.1 | ✅ py3-none-any（纯 Python，跑在 warp 上） |
| rsl-rl-lib 5.5.2 | ✅ py3-none-any |
| tensordict 0.9.1 | ✅ cp39…aarch64（同系有 cp312） |

pip 干跑解析（`pip install --dry-run`）确认四件套
`mujoco==3.9.0 mujoco-warp==3.9.0.1 warp-lang==1.18.0 rsl-rl-lib==5.5.2` 可一并发装。

## 3. mjlab fork 的关键 pin

- `pyproject.toml:139`：`mujoco-warp = { git = …mujoco_warp, rev = "ea7f05b" }`
- **已核实**：ea7f05b 就是官方 `3.7.0.1` release 提交（2026-04-14），不是私改 fork。
  当前 mujoco_warp 官方 main 已到 3.17.x，领先约 50 个提交。
- mjlab README 原话（PyPI 3.17.0 版）："requires an NVIDIA GPU for fast simulation
  **but supports CPU for development and debugging**" —— mjwarp 有 CPU 后端，但定位是调试。
- mjlab 源码中 `sim.py` 通过 `wp.get_device(device)` 取设备；CUDA Graph 仅在
  `wp_device.is_cuda` 时启用，非 CUDA 设备自动跳过 —— 代码路径上 CPU/其他设备可走。

## 4. 组合约束（初判，待实机验证）

| 组合 | 判定 |
|---|---|
| mjwarp-CPU 仿真 + torch_npu 策略训练（同机） | 主推路线：40 核 CPU 配额扛仿真，2×910B 扛网络。需验证跨设备拷贝吞吐 |
| mjwarp 全 CPU（含 rsl_rl） | 退化验证路线，不作为目标形态 |
| mjwarp-NPU（warp 后端指向 NPU） | 不存在，Warp GPU 后端仅 CUDA |
