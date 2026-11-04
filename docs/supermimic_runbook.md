# SuperMimic 运行手册（Q1 V2 世界模型路线）

2026-11-04 全链路实测验证通过，可直接起跑。守卫脚本：
`/root/autodl-tmp/guardian_supermimic.sh`（setsid 启动，容器超时后自动续跑，
预检四项断言已单独验过）。

## 与 mjlab 路线的区别（为什么要两条都跑）

| | mjlab | SuperMimic |
|---|---|---|
| 方法 | 直接 PPO 跟踪 | **世界模型 + 想象**（loss 含 model_loss / state_loss / imagined_reward / imagination_survival_fraction） |
| 观测维度 | 119 | 72 |
| 底座 | MuJoCo Warp 1.12.1 | 同一个 |

用同一批动作数据 + 同一个 `benchmark/eval_policy.py` 协议对比，才能回答
"哪条路线更适合作为下一代基础模型的地基"。

## 四个已验证的前置条件

1. **环境**：用现有 `q1-official` conda env，**零下载零新环境**。
   它 pyproject pin 的 `torch==2.7.0` / `mujoco==3.6.0` / Python 3.13 是保守写法，
   我们现有 torch 2.11 / mujoco 3.7 / py3.11 直接能跑（import + CLI + 实训全验过）。
2. **模型**：必须 `q1_v3_mc.xml`（**nu=22**）。其他三个变体 `nu=0`——mjlab 的执行器
   是运行时注入的，SuperMimic 要求 XML 自带。
3. **数据**：`datasets/scripts/mjlab_to_supermimic_npz.py` 转换。
   schema：`qpos(T,29)` / `fps` / `robot_name=q1_v2` / `root_quat_order=wxyz` /
   `robot_joint_names`(22 个)。**fps 必须 50**（它的 `dt=0.02` → `1/dt=50Hz`）。
   已用**官方 preflight**（compatible_with_loader=True 零 error）与**官方
   Q1Motions loader 实载**（16,099 帧）双重验证。
4. **训练**：2 envs × 1 iter 极小冒烟实跑通，loss/梯度正常产出。

## 调用方式

```bash
export PYTHONPATH=/root/autodl-tmp/repos/SuperMimic/src
/root/miniconda3/envs/q1-official/bin/python -m supermimic train \
  --robot-xml .../q1_v3_mc.xml \
  --motion-dir /root/autodl-tmp/artifacts/sm_motions \
  --output-dir <dir> --num-envs 4096 --iterations 20000 --max-motions 12 \
  --device cuda --save-interval 500 --initial-save-iteration 1
```

注意 `--motion-dir` 要**目录**（单个文件不行），且动作需是转换后的独立 npz
（`/root/autodl-tmp/artifacts/sm_motions/` 已有 12 个，FK 自洽校验全过）。

## 调参旋钮（"魔改优化"入口）

SuperMimic 把奖励整形做成了 CLI 参数，这是它相对 mjlab 的一个优势——
mjlab 改奖励要动官方配置，SuperMimic 直接传参：

| 参数 | 作用 |
|---|---|
| `--reward-arm-error-std` | 上肢跟踪误差的高斯宽度 |
| `--reward-arm-joint-weight` | 上肢关节项权重 |
| `--reward-arm-pd-target-weight` | PD 目标项权重 |
| `--reward-body-orientation-std` | 身体姿态误差宽度 |
| `--action-scale` / `--action-lag` / `--action-noise` / `--modeled-action-delay` | 动作缩放 / 延迟 / 噪声 |
| `--learning-rate` / `--model-batch-size` / `--policy-batch-size` / `--replay-steps` | 优化器与 batch |
| `--physics-timestep` | 物理步长 |
| `--seed` / `--max-motions` / `--motion-seed` / `--motion-selection` | 采样与复现 |

## 踩坑记录

- **FK 校验 off-by-one**：转换器的自洽校验第一版报 3.98 m 巨大偏差，我误以为
  四元数序错。实际是 motion 数组从 pelvis 开始**不含 world**（26 body），
  MuJoCo `data.xpos` 含 world 在 index 0（27 body）。改用 `xpos[1:]` 后偏差
  3.06e-07 m。**教训：校验器报错先怀疑校验器自己。**
- **preflight 拒绝覆盖已存在的输出文件**（FileExistsError），重跑前先删旧 JSON。
- **`index` 要 corpus 结构**（`<library>/<corpus>/import_manifest.json`），
  不是裸 npz 目录；`train --motion-dir` 才直接吃 npz 目录。
- 勿用 `pkill -f` 杀它的进程（会自匹配自己的命令行），按 PID 杀。
