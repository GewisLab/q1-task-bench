# 上游仓库档案

`upstream/` 下的 9 个仓库，全部从 AtomGit `PrimebotTech` 拉取（`--depth 1`）。
需要提交 patch 时对目标仓库 `git fetch --unshallow`。

## 会提 PR 的（对应 GewisLab 的 fork）

本地这三个仓库的 remote 已配成标准 fork 工作流：
`origin` = GewisLab 自己的 fork（推改动），`primebot` = 启元官方（拉更新）。

| 目录 | 许可证 | 体积 | 为什么动它 |
|---|---|---|---|
| `mjlab` | Apache-2.0 | 98M | 物理层适配主战场。启元自己就是 mjlab 上游的 fork |
| `primebot_rl_mjlab` | Apache-2.0 | 133M | Q1 训练链路，昇腾后端配置所在 |
| `GMR` | MIT | 1.4G | 设备抽象最浅（`cuda:0` 只做批量 FK，纯 torch op），第一个 PR 从这开始 |

## 只读参考（不 fork，直接引用官方）

| 目录 | 许可证 | 用途 |
|---|---|---|
| `q1-urdf` | 无 LICENSE | Q1 V3.0 完整 URDF + 3 个 MJCF（`q1_v3` / `q1_v3_full_range` / `q1_v3_mc`） |
| `q1-sdk` | 无 LICENSE | ROS2 SDK + aimdk_msgs 接口定义 |
| `primebot-docs` | 无 LICENSE | 启元官方 SDK 接口文档。**AtomGit 独有，GitHub 无此仓库** |
| `arm-native-toolchain` | 无 LICENSE | ARM 原生编译环境，第二阶段要加昇腾分支 |
| `x86-native-toolchain` | 无 LICENSE | x86 编译环境 |
| `SuperMimic` | MIT | Q1 V2 全身动作跟踪参考实现 |

## AtomGit 与 GitHub 的对应关系

启元在两边都有发布，**仓库命名不同**，且 AtomGit 是主阵地（14 个仓库，`q1-sdk` 27 star；
GitHub 侧 12 个仓库 0 issue、0 PR，官方不在那活跃）。

| AtomGit | GitHub |
|---|---|
| `q1-sdk` | `primebot-q1-sdk` |
| `q1-urdf` | `primebot-q1-urdf` |
| `arm-native-toolchain` | `toolchain-arm-native` |
| `x86-native-toolchain` | `toolchain-x86-native` |
| `mjlab` / `GMR` / `SuperMimic` / `primebot_rl_mjlab` | 同名 |

已对比确认两边**内容一致**（同版本号、同提交日期），基于任一版本的分析都有效。

GitHub 侧另有 `primebot-t1-sdk`、`primebot-t1-urdf`、`primebot-q1-diy-shell`、
`toolchain-x86-cross-arm` 四个仓库在 AtomGit 未见（或命名不同），需要时按需拉。

## AtomGit 上不属于启元的仓库

PrimebotTech 组织下还有 5 个**社区贡献者**的技能仓库，不是启元官方的，
引用时注意归属：`carry-clothes`、`didi_taxi_agent`、`luobodun_game`、
`robot_video_call`、`weather_forecast`。

## 许可证态度

上游许可证不一致，分别对待：

- MIT：`GMR`、`SuperMimic`
- Apache-2.0：`mjlab`、`primebot_rl_mjlab`
- **无 LICENSE**：`q1-sdk`、`q1-urdf`、`primebot-docs`、两个 toolchain
  （仅一份《友好用户使用声明》）

对无许可证的上游，**只引用不分发**，改动以 patch 形式表达在 `patches/`，
通过 fork + Pull Request 回馈，不私藏、不复制进本仓库。
