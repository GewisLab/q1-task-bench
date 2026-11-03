# 真机/SDK 近期整合评估（2026-11-04）

对应目标里"或者你现在去帮我做一些最近的整合也行"。结论：**接口已摸清，
但发现一个具体的真机部署阻塞点——SDK 不提供 IMU 数据，而策略观测需要。**

## 1. SDK 接口已完全摸清

Q1 ROS2 SDK（`primebot-q1-sdk`，aimdk）与本项目相关的三个话题：

| 话题 | 消息类型 | 方向 | 用途 |
|---|---|---|---|
| `/aima/hal/joint/state` | `JointStateArray` | 订阅 | 关节状态反馈 |
| `/aima/hal/joint/command` | `JointCommandArray` | 发布 | 关节控制命令（HAL 低层） |
| `/aima/mc/custom/joint/command` | `McCustomJointCommand` | 发布 | 自定义上肢关节目标（MC 层） |

消息结构（已从 `.msg` 文件确认）：

```text
JointCommand      { string name; float64 position, velocity, effort, stiffness, damping }
JointCommandArray { MessageHeader header; JointCommand[] joints }
JointState        { string name; float64 position, velocity, effort;
                    int16 coil_temp, motor_temp; uint8 motor_vol }
JointStateArray   { MessageHeader header; JointState[] joints }
McCustomJointCommand { MessageHeader header; JointCommand[] joints }
```

**吻合度好的部分**：`JointCommand` 同时带 position/stiffness/damping，
与策略输出（22 个关节位置目标）天然匹配——PD 增益可以随命令一起下发。

SDK 完整话题清单（共 9 个）：`asr_result`、`audio_device_list`、`bms/state`、
`camera/CaptureJpegImage`、`joint/command`、`joint/state`、`touch/state`、
`mc/custom/joint/command`、`mc/locomotion/velocity`。

## 2. 阻塞点：SDK 不提供 IMU，而策略观测需要

`Q1-Tracking-No-State-Estimation` 的 actor 观测共 119 维，其中：

| 观测项 | 来源 | 真机需要什么 |
|---|---|---|
| `projected_gravity` (3) | `mdp.projected_gravity` | **IMU 姿态**（算重力投影） |
| `base_ang_vel` (3) | `builtin_sensor "robot/body-angular-velocity"` | **IMU 陀螺仪** |
| `joint_pos` (22) | `mdp.joint_pos_rel` | ✅ 关节状态话题有 |
| `joint_vel` (22) | `mdp.joint_vel_rel` | ✅ 关节状态话题有 |
| `actions` (22) | `mdp.last_action` | ✅ 自己上一帧输出 |
| 运动参考项 | `generated_commands` / `motion_anchor_ori_b` / `robot_body_pos_b` / `robot_body_ori_b` | 参考动作流（见下） |

（`No-State-Estimation` 变体已删掉 `motion_anchor_pos_b` 和 `base_lin_vel`，
但 `projected_gravity` 和 `base_ang_vel` **仍然保留**，两者都要 IMU。）

而 SDK 的 9 个话题里**没有任何 IMU / 姿态 / 里程计话题**。
所以按现状，观测无法构造，策略无法闭环。

### 三条可能出路

1. **找 SDK 之外的 IMU 来源**：Q1 本体的 IMU 可能通过其他驱动/话题暴露
   （不在这个 SDK 的话题清单里）。需要向 SDK 维护方确认，或读 SDK 源码。
2. **重训一个不依赖 IMU 的变体**：把 `projected_gravity` 和 `base_ang_vel`
   从观测里去掉，用剩余 113 维重训。这会改变任务定义，精度需重新验证。
3. **用 MC 层高级接口而非 HAL 低层**：`/aima/mc/locomotion/velocity` 是速度
   指令级接口，意味着 MC 层自己做平衡。那样策略只需输出上肢关节目标
   （`/aima/mc/custom/joint/command`），下肢交给官方运控——这可能绕过对
   base 姿态的依赖，但需要确认 MC 层是否内部使用 IMU。

**倾向 3 最可能可行**：它把"全身跟踪"拆成"官方运控管腿 + 策略管上肢"，
与 SDK 提供 `自定义上肢关节控制` 这个话题的设计意图一致。
但这需要与 SDK 维护方确认接口语义，我无法单方面验证。

## 3. 参考动作流是另一个待决项

`generated_commands` 等运动参考项来自 motion 库。官方导出的 714 MB
`<run>.onnx` 把整个动作参考库打包进去了（供 sim2sim），但真机上需要以
50 Hz 提供当前参考帧。两个选择：

* 继续用打包版 ONNX，但真机上要有时钟/相位同步；
* 单独维护参考动作流，策略只吃观测。

这也是需要设计决策的点。

## 4. 已具备的条件（这部分是就绪的）

| 项 | 状态 |
|---|---|
| ONNX 策略推理延迟 | **0.035 ms** P50，占 20ms 控制周期 **0.20%** |
| ONNX 数值等价 | max diff 7.15e-07（tol 1e-5）✅ |
| 推理内存 | 82 MB |
| 关节命令接口 | `JointCommand` 带 position/stiffness/damping，与位置目标输出匹配 |
| 关节顺序 | 22 个，左腿→右腿→腰→左臂→右臂（见下） |

关节顺序（发布命令必须按此序）：
```
 0 left_hip_pitch     1 left_hip_roll      2 left_hip_yaw
 3 left_knee          4 left_ankle_pitch   5 left_ankle_roll
 6 right_hip_pitch    7 right_hip_roll     8 right_hip_yaw
 9 right_knee        10 right_ankle_pitch 11 right_ankle_roll
12 waist_roll        13 waist_yaw
14 left_shoulder_pitch 15 left_shoulder_roll 16 left_shoulder_yaw 17 left_elbow
18 right_shoulder_pitch 19 right_shoulder_roll 20 right_shoulder_yaw 21 right_elbow
```

## 5. 结论

**推理侧完全就绪，接口侧差两件需要外部信息的事**：IMU 来源、参考动作流。
这两件我都无法单方面解决（前者要向 SDK 维护方确认，后者是设计决策）。
已把它们连同三条出路写成可执行的清单，等用户提供信息或做决策。

顺带核对：`GewisLab-primebot-ascend` 仓库 HEAD `b9d80e0`、main 分支、
**0 未推送**；NPU PR #1 状态仍为无需重提（见 `npu_integration_notes.md`）。
