# Q1 物理适配层官方风格对齐（2026-12-26）

## 目标与定位

自研部分定位为 **官方 mjlab 的 Ascend adapter + 固定 Q1 算子实验层**，不是通用 MuJoCo/Warp 替代引擎。默认训练与官方/native 物理路径不变；自研后端 opt-in。

## 已完成

### 官方风格模块边界

- `physics/config.py`：`Q1SpecCfg`、`EntityCfg`、`ActuatorCfg`、`SimulationCfg` dataclass + `build()`。
- `physics/spec.py`：XML SHA256、body/joint/dof 契约、积分器/求解器/cone/jacobian/gravity 选项指纹。
- `physics/capabilities.py`：显式声明支持/拒绝 contact、friction、CCD、warmstart 等能力；CPU FP64 oracle 与 NPU FP32 adapter 分开声明，不虚报 dtype/device。
- `physics/actuator.py`：位置伺服、力饱和、passive damping/spring、隐式阻尼规则，oracle 与 NPU 共用。
- `physics/diagnostics.py`：阶段输入输出、指标、计数和可复现 NPZ。

### 可调试性与边界

- 删除伪 `solve_device` 参数；线性求解明确在 CPU FP64 执行。
- 显式暴露 `qacc_smooth`、`qacc`、`qacc_implicit`，不再混用语义。
- reset/action/target 前置有限值检查；NPU 子步失败回滚状态。
- 旧入口保留，默认行为不变。

### 官方库差分工具

新增 `benchmark/compare_official_physics.py`，单步分层比较：

`FK → RNEA → Mass → Jacobian → actuator → qacc_smooth → qacc → qacc_implicit → qvel → qpos`

当前 seed 42 / policy / frame 10：

- FP64 oracle：所有阶段通过。
- NPU FP32：所有阶段通过。
- 首个失败阶段：无。

产物：`reports/official_physics_comparison_2026-12-26/`。

## 鲁棒性边界

当前仍**不是官方全特性实现**：

| 能力 | 自研状态 |
|---|---|
| 无接触刚体动力学 | FP64 已对齐；NPU FP32 单步通过、长轨迹仍超差 |
| 关节限位 | FP64 500 步对齐；NPU 激活语义一致 |
| 位置执行器 | 22 维 PD、饱和、被动阻尼/弹簧 |
| contact/self-collision | 不支持 |
| friction/CCD/warmstart | 不支持 |
| 通用 solver/island | 不支持 |
| 完整 reset/done/obs/reward | 未接入自研物理 |

因此不能宣称“完整复刻官方库”或“通用物理引擎”。

## 验证

- 60 项测试通过。
- FP64 oracle 20/100/500 全程门禁通过，500 步最大误差：
  - `qpos=3.41e-13`
  - `qvel=7.17e-14`
  - `qacc=1.63e-12`
- 官方差分 CLI 双后端单步全部阶段通过。
- Ruff、`py_compile`、`git diff --check` 通过。

## 下一步

1. 用差分 CLI 扩展到多状态、多 seed、限位边界和异常注入。
2. 在保持模块边界前提下优化 NPU 执行器与 CRBA，不与 oracle 共享生产 QP。
3. contact/friction 作为独立能力模块实现，不污染无接触路径。
4. 只有全特性门禁通过后，才考虑接入默认环境。
