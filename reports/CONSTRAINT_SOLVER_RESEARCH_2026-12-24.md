# NPU 接触约束求解研究原型

日期：2026-12-24

## 范围

实现 `projected_gradient_contact_npu`：

- 输入质量矩阵、接触 Jacobian、右端项、bias 和有效接触 mask；
- 使用 Cholesky 分解与显式前/后代换求解，不调用会回退 CPU 的 `torch.linalg.solve`；
- 固定迭代 projected gradient，仅支持法向单边约束；
- 输出 qacc、接触乘子和约束残差。

这是 **independent physics backend** 研究原型，不是 MuJoCo Newton solver 的无损替换。

## 验证

- 单接触解析用例：通过；
- 激活接触解析用例：通过；
- 8 env / 28 DOF / 12 contacts 随机系统：NPU 与 CPU 参考一致；
- 固定迭代后平均约束残差下降。

测试：`ascend/tests/physics/test_constraint_solver.py`，3 项通过。

## 尚未实现

- pyramidal friction cone；
- solref/solimp 参数；
- island 分组；
- warmstart、line search、收敛判据；
- 动态接触生成与 MuJoCo 接触顺序；
- 长时间轨迹和正式 RL 训练对账。

因此当前版本不进入默认训练路径，不宣称 Newton parity 或端到端性能收益。下一步应先补充摩擦与接触参数契约，再决定是否值得做 Triton/Ascend C 融合。
