# Q1 GPU 精度远端采集报告（阻塞）

- 日期：2026-12-24
- 生成时间：2026-12-24 01:42:50 UTC
- 总体状态：**BLOCKED**
- 结论： supplied SSH endpoint 的 TCP 27308 端口连接超时，尚未到达认证阶段；未执行任何远端命令，未采集 GPU 数据，未伪造数据。

## 连接诊断

| 检查 | 结果 | 证据 |
|---|---|---|
| DNS 解析 | PASS | `connect.bjb1.seetacloud.com -> 106.120.183.117` |
| SSH TCP 27308 | FAIL | 多次次 `Connection timed out` |
| SSH 认证 | NOT_ATTEMPTED | TCP 未建立 |
| 远端 TCP 22 | FAIL | 连接超时 |
| 远端 HTTPS 443 | PASS | nginx/1.18.0 (Ubuntu)，`/` 返回 HTTP 404 |
| 远端 HTTP 80 | PASS | 301 跳转 HTTPS |
| 本地出站 HTTPS 对照 | PASS | `github.com:443`、`atomgit.com:443` 可连接 |
| 本地 sshpass | PASS | 已安装，仅用于连接尝试；密码未写入日志或报告 |

SSH 错误：

```text
ssh: connect to host connect.bjb1.seetacloud.com port 27308: Connection timed out
```

远端 HTTPS 根路径返回 AutoDL 端口 FAQ 链接，但没有获得可用的替代 SSH 地址。

## 逐项结果

| 项目 | 结果 | 说明 |
|---|---|---|
| `nvidia-smi` / `uname` / Python / CUDA 检查 | FAIL | SSH 不可达 |
| 创建远端工作目录并克隆/更新三个仓库 | FAIL | 无远端 shell |
| Python 3.11/3.12 venv 与 GPU 栈安装 | FAIL | 无远端 shell |
| 模型维度、执行器、reset、119 维 obs blocks | FAIL | 未采集 |
| 20 步零动作 + 20 步 seeded nonzero action | FAIL | 未采集 |
| 9 项 reward、total reward、done/timeout | FAIL | 未采集 |
| checkpoint、policy batch=1/64 | FAIL | 未采集 |
| ONNX 导出与 CPU ORT 对账 | FAIL | 未采集 |
| GPU 训练吞吐与推理延迟 | FAIL | 未采集 |
| 远端 `logs/` 与 `reports/` | FAIL | 远端目录未创建 |
| 回传远端 reports | FAIL | 无远端产物；仅在本地新增本阻塞报告 |

## 精度与性能

- GPU 型号：未知
- CUDA / torch 版本：未知
- 最大绝对误差：N/A
- 最大相对误差：N/A
- 训练吞吐：N/A
- policy batch=1 / batch=64 延迟：N/A
- CPU ORT 延迟：N/A

## 阻塞与建议

1. 确认 GPU 实例正在运行，未关机或休眠。
2. 从 SeetaCloud/AutoDL 控制台重新复制 SSH 地址与端口，确认自定义服务/TCP 27308 已启用。
3. 检查账号是否需要企业认证或开通端口。
4. 端口恢复后重跑完整采集；本报告不能作为 GPU 精度或性能基线。

## 文件说明

- 结构化报告：`/workspace/q1/repos/q1-task-bench/reports/gpu_precision_remote_2026-12-24/gpu_precision_remote_2026-12-24.json`
- 本地 `q1-task-bench` 源码未修改，仅新增报告目录及报告文件。
