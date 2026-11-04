#!/bin/bash
# Q1 Ascend 环境安装脚本
# 用法: bash scripts/setup_env.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

echo "==> 安装仿真与训练依赖（torch/torch_npu 由系统提供，不在本文件内）"
pip3 install -r "$ROOT/requirements.txt"

echo "==> 以可编辑模式安装本项目"
pip3 install -e "$ROOT"

echo "==> 如需使用 mjlab 官方栈做对照："
echo "    git clone https://atomgit.com/GewisLab/mjlab.git && pip3 install --no-deps -e mjlab/"
echo "    git clone https://atomgit.com/GewisLab/primebot_rl_mjlab.git && pip3 install --no-deps -e primebot_rl_mjlab/"

echo "==> 验证"
python3 -c "import torch_npu, mujoco, warp, q1_ascend; print('environment ok')"
