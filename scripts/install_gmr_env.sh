#!/usr/bin/env bash
# 在隔离 venv 里装 GMR 重定向依赖（不碰系统 NPU 环境）
set -uo pipefail
export http_proxy=http://127.0.0.1:8099
export https_proxy=http://127.0.0.1:8099
PY=/workspace/q1-ascend/envs/gmr/bin/python

echo "=== 1/3 基础依赖 ==="
$PY -m pip install -q mink loop_rate_limiters "mujoco==3.7.0" "numpy<2.3" scipy \
  "qpsolvers[proxqp]" rich tqdm opencv-python-headless natsort psutil protobuf \
  "redis[hiredis]" "imageio[ffmpeg]" 2>&1 | tail -5

echo "=== 2/3 torch (cpu wheel) ==="
$PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -4

echo "=== 3/3 smplx ==="
$PY -m pip install -q smplx 2>&1 | tail -4

echo "=== 验证 import ==="
cd /workspace/q1-ascend/upstream/GMR
$PY -c "
import mujoco, numpy, torch, mink, scipy
print('mujoco', mujoco.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__)
import general_motion_retargeting as gmr
print('GMR import ok')
" 2>&1 | tail -6
