#!/usr/bin/env bash
# SuperMimic Q1 冒烟：验证官方训练循环能在 Q1 + 本机上转起来
# 用法: bash scripts/supermimic_q1_smoke.sh [MAX_ITER] [NUM_ENVS] [MOTION_NPZ]
set -uo pipefail
MAX_ITER="${1:-2}"
NUM_ENVS="${2:-8}"
MOTION="${3:-$(ls /workspace/q1-ascend/data/q1_motions/mjlab/*.npz | head -1)}"

export PYTHONPATH=/workspace/q1-ascend/gewislab/q1-task-bench/supermimic:/workspace/q1-ascend/upstream/supermimic/src:/workspace/q1-ascend/upstream/mjlab/src:/workspace/q1-ascend/upstream/primebot_rl_mjlab
export MUJOCO_GL=disable
export WANDB_MODE=disabled
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1

cd /workspace/q1-ascend
echo "=== SuperMimic Q1 冒烟：$MAX_ITER 迭代 / $NUM_ENVS 环境 ==="
echo "motion: $MOTION"
timeout "${SMOKE_TIMEOUT:-1800}" python3 \
  gewislab/q1-task-bench/supermimic/supermimic_train_q1.py \
  SuperMimic-GenCoord-Q1 \
  --num-envs "$NUM_ENVS" \
  --motion-file "$MOTION" \
  --device cpu \
  --runner.max-iterations "$MAX_ITER" \
  --runner.sampling-mode adaptive 2>&1 | tail -40
