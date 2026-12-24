#!/usr/bin/env bash
# 单卡 Ascend 910B 端到端冒烟：doctor → train → eval → sim2sim → ONNX → Triton GAE。
set -euo pipefail

export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python}"
ASCEND_HOME="${Q1_ASCEND_HOME:-/opt/q1/q1-task-bench/ascend}"
RUN_DIR="${Q1_SMOKE_RUN_DIR:-/opt/q1/logs/smoke/$(date +%Y-%m-%d_%H-%M-%S)}"
mkdir -p "${RUN_DIR}"

"${PYTHON_BIN}" -m q1_ascend.doctor --require-npu --output "${RUN_DIR}/doctor.json"

"${PYTHON_BIN}" "${ASCEND_HOME}/scripts/train.py" \
  --device npu:0 --num-envs 32 --workers 2 --iterations 1 --steps-per-env 2 \
  --save-every 1 --gae-backend triton --start-mode start --no-obs-noise \
  --act-delay-max 0 --logdir "${RUN_DIR}/train"

CKPT="$(find "${RUN_DIR}/train" -name 'model_1.pt' -print -quit)"
test -n "${CKPT}"

"${PYTHON_BIN}" -m q1_ascend.tools.evaluate \
  --ckpt "${CKPT}" --device npu:0 --episodes 1 --steps 10 \
  --out "${RUN_DIR}/eval.json"

"${PYTHON_BIN}" -m q1_ascend.sim2sim \
  --checkpoint "${CKPT}" --device npu:0 --steps 10 \
  --record "${RUN_DIR}/sim2sim.json"

"${PYTHON_BIN}" -m q1_ascend.sim2sim \
  --checkpoint "${CKPT}" --device cpu --export-onnx "${RUN_DIR}/policy.onnx"

"${PYTHON_BIN}" -m q1_ascend.tools.onnx_parity \
  --checkpoint "${CKPT}" --onnx "${RUN_DIR}/policy.onnx" --device npu:0 \
  --output "${RUN_DIR}/onnx_parity.json"

"${PYTHON_BIN}" -m q1_ascend.kernels.ppo_ops

echo "NPU end-to-end smoke PASS: ${RUN_DIR}"
