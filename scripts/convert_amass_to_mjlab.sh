#!/usr/bin/env bash
# AMASS GMR pkl → GMR npz → mjlab npz，批量并行
# 链路与 LAFAN1 完全一致，只是入口目录不同
# 用法: bash scripts/convert_amass_to_mjlab.sh [JOBS]
set -uo pipefail
SRC="${1:-/workspace/q1-ascend/data/q1_motions/amass_pkl}"
OUT="${2:-/workspace/q1-ascend/data/q1_motions/amass_mjlab}"
JOBS="${3:-40}"
PY=python3
HERE=/workspace/q1-ascend/gewislab/q1-task-bench/datasets/scripts
export Q1_XML=/workspace/q1-ascend/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml
export OMP_NUM_THREADS=1

mkdir -p "$OUT" /workspace/q1-ascend/data/q1_motions/logs

convert_one() {
  local pkl="$1"
  local name; name="$(basename "$pkl" .pkl)"
  local out="$OUT/${name}.npz"
  [ -f "$out" ] && return 0
  local gmr_npz="/tmp/gmrnpz_amass_${name}.npz"
  if ! OMP_NUM_THREADS=1 $PY "$HERE/gmr_pkl_to_npz.py" "$pkl" -o "$gmr_npz" \
       > "/workspace/q1-ascend/data/q1_motions/logs/${name}_pkl2npz.log" 2>&1; then
    echo "[FAIL] $name pkl→npz"; return 0
  fi
  if ! OMP_NUM_THREADS=1 $PY "$HERE/gmr_npz_to_mjlab.py" "$gmr_npz" -o "$out" --verify \
       > "/workspace/q1-ascend/data/q1_motions/logs/${name}_convert.log" 2>&1; then
    echo "[FAIL] $name npz→mjlab"; return 0
  fi
  rm -f "$gmr_npz"
  return 0
}
export -f convert_one
export SRC OUT PY HERE

START=$(date +%s)
ls "$SRC"/*.pkl | xargs -P "$JOBS" -I{} bash -c 'convert_one "$@"' _ {}
END=$(date +%s)
echo "=== 完成：$(ls "$OUT"/*.npz 2>/dev/null | wc -l) 个，耗时 $((END-START))s ==="
