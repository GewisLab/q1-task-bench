#!/usr/bin/env bash
# LAFAN1 → Q1 GMR 重定向（本机版）
# 用法: bash scripts/retarget_lafan1.sh [SRC_BVH_DIR] [OUT_DIR] [THEME] [MAX]
set -uo pipefail
SRC="${1:-/workspace/q1-ascend/data/lafan1}"
OUT="${2:-/workspace/q1-ascend/data/q1_motions/gmr_raw}"
THEME="${3:-}"
MAX="${4:-0}"
PY=/workspace/q1-ascend/envs/gmr/bin/python
GMR=/workspace/q1-ascend/upstream/GMR
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export GMR_DEVICE="${GMR_DEVICE:-auto}"

mkdir -p "$OUT" /workspace/q1-ascend/data/q1_motions/logs

# 冒烟/主题过滤：建一个临时目录放选中的 bvh（脚本按目录递归走）
WORK="$SRC"
if [ -n "$THEME" ] || [ "$MAX" != "0" ]; then
  WORK=/tmp/gmr_subset
  rm -rf "$WORK"; mkdir -p "$WORK"
  n=0
  for f in "$SRC"/*.bvh; do
    b=$(basename "$f")
    if [ -n "$THEME" ] && [[ "$b" != ${THEME}* ]]; then continue; fi
    cp "$f" "$WORK/"; n=$((n+1))
    if [ "$MAX" != "0" ] && [ "$n" -ge "$MAX" ]; then break; fi
  done
  echo "子集: $n 个文件（THEME=${THEME:-<无>} MAX=${MAX}）"
fi

echo "=== GMR 重定向: $WORK -> $OUT ==="
cd "$GMR"
time timeout 3600 $PY scripts/bvh_to_robot_dataset.py \
  --src_folder "$WORK" --tgt_folder "$OUT" \
  --robot q1 --format lafan1 --target_fps 50 --override 2>&1 | tail -30
echo "=== 产物 ==="
ls "$OUT" | head -10; ls "$OUT" | wc -l
