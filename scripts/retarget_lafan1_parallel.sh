#!/usr/bin/env bash
# LAFAN1 → Q1 GMR 重定向，并行版（40 核配额下开 N 个进程）
# 用法: bash scripts/retarget_lafan1_parallel.sh [SRC] [OUT] [JOBS] [THEME]
set -uo pipefail
SRC="${1:-/workspace/q1-ascend/data/lafan1}"
OUT="${2:-/workspace/q1-ascend/data/q1_motions/gmr_raw}"
JOBS="${3:-8}"
THEME="${4:-}"
PY=/workspace/q1-ascend/envs/gmr/bin/python
GMR=/workspace/q1-ascend/upstream/GMR
export OMP_NUM_THREADS=2
export GMR_DEVICE=auto
export MKL_NUM_THREADS=2

mkdir -p "$OUT" /workspace/q1-ascend/data/q1_motions/logs

LIST=/tmp/gmr_bvh_list.txt
: > "$LIST"
for f in "$SRC"/*.bvh; do
  b=$(basename "$f" .bvh)
  if [ -n "$THEME" ] && [[ "$b" != ${THEME}* ]]; then continue; fi
  echo "$b" >> "$LIST"
done
TOTAL=$(wc -l < "$LIST")
echo "待处理 $TOTAL 个 BVH，并行度 $JOBS"

run_one() {
  local name="$1"
  local pkl="$OUT/${name}.pkl"
  [ -f "$pkl" ] && { echo "[skip] $name"; return 0; }
  local tmp="/tmp/gmr_work_${name}"
  rm -rf "$tmp"; mkdir -p "$tmp"
  cp "$SRC/${name}.bvh" "$tmp/"
  ( cd "$GMR" && OMP_NUM_THREADS=2 GMR_DEVICE=auto timeout 1800 "$PY" scripts/bvh_to_robot_dataset.py \
      --src_folder "$tmp" --tgt_folder "$OUT" \
      --robot q1 --format lafan1 --target_fps 50 --override ) \
      > "/workspace/q1-ascend/data/q1_motions/logs/${name}_gmr.log" 2>&1
  local rc=$?
  rm -rf "$tmp"
  if [ $rc -ne 0 ] || [ ! -f "$pkl" ]; then
    echo "[FAIL] $name (rc=$rc, 见 logs/${name}_gmr.log)"
    return 1
  fi
  echo "[ok] $name"
  return 0
}
export -f run_one
export SRC OUT PY GMR

START=$(date +%s)
cat "$LIST" | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
END=$(date +%s)
echo "=== 完成：$(ls "$OUT"/*.pkl 2>/dev/null | wc -l)/$TOTAL，耗时 $((END-START))s ==="
ls "$OUT"/*.pkl 2>/dev/null | wc -l
