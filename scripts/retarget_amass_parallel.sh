#!/usr/bin/env bash
# AMASS → Q1 GMR 重定向，并行版（CPU 空闲时跑，训练占核时降并行度）
# 用法: bash scripts/retarget_amass_parallel.sh [SRC] [OUT] [JOBS] [LIMIT]
set -uo pipefail
SRC="${1:-/workspace/q1-ascend/data/amass/raw}"
OUT="${2:-/workspace/q1-ascend/data/q1_motions/amass_pkl}"
JOBS="${3:-40}"
LIMIT="${4:-0}"
PY=/workspace/q1-ascend/envs/gmr/bin/python
HERE=/workspace/q1-ascend/gewislab/q1-task-bench/datasets/scripts
export GMR_DEVICE=cpu
export RETARGET_FPS="${RETARGET_FPS:-60}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

mkdir -p "$OUT" /workspace/q1-ascend/data/q1_motions/logs

LIST=/tmp/amass_list.txt
find "$SRC" -name "*.npz" | sort > "$LIST"
TOTAL=$(wc -l < "$LIST")
[ "$LIMIT" != "0" ] && head -"$LIMIT" "$LIST" > "$LIST.tmp" && mv "$LIST.tmp" "$LIST"
echo "待重定向 $(( $(wc -l < "$LIST") )) / $TOTAL 个，并行度 $JOBS"

run_one() {
  local f="$1"
  # 命名必须带 subject：不同 subject 目录下有同名 _poses.npz
  # （SOMA 的 male_stagei、多个数据集的 walk 类），只用 <DATASET>__<stem>
  # 会撞名，被"已存在"跳过——实测因此漏掉 2047 个动作
  local parts tag subj stem dst
  parts="${f#$SRC/}"
  tag="${parts%%/*}"
  subj="$(basename "$(dirname "$f")")"
  stem="$(basename "$f" .npz)"
  dst="$OUT/${tag}__${subj}__${stem}.pkl"
  [ -f "$dst" ] && return 0
  local tmp="/tmp/amass_w_${tag}_${subj}_${stem}"
  rm -rf "$tmp"; mkdir -p "$tmp"
  cp "$f" "$tmp/"
  ( cd /workspace/q1-ascend/upstream/GMR && GMR_DEVICE=cpu OMP_NUM_THREADS=2 RETARGET_FPS="${RETARGET_FPS:-60}" \
      timeout 900 "$PY" "$HERE/retarget_amass.py" "$tmp" "$OUT" \
        --name "${tag}__${subj}__${stem}" ) \
      > "/workspace/q1-ascend/data/q1_motions/logs/amass_${tag}_${stem}.log" 2>&1
  local rc=$?
  rm -rf "$tmp"
  [ $rc -ne 0 ] && echo "[FAIL] $tag/$stem rc=$rc"
  return 0
}
export -f run_one
export SRC OUT PY HERE

START=$(date +%s)
cat "$LIST" | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}
END=$(date +%s)
echo "=== 完成：$(ls "$OUT"/*.pkl 2>/dev/null | wc -l) 个，耗时 $((END-START))s ==="
