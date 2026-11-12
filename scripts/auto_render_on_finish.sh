#!/usr/bin/env bash
# 训练跑完后自动录一批还原视频（无人值守交付用）
#
# 挂在 hourly_guardian 里，或者单独 setsid 起。轮询训练日志，看到
# [DONE] 就用最终 checkpoint 抽 N 个动作各录一个 MP4。
#
# 用法: setsid nohup bash scripts/auto_render_on_finish.sh > logs/auto_render.log 2>&1 &
set -uo pipefail

ROOT=/workspace/q1-ascend
LIB=$ROOT/data/q1_motions/q1_motion_library_full
TRAINLOG=$ROOT/logs/guardian.log.run.log
OUT=$ROOT/videos
N="${N:-12}"
PANEL="${PANEL:-960x540}"
MARK=$ROOT/logs/.auto_render_done

log() { echo "[$(date '+%F %T')] $*"; }

[ -f "$MARK" ] && { log "已录过（$MARK 存在），退出"; exit 0; }

TARGET="${TARGET_ITERS:-30000}"
log "等训练跑满 $TARGET 迭代（轮询 $TRAINLOG 的 iter N/M）..."
while true; do
  # 日志里最后一个 "iter N/M"
  cur="$(grep -oE 'iter +[0-9]+/' "$TRAINLOG" 2>/dev/null | tail -1 | grep -oE '[0-9]+')"
  if [ -n "$cur" ] && [ "$cur" -ge "$TARGET" ]; then
    log "已跑满 $cur/$TARGET"
    break
  fi
  # 训练进程没了（跑完或被 kill）→ 用最新 checkpoint 收尾
  if ! pgrep -f "scripts/train.py" > /dev/null; then
    log "训练进程已不在（最后见到 iter ${cur:-?}/$TARGET），用最新 checkpoint 录"
    break
  fi
  sleep 120
done

CKPT=$(ls -t "$ROOT"/logs/training/*/model_best.pt 2>/dev/null | head -1)
[ -z "$CKPT" ] && CKPT=$(ls -t "$ROOT"/logs/training/*/model_*.pt 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then
  log "找不到 checkpoint，放弃"
  exit 1
fi
log "训练完成，用 $CKPT 录 $N 个动作"

bash "$ROOT/scripts/render_batch.sh" "$CKPT" "$LIB" "$N" "$OUT" "$PANEL" 2>&1 | tail -25
log "=== 产物 ==="
ls -la "$OUT"/*.mp4 | awk '{print $5, $9}'
touch "$MARK"
log "完成"
