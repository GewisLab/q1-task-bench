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

# 目标默认从 guardian 的实际启动参数读，避免"训练改成 60000 但这里还等 30000"，
# 那会在 iter 30000 用半成品模型录一批视频（误触发过一次，别再犯）
# 目标每轮轮询都从 guardian 的启动参数重读：启动时读一次的话，guardian 换成
# 别的目标后这里就跟不上了（2026-11-12 栽过：训练改成 30001，auto_render
# 还等在 60000，永远不触发）
read_target() {
  local t
  t=$(ps -eo cmd | grep -oE "[t]rain_guardian.sh [0-9]+" | head -1 | awk '{print $2}')
  echo "${t:-${TARGET_ITERS:-30001}}"
}
TARGET="$(read_target)"
log "等训练跑满 $TARGET 迭代（轮询 $TRAINLOG 的 iter N/M）..."
while true; do
  TARGET="$(read_target)"
  # 日志里最后一个 "iter N/M"
  cur="$(grep -oE 'iter +[0-9]+/' "$TRAINLOG" 2>/dev/null | tail -1 | grep -oE '[0-9]+')"
  if [ -n "$cur" ] && [ "$cur" -ge "$TARGET" ]; then
    log "已跑满 $cur/$TARGET"
    break
  fi
  # **不能把"进程不在"当成完成**：我为跑基准停过训练，auto_render 就在那个
  # 窗口误触发，用 iter 800 的 checkpoint 录了 12 个视频（2026-11-12 05:09）。
  # 只认正向信号：迭代数达标。训练中途死掉就不录——拿半成品当交付更糟。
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
log "=== 单动作产物 ==="
ls -la "$OUT"/*.mp4 | awk '{print $5, $9}'

# 再拼一个合集：一眼看完策略在多少个数据集上什么水平，比一堆单文件更能说明广度
log "=== 拼合集 ==="
MUJOCO_GL=osmesa timeout 3600 python3 \
  "$ROOT/gewislab/q1-task-bench/ascend/scripts/make_reel.py" \
  "$CKPT" "$LIB" --n "${REEL_N:-10}" --per "${REEL_PER:-3}" \
  --out "$OUT/q1_reel_final.mp4" --panel 640x360 --fps 20 2>&1 | tail -15

touch "$MARK"
log "完成：$OUT/q1_reel_final.mp4 + $N 个单动作视频"
