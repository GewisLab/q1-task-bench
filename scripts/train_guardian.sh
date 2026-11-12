#!/usr/bin/env bash
# 长跑守护：训练进程意外退出（OOM/磁盘/容器超时）就自动用最新 checkpoint 续训。
# 用法: bash scripts/train_guardian.sh <TOTAL_ITERS> [额外 train.py 参数...]
set -uo pipefail

TOTAL="${1:?用法: train_guardian.sh <TOTAL_ITERS> [train.py 额外参数...]}"
shift || true

REPO=/workspace/q1-ascend/gewislab/q1-task-bench/ascend
LOGDIR=/workspace/q1-ascend/logs/training
STATE=/workspace/q1-ascend/logs/guardian.log
PY=python3
export OMP_NUM_THREADS=1
export PRIMEBOT_DEVICE="${PRIMEBOT_DEVICE:-npu:0}"

mkdir -p "$LOGDIR"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATE"; }

# 只认"网络结构匹配"的 checkpoint。库里加了 8000 个 AMASS 动作后从小网络
# 的旧 checkpoint 续训会 state_dict 不匹配，guardian 会无限重启——按 hidden
# 过滤一下，不匹配就从头训。
HIDDEN_ARG="$(echo "$@" | grep -oE '\-\-hidden [0-9,]+' | head -1 | awk '{print $2}')"
latest_ckpt() {
  local want="${HIDDEN_ARG:-512,256,128}"
  for f in $(ls -t "$LOGDIR"/*/model_*.pt 2>/dev/null); do
    local h
    # torch 的 weight 版本警告会混进 stdout，只取最后一行再剥出数字
    h="$(python3 -c "
import torch
try:
    c=torch.load('$f',map_location='cpu',weights_only=False)
    print(','.join(str(x) for x in c.get('cfg',{}).get('hidden',())))
except Exception: pass
" 2>/dev/null | tail -1 | tr -cd '0-9,')"
    [ "$h" = "$want" ] && { echo "$f"; return; }
  done
}

# 截断上一轮的 run 日志：它是追加写的，旧的 [DONE] 会让 auto_render 之类
# 的下游误判"训练已完成"
: > "$STATE.run.log"
log "守护启动：目标 $TOTAL 迭代，参数: $*"
attempt=0
while true; do
  ckpt="$(latest_ckpt)"
  args=()
  if [ -n "$ckpt" ]; then
    args+=(--resume "$ckpt")
    log "第 $((attempt+1)) 次启动，从 $ckpt 续训"
  else
    log "第 $((attempt+1)) 次启动，从头训"
  fi

  cd "$REPO"
  "$PY" -u scripts/train.py --iterations "$TOTAL" --logdir "$LOGDIR" \
      "${args[@]}" "$@" >> "$STATE.run.log" 2>&1
  rc=$?

  # 正常跑完（脚本自己退出）就结束守护
  if [ $rc -eq 0 ]; then
    log "训练正常结束（rc=0），守护退出"
    break
  fi

  # 磁盘写满是曾经的死因，先查再重启
  usage=$(df -P /workspace | awk 'NR==2 {gsub("%",""); print $5}')
  log "训练异常退出 rc=$rc，磁盘占用 ${usage}%"
  if [ "${usage:-0}" -ge 95 ]; then
    log "磁盘接近满，先清理旧 checkpoint 再续"
    ls -t "$LOGDIR"/*/model_*.pt 2>/dev/null | tail -n +4 | xargs -r rm -f
  fi

  attempt=$((attempt+1))
  if [ $attempt -ge 20 ]; then
    log "连续异常 $attempt 次，放弃（避免无限重启烧机器）"
    break
  fi
  sleep 15
done
