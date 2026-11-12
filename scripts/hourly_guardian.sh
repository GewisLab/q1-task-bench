#!/usr/bin/env bash
# 每小时守卫一次：盯着三个后台任务，掉了就拉起来，状态落盘。
#   1) 多动作 PPO 训练（logs/training，guardian 脚本自带崩溃重启，这里只做顶层看护）
#   2) AMASS 重定向（data/q1_motions/amass_pkl）
#   3) SuperMimic 训练（logs/SuperMimic-*）
# 用法: setsid nohup bash scripts/hourly_guardian.sh > logs/guardian_hourly.log 2>&1 &
set -uo pipefail

ROOT=/workspace/q1-ascend
STATE=$ROOT/logs/guardian_hourly.status
INTERVAL="${GUARDIAN_INTERVAL:-3600}"     # 默认 1 小时

log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATE"; }

snapshot() {
  local train amass disk npu
  train=$(ps -eo cmd | grep -c "[s]cripts/train\.py")
  amass=$(ps -eo cmd | grep -c "[r]etarget_amass_parallel.sh")
  sm=$(ps -eo cmd | grep -c "[s]upermimic_train_q1.py")
  disk=$(df -P "$ROOT" | awk 'NR==2 {gsub("%",""); print $5}')
  npu=$(npu-smi info 2>/dev/null | awk '/Ascend910/ {print $8; exit}')
  amass_done=$(ls "$ROOT"/data/q1_motions/amass_pkl/*.pkl 2>/dev/null | wc -l)
  echo "train=$train supermimic=$sm amass_proc=$amass amass_done=$amass_done disk=${disk}% aicore=${npu:-?}%"
}

check_and_heal() {
  local line; line="$(snapshot)"
  log "状态: $line"

  # 磁盘：曾经因 ENOSPC 在 iter 1014 崩过，留 5% 余量就开始清旧 checkpoint
  local disk; disk=$(df -P "$ROOT" | awk 'NR==2 {gsub("%",""); print $5}')
  if [ "${disk:-0}" -ge 90 ]; then
    log "磁盘 ${disk}% ≥ 90%，清理 3 个最旧 checkpoint"
    ls -t "$ROOT"/logs/training/*/model_*.pt 2>/dev/null | tail -n +4 | xargs -r rm -f
    ls -t "$ROOT"/logs/SuperMimic-*/*/*.pt 2>/dev/null | tail -n +4 | xargs -r rm -f
  fi

  # 训练：多动作库就绪但没在跑 → 拉起来（断点续训）
  if [ -f "$ROOT/data/q1_motions/q1_motion_library_full/num_motions.npy" ] \
     && [ "$(ps -eo cmd | grep -c '[s]cripts/train.py --motion-library')" = "0" ] \
     && [ "$(ps -eo cmd | grep -c '[t]rain_guardian.sh')" = "0" ]; then
    log "训练未运行且库就绪 → 启动 train_guardian.sh"
    setsid nohup bash "$ROOT/scripts/train_guardian.sh" 30000 \
      --motion-library "$ROOT/data/q1_motions/q1_motion_library_full" \
      --num-envs 2304 --workers 64 \
      >> "$ROOT/logs/guardian_boot.log" 2>&1 < /dev/null &
  fi

  # AMASS 重定向：没在跑且没跑完 → 拉起来（断点续跑，产物已存在会跳过）
  # 总数要扣掉 shape.npz：那是 SMPL 形状参数不是动作，永远不产 pkl。
  # 按原始 npz 数判断会让守卫每小时重启一次重定向，跟训练抢 CPU。
  local amass_total amass_done
  amass_total=$(find "$ROOT/data/amass/raw" -name '*.npz' 2>/dev/null | grep -cv '/shape\.npz$')
  amass_done=$(ls "$ROOT"/data/q1_motions/amass_pkl/*.pkl 2>/dev/null | wc -l)
  # 留 10 个的容忍度：已知有 3 个动作重定向必败（EKUT/MTR03、SOMA 的
  # male_stagei×2），按"差一个就重启"会让守卫每小时白起一轮抢 CPU
  local amass_gap=$((amass_total - amass_done))
  if [ "$amass_gap" -gt 10 ] \
     && [ "$(ps -eo cmd | grep -c '[r]etarget_amass_parallel.sh')" = "0" ]; then
    log "AMASS 重定向未完成（$amass_done/$amass_total，差 $amass_gap）→ 重启"
    setsid nohup bash "$ROOT/scripts/retarget_amass_parallel.sh" \
      >> "$ROOT/logs/amass_retarget.log" 2>&1 < /dev/null &
  else
    log "AMASS 重定向: $amass_done/$amass_total"
  fi
}

log "======== 每小时守卫启动（间隔 ${INTERVAL}s）========"
while true; do
  check_and_heal
  sleep "$INTERVAL"
done
