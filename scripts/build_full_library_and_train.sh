#!/usr/bin/env bash
# 全库流水线：AMASS pkl → mjlab npz → 合并 LAFAN1 → 单个动作库 → 起训练
#
# 为什么是一个脚本：这条链有四段、每段的产物都是下一段的输入，中间任何一段
# 断了人工接都很容易出错（尤其"库建了一半"这种状态）。全部幂等，可重复跑。
#
# 用法:
#   bash scripts/build_full_library_and_train.sh           # 建库 + 起 30000 迭代训练
#   DRY=1 bash scripts/build_full_library_and_train.sh    # 只建库，不训练
set -uo pipefail

ROOT=/workspace/q1-ascend
Q1TB=$ROOT/gewislab/q1-task-bench
LAFAN_MJLAB=$ROOT/data/q1_motions/mjlab            # 77 个 LAFAN1
AMASS_PKL=$ROOT/data/q1_motions/amass_pkl          # AMASS GMR pkl
AMASS_MJLAB=$ROOT/data/q1_motions/amass_mjlab      # AMASS 转成的 mjlab npz
LIB=$ROOT/data/q1_motions/q1_motion_library_full
LOGDIR=$ROOT/logs/training
ITERS="${ITERS:-30000}"
JOBS="${JOBS:-40}"
# 网络放大：profile 显示 learn 只占 iteration 的 4.6%（0.11s / 2.3s），
# NPU 基本闲着。512-256-128 → 1024-512-256 参数量 8 倍，learn 仍只占约 12%，
# 换来的是泛化能力——这正是多动作模型最需要的。可用 HIDDEN 覆盖回退。
HIDDEN="${HIDDEN:-1024,512,256}"

log() { echo "[$(date '+%F %T')] $*"; }

# ---------- 1. AMASS pkl → mjlab npz ----------
amass_pkl_n=$(ls "$AMASS_PKL"/*.pkl 2>/dev/null | wc -l)
amass_npz_n=$(ls "$AMASS_MJLAB"/*.npz 2>/dev/null | wc -l)
log "AMASS: pkl $amass_pkl_n 个，已转 mjlab npz $amass_npz_n 个"
if [ "$amass_npz_n" -lt "$amass_pkl_n" ]; then
  log "--- 阶段 1/3：转换 AMASS → mjlab npz（$JOBS 并行）---"
  bash "$ROOT/scripts/convert_amass_to_mjlab.sh" "$AMASS_PKL" "$AMASS_MJLAB" "$JOBS" 2>&1 | tail -3
fi
amass_npz_n=$(ls "$AMASS_MJLAB"/*.npz 2>/dev/null | wc -l)
lafan_n=$(ls "$LAFAN_MJLAB"/*.npz 2>/dev/null | wc -l)
log "可用动作：LAFAN1 $lafan_n + AMASS $amass_npz_n = $((lafan_n + amass_npz_n))"

# ---------- 2. 合并成一个目录（建库器吃单个目录）----------
MERGED=$ROOT/data/q1_motions/merged_mjlab
mkdir -p "$MERGED"
n_linked=0
for f in "$LAFAN_MJLAB"/*.npz "$AMASS_MJLAB"/*.npz; do
  [ -e "$f" ] || continue
  b="$(basename "$f")"
  # AMASS 的名字已带数据集前缀（KIT__xxx），不会和 LAFAN1 撞
  [ -e "$MERGED/$b" ] || { ln -sf "$f" "$MERGED/$b"; n_linked=$((n_linked+1)); }
done
log "--- 阶段 2/3：合并目录就绪（$n_linked 个软链）---"

# ---------- 3. 建库 ----------
log "--- 阶段 3/3：建动作库 $LIB ---"
# Q1_XML 只在这一条命令的作用域里设：建库器要带执行器的 q1_v3_mc.xml
# （NU=22），而训练环境要 q1_v3_mc_without_scene.xml（自己在外面包位置伺服）。
# 用 export 会漏进后面 setsid 起的训练进程，环境拿到带 floor 的版本后
# build_q1_model 再加一个 floor 直接报 repeated name。踩过一次，别再踩。
Q1_XML=$ROOT/assets/q1/robots/q1_v3/xml/q1_v3_mc.xml \
python3 "$Q1TB/datasets/scripts/build_motion_library.py" "$MERGED" \
  -o "$LIB" --max-frames 500 --overlap 100 --pad-end 240 2>&1 | tail -5

# ---------- 4. 起训练 ----------
if [ "${DRY:-0}" = "1" ]; then
  log "DRY=1，只建库不训练"
  exit 0
fi
if [ "$(ps -eo cmd | grep -c '[t]rain_guardian.sh')" != "0" ]; then
  log "train_guardian 已在跑，不重复起"
  exit 0
fi
log "--- 启动训练：$ITERS 迭代，库 $LIB，网络 $HIDDEN ---"
mkdir -p "$LOGDIR"
setsid nohup bash "$ROOT/scripts/train_guardian.sh" "$ITERS" \
  --motion-library "$LIB" --num-envs 2304 --workers 64 \
  --hidden "$HIDDEN" \
  >> "$ROOT/logs/guardian_boot.log" 2>&1 < /dev/null &
log "训练已由 guardian 拉起，日志 logs/guardian.log.run.log"
