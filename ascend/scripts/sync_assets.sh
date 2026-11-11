#!/usr/bin/env bash
# 同步启元官方 Q1 资产到本机缓存 /workspace/q1-ascend/assets/q1/
#
# 启元官方仓库未附 LICENSE，因此这里只做"本机缓存 + 环境变量引用"，
# 不把资产提交进任何对外仓库。上游地址：
#   https://atomgit.com/PrimebotTech/primebot_rl_mjlab.git
#   https://github.com/PrimebotTech/primebot_rl_mjlab.git
#
# 用法：
#   bash scripts/sync_assets.sh            # 增量同步（幂等）
#   FORCE=1 bash scripts/sync_assets.sh    # 重新 clone 上游后再同步
set -euo pipefail

ASSETS_DIR="${ASSETS_DIR:-/workspace/q1-ascend/assets/q1}"
UPSTREAM_DIR="${UPSTREAM_DIR:-/workspace/q1-ascend/upstream/primebot_rl_mjlab}"
REMOTE="${Q1_UPSTREAM_REMOTE:-https://atomgit.com/PrimebotTech/primebot_rl_mjlab.git}"

mkdir -p "$ASSETS_DIR"

if [ ! -d "$UPSTREAM_DIR/.git" ] || [ "${FORCE:-0}" = "1" ]; then
  echo "[sync] clone upstream -> $UPSTREAM_DIR"
  rm -rf "$UPSTREAM_DIR"
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  git clone --depth 1 "$REMOTE" "$UPSTREAM_DIR"
else
  echo "[sync] upstream 已存在，pull 最新"
  git -C "$UPSTREAM_DIR" pull --ff-only
fi

SRC="$UPSTREAM_DIR/src/assets"
for sub in robots motions; do
  echo "[sync] rsync $sub"
  mkdir -p "$ASSETS_DIR/$sub"
  rsync -a --delete \
    --exclude '__pycache__' --exclude '*.pyc' --exclude '.gitignore' \
    "$SRC/$sub/" "$ASSETS_DIR/$sub/"
done

echo "[sync] 校验关键文件"
for f in \
  robots/q1_v3/xml/q1_v3_mc.xml \
  robots/q1_v3/xml/q1_v3_mc_without_scene.xml \
  robots/q1_v3/q1_v3_constants.py \
  motions/q1/q1_getUp.npz \
  motions/q1/q1_lie.npz; do
  if [ ! -f "$ASSETS_DIR/$f" ]; then
    echo "[sync][ERROR] 缺少 $ASSETS_DIR/$f" >&2
    exit 1
  fi
done

du -sh "$ASSETS_DIR"
echo "[sync] done. 用法："
echo "  export Q1_XML=$ASSETS_DIR/robots/q1_v3/xml/q1_v3_mc_without_scene.xml"
echo "  export Q1_MOTION=$ASSETS_DIR/motions/q1/q1_getUp.npz"
