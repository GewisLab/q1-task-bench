#!/usr/bin/env bash
# LAFAN1 → Q1 动作库批量重定向（真实数据 + 真实代码）
#
# 链路：LAFAN1 BVH → GMR IK 重定向（q1）→ GMR npz → mjlab npz → 校验入库
#
# 用法：
#   bash batch_retarget_lafan1.sh [LAFAN1_BVH_DIR] [OUT_DIR] [THEME_FILTER]
#
# 例：
#   bash batch_retarget_lafan1.sh                                    # 全量 77 个
#   bash batch_retarget_lafan1.sh "" "" dance                        # 只转 dance 主题
#   MAX_FILES=3 bash batch_retarget_lafan1.sh                        # 冒烟：只转 3 个
#
# 环境要求：
#   - GMR 已安装（pip install -e GMR/）
#   - xvfb（无头环境虚拟显示）
#   - pty 包装（GMR 的 bvh_to_robot.py 需要 TTY 做交互暂停）

set -euo pipefail

BVH_DIR="${1:-/autodl-fs/data/datasets/ubisoft-laforge-animation-dataset/lafan1}"
OUT_DIR="${2:-/autodl-fs/data/datasets/q1_motions}"
THEME="${3:-}"
MAX_FILES="${MAX_FILES:-0}"   # 0 = 不限制
GMR_REPO="${GMR_REPO:-/root/autodl-tmp/repos/GMR}"
Q1TB_REPO="${Q1TB_REPO:-/root/autodl-tmp/repos/q1-task-bench}"
PYTHON="${PYTHON:-/root/miniconda3/envs/q1-official/bin/python}"

GMR_OUT="$OUT_DIR/gmr_raw"
MJLAB_OUT="$OUT_DIR/mjlab"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$GMR_OUT" "$MJLAB_OUT" "$LOG_DIR"

echo "=========================================="
echo " LAFAN1 → Q1 动作库批量重定向"
echo "   BVH 目录: $BVH_DIR"
echo "   输出目录: $OUT_DIR"
echo "   主题过滤: ${THEME:-<全部>}"
echo "   数量上限: ${MAX_FILES:-<不限制>}"
echo "=========================================="

# ---------- 收集 BVH 文件 ----------
shopt -s nullglob
if [ -n "$THEME" ]; then
  BVH_FILES=("$BVH_DIR/${THEME}"*.bvh)
else
  BVH_FILES=("$BVH_DIR"/*.bvh)
fi
shopt -u nullglob

TOTAL=${#BVH_FILES[@]}
if [ "$TOTAL" -eq 0 ]; then
  echo "ERROR: 没有找到 BVH 文件（目录: $BVH_DIR, 主题: ${THEME:-全部}）"
  exit 1
fi
echo "找到 $TOTAL 个 BVH 文件"

if [ "$MAX_FILES" -gt 0 ] && [ "$MAX_FILES" -lt "$TOTAL" ]; then
  TOTAL=$MAX_FILES
  echo "冒烟模式：只处理前 $TOTAL 个"
fi

# ---------- 单文件重定向（GMR，pty + xvfb） ----------
retarget_one() {
  local bvh="$1"
  local name
  name="$(basename "$bvh" .bvh)"
  local gmr_npz="$GMR_OUT/${name}.npz"

  if [ -f "$gmr_npz" ]; then
    echo "  [skip] $name（GMR 产物已存在）"
    return 0
  fi

  # GMR 的 bvh_to_robot.py 需要 TTY（termios）与显示（GLFW）。
  # pty 包装器 + xvfb 虚拟显示，两层套住（见 retarget_via_pty.py）。
  timeout 1200 xvfb-run -a -s "-screen 0 1920x1080x24" \
    "$PYTHON" "$Q1TB_REPO/datasets/scripts/retarget_via_pty.py" \
      --bvh-file "$bvh" --robot q1 --format lafan1 \
      --save-path "$GMR_OUT" --save-as-npz True \
      --gmr-repo "$GMR_REPO" --timeout 900 \
      > "$LOG_DIR/${name}_gmr.log" 2>&1 || {
    echo "  [FAIL] $name GMR 重定向失败（详见 $LOG_DIR/${name}_gmr.log）"
    return 1
  }

  if [ ! -f "$gmr_npz" ]; then
    echo "  [FAIL] $name 未生成 GMR npz"
    return 1
  fi
  echo "  [ok] $name GMR 重定向完成"
  return 0
}

# ---------- 主循环 ----------
SUCCESS=0
FAILED=0
START_TS=$(date +%s)

for i in "${!BVH_FILES[@]}"; do
  [ "$MAX_FILES" -gt 0 ] && [ "$i" -ge "$MAX_FILES" ] && break
  bvh="${BVH_FILES[$i]}"
  name="$(basename "$bvh" .bvh)"
  gmr_npz="$GMR_OUT/${name}.npz"   # retarget_one 内是 local，这里重新计算
  echo ""
  echo "[$((i + 1))/$TOTAL] 处理 $name"

  if retarget_one "$bvh"; then
    # GMR npz → mjlab npz
    if "$PYTHON" "$Q1TB_REPO/datasets/scripts/gmr_npz_to_mjlab.py" \
        "$gmr_npz" -o "$MJLAB_OUT/${name}.npz" --verify \
        >> "$LOG_DIR/${name}_convert.log" 2>&1; then
      echo "  [ok] $name 转换+校验通过"
      SUCCESS=$((SUCCESS + 1))
    else
      echo "  [FAIL] $name 转换或校验失败（详见 $LOG_DIR/${name}_convert.log）"
      FAILED=$((FAILED + 1))
    fi
  else
    FAILED=$((FAILED + 1))
  fi
done

END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))

echo ""
echo "=========================================="
echo " 批量重定向完成"
echo "   成功: $SUCCESS / $TOTAL"
echo "   失败: $FAILED / $TOTAL"
echo "   耗时: $((ELAPSED / 60)) 分 $((ELAPSED % 60)) 秒"
echo "   GMR 原始: $GMR_OUT"
echo "   mjlab 动作库: $MJLAB_OUT"
echo "=========================================="

# ---------- 汇总清单 ----------
echo ""
echo "生成动作库清单..."
"$PYTHON" - "$MJLAB_OUT" "$OUT_DIR" << 'PYEOF'
import sys, json
from pathlib import Path
import numpy as np

mjlab_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
manifest = []
for f in sorted(mjlab_dir.glob("*.npz")):
    d = np.load(f, allow_pickle=True)
    manifest.append({
        "name": f.stem,
        "frames": int(d["joint_pos"].shape[0]),
        "fps": float(d["fps"][0]),
        "duration_s": round(d["joint_pos"].shape[0] / float(d["fps"][0]), 2),
        "joints": int(d["joint_pos"].shape[1]),
        "bodies": int(d["body_pos_w"].shape[1]),
        "size_mb": round(f.stat().st_size / 1e6, 2),
    })
(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
total_frames = sum(m["frames"] for m in manifest)
print(f"清单已写入 {out_dir / 'manifest.json'}")
print(f"共 {len(manifest)} 个动作，{total_frames} 帧，"
      f"{round(sum(m['duration_s'] for m in manifest), 1)} 秒，"
      f"{round(sum(m['size_mb'] for m in manifest), 1)} MB")
PYEOF

[ "$FAILED" -eq 0 ] && echo "全部成功 ✓" || echo "有 $FAILED 个失败，请检查日志"
