#!/usr/bin/env bash
# 从多动作库里抽样录制一批还原 MP4（每个动作一个文件）
# 用法: bash scripts/render_batch.sh <CKPT> <库目录> [N] [OUT_DIR] [面板]
set -uo pipefail
CKPT="${1:?用法: render_batch.sh <ckpt> <lib> [N] [outdir] [panel]}"
LIB="${2:?用法: render_batch.sh <ckpt> <lib> [N] [outdir] [panel]}"
N="${3:-6}"
OUT="${4:-/workspace/q1-ascend/videos}"
PANEL="${5:-960x540}"
FPS="${FPS:-25}"
CAM="${CAM:-side}"
# 默认演示模式：终止后重置继续录，保证出满时长
NO_TERMINATE="${NO_TERMINATE:-1}"

REPO=/workspace/q1-ascend/gewislab/q1-task-bench/ascend
export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1

mkdir -p "$OUT"

# 抽 N 个互不相同的数据集来源，保证覆盖面
python3 - "$LIB" "$N" > /tmp/render_indices.txt <<'PYEOF'
import sys
sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")
import numpy as np
from q1_ascend.envs.motion_library import MotionLibrary
lib = MotionLibrary(sys.argv[1])
n = int(sys.argv[2])
names = lib.names
# 按数据集前缀分组，每组抽一个，覆盖尽量广
import collections
groups = collections.defaultdict(list)
for i, nm in enumerate(names):
    groups[nm.split("__")[0]].append(i)
keys = sorted(groups)
rng = np.random.default_rng(0)
picked = []
for k in keys:
    picked.append((k, int(rng.choice(groups[k]))))
    if len(picked) >= n:
        break
for k, i in picked:
    print(f"{i}\t{k}\t{names[i]}")
print(f"# 库共 {lib.M} 段，覆盖 {len(groups)} 个数据集", file=sys.stderr)
PYEOF

echo "=== 抽样 $(grep -c '^[0-9]' /tmp/render_indices.txt) 个动作 ==="
while IFS=$'\t' read -r idx src name; do
  [ -z "$idx" ] && continue
  case "$idx" in \#*) continue;; esac
  out="$OUT/q1_${src}_${idx}.mp4"
  echo "[render] #$idx $name"
  # < /dev/null 必须加：while read 的 stdin 是索引文件，循环里的 python 会把它
  # 当 stdin 吃掉几行，导致每渲染一个就跳过两个（实测丢了 3/6 个）
  timeout 1800 python3 "$REPO/scripts/render_policy.py" \
    --ckpt "$CKPT" --motion-library "$LIB" --motion-index "$idx" \
    --out "$out" --fps "$FPS" --panel "$PANEL" --camera "$CAM" \
    ${NO_TERMINATE:+--no-terminate} < /dev/null 2>&1 \
    | grep -E "^\[render\]|^\[done\]|Error|error" | tail -3
done < /tmp/render_indices.txt

echo "=== 产物 ==="
ls -la "$OUT"/*.mp4 2>/dev/null | awk '{print $5, $9}'
