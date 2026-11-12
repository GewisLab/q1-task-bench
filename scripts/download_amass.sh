#!/usr/bin/env bash
# 下载 AMASS 开放子集（realdream-ai/AMASS，15,806 个动作文件）
# 只取全身/运动类数据集，跳过手部主导的（GRAB/TCD_handMocap/BMLhandball/HUMAN4D）
set -uo pipefail
export http_proxy=http://127.0.0.1:8099
export https_proxy=http://127.0.0.1:8099
export HF_HUB_ENABLE_HF_TRANSFER=0

OUT=/workspace/q1-ascend/data/amass
PY=python3
DATASETS="${DATASETS:-KIT BMLmovi BioMotionLab_NTroje EKUT Transitions DanceDB SFU TotalCapture HumanEva Eyes_Japan_Dataset ACCAD MPI_HDM05 SOMA}"

mkdir -p "$OUT"
cd "$OUT"
for ds in $DATASETS; do
  echo "=== $ds ==="
  timeout 3000 $PY - <<PYEOF 2>&1 | tail -3
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id="realdream-ai/AMASS", repo_type="dataset",
                      local_dir="$OUT", allow_patterns=["raw/$ds/*/*.npz"])
print("done", p)
PYEOF
done
echo "=== 合计 ==="
find "$OUT/raw" -name "*.npz" 2>/dev/null | wc -l
du -sh "$OUT" 2>/dev/null
