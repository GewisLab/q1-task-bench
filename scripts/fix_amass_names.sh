#!/usr/bin/env bash
# 把 AMASS 重定向产物从 misc__<stem>.pkl 改回 <DATASET>__<stem>.pkl
# 来源信息在日志文件名里（amass_<DATASET>_<stem>.log），临时目录是平的所以
# 内层脚本只能标 misc。名字唯一（2375/2375），所以不会覆盖。
set -uo pipefail
PKLDIR=/workspace/q1-ascend/data/q1_motions/amass_pkl
LOGDIR=/workspace/q1-ascend/data/q1_motions/logs

renamed=0 missing=0
for p in "$PKLDIR"/misc__*.pkl; do
  [ -e "$p" ] || continue
  base="$(basename "$p")"
  stem="${base#misc__}"; stem="${stem%.pkl}"
  # 日志名：amass_<DATASET>_<stem>.log —— 数据集名里可能有下划线，用 stem 反查
  log="$(ls "$LOGDIR"/amass_*_"${stem}".log 2>/dev/null | head -1)"
  if [ -z "$log" ]; then
    missing=$((missing+1)); continue
  fi
  tag="$(basename "$log" .log)"; tag="${tag#amass_}"; tag="${tag%_${stem}}"
  mv "$p" "$PKLDIR/${tag}__${stem}.pkl"
  renamed=$((renamed+1))
done
echo "改名 $renamed 个，无日志可查 $missing 个"
echo "=== 各数据集分布 ==="
ls "$PKLDIR" | sed 's/__.*//' | sort | uniq -c | sort -rn
