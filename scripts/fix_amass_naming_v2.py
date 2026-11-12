#!/usr/bin/env python3
"""把已有产物从 <DATASET>__<stem>.pkl 改名成 <DATASET>__<SUBJECT>__<stem>.pkl。

背景：旧命名没带 subject，不同 subject 目录下有同名 _poses.npz
（SOMA 的 male_stagei、多个数据集的 walk 类），导致 2047 个动作被
"已存在"判断跳过、实际没重定向。改成带 subject 后，已有的要搬家：
  - 能唯一对应到一个 npz 的 → 直接改名
  - 对应多个的（正是撞名那批）→ 删掉，留给重定向重新生成
"""
from __future__ import annotations

import glob
import os
from collections import defaultdict

RAW = "/workspace/q1-ascend/data/amass/raw"
PKLDIR = "/workspace/q1-ascend/data/q1_motions/amass_pkl"


def main() -> None:
    # (tag, stem) -> [npz 路径]
    index: dict[tuple[str, str], list[str]] = defaultdict(list)
    for f in glob.glob(os.path.join(RAW, "*", "*", "*.npz")):
        parts = f.split(os.sep)
        tag, subj, name = parts[-3], parts[-2], os.path.basename(f)[:-4]
        if name == "shape":
            continue
        index[(tag, name)].append(f)

    renamed = deleted = kept = 0
    for pkl in glob.glob(os.path.join(PKLDIR, "*.pkl")):
        base = os.path.basename(pkl)[:-4]
        if base.count("__") >= 2:          # 已经是新命名
            kept += 1
            continue
        tag, _, stem = base.partition("__")
        cands = index.get((tag, stem), [])
        if len(cands) == 1:
            subj = cands[0].split(os.sep)[-2]
            new = os.path.join(PKLDIR, f"{tag}__{subj}__{stem}.pkl")
            if os.path.exists(new):
                os.remove(pkl)
                deleted += 1
            else:
                os.rename(pkl, new)
                renamed += 1
        else:
            # 撞名：删掉让重定向重做（len==0 说明这文件根本不该存在）
            os.remove(pkl)
            deleted += 1

    print(f"改名 {renamed}，删除（撞名或已存在新名）{deleted}，已是新命名 {kept}")
    print(f"当前产物 {len(glob.glob(os.path.join(PKLDIR, '*.pkl')))} 个")

    # 还缺多少
    done = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(PKLDIR, "*.pkl"))}
    missing = []
    for (tag, stem), paths in index.items():
        for p in paths:
            subj = p.split(os.sep)[-2]
            if f"{tag}__{subj}__{stem}" not in done:
                missing.append(p)
    print(f"待重定向 {len(missing)} 个")
    with open("/tmp/amass_missing.txt", "w") as fh:
        fh.write("\n".join(sorted(missing)))


if __name__ == "__main__":
    main()
