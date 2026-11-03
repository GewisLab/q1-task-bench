#!/usr/bin/env python3
"""Q1 统一 benchmark 入口。

用法：
    python benchmark/run_benchmark.py --task Q1-Tracking-No-State-Estimation \
        --device cuda:0 --episodes 100 [--checkpoint model.pt] \
        [--output reports/run_<ts>.json]

设计原则（见 benchmark/protocol.py）：
  - 同一份代码，GPU 与 NPU 都能跑；
  - 指标与 mjlab 官方 generate_report.py 对齐；
  - 报告含环境信息（torch/GPU/NPU/后端），保证可归因。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
