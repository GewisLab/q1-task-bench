#!/usr/bin/env python3
"""Q1 统一 benchmark 入口。

用法：
    python scripts/benchmark.py --task Q1-Tracking-No-State-Estimation
    python scripts/benchmark.py --backend native --num-envs 512 --iterations 50
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from q1_ascend.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
