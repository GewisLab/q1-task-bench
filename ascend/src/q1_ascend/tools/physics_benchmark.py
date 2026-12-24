"""CLI for Q1 physics operator benchmarks."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from q1_ascend.physics.benchmark import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=f"reports/physics_benchmark_{datetime.now():%Y-%m-%d}.json",
    )
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    result = run_benchmark(args.iterations)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result["operators"], indent=2, ensure_ascii=False))
    print(f"[DONE] {output}")


if __name__ == "__main__":
    main()
