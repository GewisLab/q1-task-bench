#!/usr/bin/env python3
"""Compare replayable Q1 precision NPZ logs without requiring GPU/NPU runtimes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DISCRETE = {"done", "timeout", "contact_count", "contact_geom1", "contact_geom2", "contact_slots", "nefc", "solver_niter"}
EXCLUDED = {"action", "frozen_steps"}


def metric(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "max_abs": None}
    if a.dtype.kind in "biu":
        return {"equal": bool(np.array_equal(a, b)), "mismatch_count": int(np.count_nonzero(a != b))}
    if a.size == 0:
        return {"max_abs": 0.0, "rmse": 0.0, "mean_abs": 0.0, "max_rel": 0.0}
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    scale = np.maximum(np.abs(a.astype(np.float64)), np.abs(b.astype(np.float64)))
    return {
        "max_abs": float(diff.max()), "rmse": float(np.sqrt(np.mean(diff**2))),
        "mean_abs": float(diff.mean()), "max_rel": float(np.max(diff / np.maximum(scale, 1e-12))),
        "max_tolerance_ratio": float(np.max(diff / np.maximum(scale, 1e-12))),
    }


def compare_file(reference: Path, candidate: Path, atol: float, rtol: float) -> dict:
    with np.load(reference, allow_pickle=False) as a, np.load(candidate, allow_pickle=False) as b:
        missing = sorted(set(a.files) - set(b.files))
        extra = sorted(set(b.files) - set(a.files))
        arrays = {}
        failed = []
        for key in sorted(set(a.files) & set(b.files)):
            if key in EXCLUDED:
                continue
            item = metric(a[key], b[key])
            arrays[key] = item
            if key in DISCRETE:
                passed = item.get("equal", False)
            else:
                if a[key].size:
                    ref = a[key].astype(np.float64)
                    diff = np.abs(ref - b[key].astype(np.float64))
                    passed = item.get("max_abs") is not None and bool(np.all(diff <= atol + rtol * np.abs(ref)))
                    item["failed_elements"] = int(np.count_nonzero(diff > atol + rtol * np.abs(ref)))
                else:
                    passed = item.get("max_abs") == 0.0 and item.get("shape_a") is None
            item["pass"] = bool(passed)
            if not passed:
                failed.append(key)
        return {"reference": str(reference), "candidate": str(candidate), "missing": missing, "extra": extra, "arrays": arrays, "failed": failed, "pass": not failed and not missing}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    references = sorted(args.reference.glob("*.npz")) if args.reference.is_dir() else [args.reference]
    candidates = sorted(args.candidate.glob("*.npz")) if args.candidate.is_dir() else [args.candidate]
    if not references or not candidates:
        parser.error("reference/candidate 目录中没有 NPZ")
    candidate_by_name = {p.name: p for p in candidates}
    rows = []
    for ref in references:
        name = ref.name.replace("warp_cuda", "npu").replace("warp_cpu", "npu")
        candidate = candidate_by_name.get(name)
        if candidate is None and ref.name in candidate_by_name:
            candidate = candidate_by_name[ref.name]
        if candidate is None:
            rows.append({"reference": str(ref), "candidate": None, "pass": False, "failed": ["missing_file"]})
        else:
            rows.append(compare_file(ref, candidate, args.atol, args.rtol))
    result = {"pass": all(row["pass"] for row in rows), "atol": args.atol, "rtol": args.rtol, "comparisons": rows}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
