#!/usr/bin/env python3
"""Summarize a downloaded golden GPU precision run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metric(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "max_abs": None}
    if a.dtype.kind in "biu":
        return {"equal": bool(np.array_equal(a, b)), "max_abs": None}
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"max_abs": float(d.max()) if d.size else 0.0, "rmse": float(np.sqrt(np.mean(d**2))) if d.size else 0.0}


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    comparisons = []
    first_divergence = {}
    for seed_dir in sorted((ROOT / "dynamics").glob("seed_*")):
        seed = int(seed_dir.name.removeprefix("seed_"))
        for mode in ("zero", "script", "policy"):
            paths = {backend: seed_dir / f"{mode}_{backend}_500.npz" for backend in ("warp_cuda", "warp_cpu", "native_mujoco")}
            with np.load(paths["warp_cuda"], allow_pickle=False) as cuda, np.load(paths["warp_cpu"], allow_pickle=False) as cpu, np.load(paths["native_mujoco"], allow_pickle=False) as native:
                for group, reference, other in (("warp_cuda_vs_warp_cpu", cuda, cpu), ("warp_cpu_vs_native_mujoco", cpu, native)):
                    keys = ("qpos", "qvel", "qacc", "obs", "reward_total", "nefc", "solver_niter", "contact_count", "qfrc_actuator", "qfrc_constraint")
                    row = {"seed": seed, "mode": mode, "group": group, "metrics": {k: metric(reference[k], other[k]) for k in keys}}
                    comparisons.append(row)
                for key in ("qpos", "obs", "nefc", "done"):
                    a, b = cuda[key], cpu[key]
                    if a.shape != b.shape:
                        first_divergence[f"{seed}/{mode}/{key}"] = None
                    elif a.dtype.kind in "biu":
                        indices = np.flatnonzero(~np.all(a == b, axis=tuple(range(1, a.ndim))))
                        first_divergence[f"{seed}/{mode}/{key}"] = int(indices[0]) if indices.size else None
                    else:
                        d = np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)), axis=tuple(range(1, a.ndim)))
                        indices = np.flatnonzero(d > 1e-5)
                        first_divergence[f"{seed}/{mode}/{key}"] = int(indices[0]) if indices.size else None
    replay_path = ROOT / "policy" / "replay_tensors.npz"
    with np.load(replay_path, allow_pickle=False) as replay:
        replay_info = {"keys": sorted(replay.files), "object_arrays": [k for k in replay.files if replay[k].dtype.kind == "O"], "all_finite": all(bool(np.isfinite(replay[k]).all()) for k in replay.files if replay[k].dtype.kind == "f")}
    files = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name not in {"SHA256SUMS", "summary.json"}:
            files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)})
    (ROOT / "SHA256SUMS").write_text("".join(f"{item['sha256']}  {item['path']}\n" for item in files))
    summary = {"manifest": manifest["manifest"], "eval": manifest["eval"], "comparisons": comparisons, "first_divergence_step": first_divergence, "replay_tensors": replay_info, "files": files}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps({"files": len(files), "replay": replay_info, "comparisons": len(comparisons)}, indent=2))


if __name__ == "__main__":
    main()
