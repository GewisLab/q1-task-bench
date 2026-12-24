#!/usr/bin/env python3
"""Verify golden NPZ schemas, finite values, actions and state progression."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED = {
    "qpos": (29,), "qvel": (28,), "qacc": (28,), "xpos": (28, 3),
    "xquat": (28, 4), "obs": (119,), "action": (22,),
    "robot_xpos": (26, 3), "robot_xquat": (26, 4),
    "qfrc_actuator": (28,), "qfrc_constraint": (28,),
    "contact_geom1": (512,), "contact_geom2": (512,), "contact_dist": (512,),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    errors = []
    files = []
    seed_dirs = sorted((args.root / "dynamics").glob("seed_*"))
    if not seed_dirs:
        errors.append("no dynamics/seed_* directories")
    for seed_dir in seed_dirs:
        action_files = sorted(seed_dir.glob("*_actions.npz"))
        if len(action_files) != 3:
            errors.append(f"{seed_dir}: expected 3 action files, got {len(action_files)}")
        for action_path in action_files:
            mode = action_path.name.removesuffix("_actions.npz")
            with np.load(action_path, allow_pickle=False) as d:
                actions = d["actions"]
                if actions.shape != (500, 22) or actions.dtype != np.float32:
                    errors.append(f"{action_path}: invalid actions shape/dtype {actions.shape}/{actions.dtype}")
            for steps in (20, 100, 500):
                for backend in ("warp_cuda", "warp_cpu", "native_mujoco"):
                    path = seed_dir / f"{mode}_{backend}_{steps}.npz"
                    if not path.is_file():
                        errors.append(f"missing {path}")
                        continue
                    with np.load(path, allow_pickle=False) as d:
                        if "action" not in d:
                            errors.append(f"{path}: missing action")
                        else:
                            np.testing.assert_array_equal(d["action"][:, 0], actions[:steps])
                        for key, tail in EXPECTED.items():
                            if key not in d:
                                errors.append(f"{path}: missing {key}")
                                continue
                            arr = d[key]
                            if arr.shape != (steps, 1, *tail):
                                errors.append(f"{path}: {key} shape {arr.shape}")
                            if arr.dtype.kind == "f" and not np.isfinite(arr).all():
                                errors.append(f"{path}: {key} non-finite")
                        if "qpos" in d:
                            delta = np.abs(np.diff(d["qpos"], axis=0)).reshape(max(steps - 1, 0), -1)
                            if delta.size and float(delta.max()) == 0.0:
                                errors.append(f"{path}: frozen qpos")
                            moved = delta.size and float(delta.max()) > 0.0
                            if not moved:
                                errors.append(f"{path}: qpos did not advance")
                            if steps == 500 and moved:
                                files.append({"path": str(path.relative_to(args.root)), "sha256": sha256(path), "qpos_max_abs_delta": float(delta.max())})
    result = {"pass": not errors, "root": str(args.root), "seed_dirs": [str(p.relative_to(args.root)) for p in seed_dirs], "errors": errors, "files": files}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({"pass": result["pass"], "errors": errors, "verified_files": len(files)}, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
