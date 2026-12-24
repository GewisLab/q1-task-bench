"""Real-rollout worker calibration for the native MuJoCo backend."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .vec_env import MultiProcessVecEnv

CALIBRATION_VERSION = 1


def cpu_quota() -> int | None:
    """Return the effective cgroup CPU quota, not the host CPU count."""
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if cpu_max[0] != "max":
            quota, period = int(cpu_max[0]), int(cpu_max[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _candidate_workers(num_envs: int, quota: int | None) -> list[int]:
    candidates = {32, 48, 64, 96}
    if quota is not None:
        candidates.update({max(1, quota), max(1, quota * 2), max(1, quota * 3)})
    candidates.add(max(1, min(num_envs, quota or 32)))
    return sorted(
        worker
        for worker in candidates
        if 1 <= worker <= num_envs and num_envs % worker == 0
    )


def _cache_key(
    num_envs: int,
    seed: int,
    start_mode: str,
    obs_noise: bool,
    act_delay_max: int,
    motion_file: str | None,
    motion_library: str | None,
    quota: int | None,
    physics_backend: str,
    cpp_threads: int,
) -> str:
    motion = Path(motion_file) if motion_file else None
    payload = {
        "calibration_version": CALIBRATION_VERSION,
        "num_envs": num_envs,
        "seed": seed,
        "start_mode": start_mode,
        "obs_noise": obs_noise,
        "act_delay_max": act_delay_max,
        "motion_file": str(motion.resolve()) if motion and motion.exists() else None,
        "motion_size": motion.stat().st_size if motion and motion.exists() else None,
        "motion_mtime_ns": motion.stat().st_mtime_ns
        if motion and motion.exists()
        else None,
        "motion_library": str(Path(motion_library).resolve())
        if motion_library
        else None,
        "cpu_quota": quota,
        "physics_backend": physics_backend,
        "cpp_threads": cpp_threads,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def calibrate_workers(
    num_envs: int,
    seed: int = 42,
    start_mode: str = "adaptive",
    obs_noise: bool = True,
    act_delay_max: int = 10,
    motion_file: str | None = None,
    motion_library: str | None = None,
    cache_dir: str | Path | None = None,
    reuse: bool = True,
    repeats: int = 3,
    steps: int = 5,
    physics_backend: str = "python",
    cpp_threads: int = 8,
) -> dict:
    """Benchmark real worker configurations and return the best measured one."""
    if num_envs < 1 or repeats < 1 or steps < 1:
        raise ValueError("num_envs/repeats/steps 必须为正数")
    quota = cpu_quota()
    candidates = _candidate_workers(num_envs, quota)
    key = _cache_key(
        num_envs,
        seed,
        start_mode,
        obs_noise,
        act_delay_max,
        motion_file,
        motion_library,
        quota,
        physics_backend,
        cpp_threads,
    )
    cache_path = (
        Path(cache_dir) / f"worker_calibration_{key}.json" if cache_dir else None
    )
    if reuse and cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if cached.get("cache_key") == key and cached.get("best_workers") in candidates:
            cached["cache_hit"] = True
            return cached

    rng = np.random.default_rng(seed)
    actions = (rng.standard_normal((num_envs, 22)) * 0.1).astype(np.float32)
    measurements = []
    for workers in candidates:
        env = MultiProcessVecEnv(
            num_envs=num_envs,
            num_workers=workers,
            seed=seed,
            obs_noise=obs_noise,
            act_delay_max=act_delay_max,
            start_mode=start_mode,
            motion_library=motion_library,
            motion_file=motion_file,
            physics_backend=physics_backend,
            cpp_threads=cpp_threads,
        )
        try:
            env.reset()
            for _ in range(2):
                env.step(actions)
            samples = []
            for _ in range(repeats):
                started = time.perf_counter()
                for _ in range(steps):
                    env.step(actions)
                samples.append(num_envs * steps / (time.perf_counter() - started))
        finally:
            env.close()
        measurements.append(
            {
                "workers": workers,
                "envs_per_worker": num_envs // workers,
                "samples_env_steps_per_s": samples,
                "median_env_steps_per_s": float(np.median(samples)),
            }
        )

    best = max(measurements, key=lambda item: item["median_env_steps_per_s"])
    result = {
        "schema": "q1-worker-calibration-v1",
        "cache_key": key,
        "cache_hit": False,
        "cpu_quota": quota,
        "physics_backend": physics_backend,
        "cpp_threads": cpp_threads,
        "num_envs": num_envs,
        "repeats": repeats,
        "steps_per_repeat": steps,
        "measurements": measurements,
        "best_workers": best["workers"],
        "best_env_steps_per_s": best["median_env_steps_per_s"],
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
