"""Real MuJoCo C++/OpenMP batch-step prototype.

This wrapper compiles and loads a small pybind11 extension. It never falls back
to a simulated implementation: build or runtime failures are explicit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import mujoco
import numpy as np

from ..contracts import ACT_DIM, ACTION_SCALE


def _extension_path() -> Path:
    source = Path(__file__).with_name("cpp") / "rollout.cpp"
    payload = (
        source.read_bytes()
        + sys.version.encode("utf-8")
        + str(sysconfig.get_config_var("SOABI")).encode("utf-8")
        + mujoco.__version__.encode("utf-8")
    )
    digest = hashlib.sha256(payload).hexdigest()[:16]
    cache = Path(os.environ.get("Q1_ASCEND_CPP_CACHE", "~/.cache/q1-ascend/cpp")).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    return cache / f"_q1_rollout_{digest}{suffix}"


def _load_extension():
    path = _extension_path()
    if path.is_file():
        spec = importlib.util.spec_from_file_location("_q1_rollout", path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载 C++ rollout 扩展: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    import pybind11

    source = Path(__file__).with_name("cpp") / "rollout.cpp"
    mujoco_dir = Path(mujoco.__file__).resolve().parent
    library = mujoco_dir / "libmujoco.so.3.7.0"
    if not library.is_file():
        raise RuntimeError(f"未找到 MuJoCo 共享库: {library}")
    command = [
        "g++",
        "-O3",
        "-shared",
        "-std=c++17",
        "-fPIC",
        "-fopenmp",
        f"-I{pybind11.get_include()}",
        f"-I{sysconfig.get_paths()['include']}",
        f"-I{mujoco_dir / 'include'}",
        str(source),
        "-o",
        str(path),
        f"-L{mujoco_dir}",
        f"-l:{library.name}",
        f"-Wl,-rpath,{mujoco_dir}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            "C++ rollout 编译失败:\n" + result.stdout + result.stderr
        )
    spec = importlib.util.spec_from_file_location("_q1_rollout", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 C++ rollout 扩展: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def step_batch_cpp(
    model,
    datas,
    actions: np.ndarray,
    pos_act_ids: np.ndarray,
    default_joint: np.ndarray,
    body_ids: np.ndarray,
    steps: int = 1,
    threads: int = 1,
    action_scale: float = ACTION_SCALE,
) -> dict[str, np.ndarray]:
    """Advance independent MjData objects with the real MuJoCo C API."""
    if not isinstance(model, mujoco.MjModel):
        raise TypeError("model 必须为 mujoco.MjModel")
    if not isinstance(datas, (list, tuple)) or not all(
        isinstance(data, mujoco.MjData) for data in datas
    ):
        raise TypeError("datas 必须为 mujoco.MjData 列表")
    if len(datas) < 1 or steps < 1 or threads < 1:
        raise ValueError("datas/steps/threads 必须为正数")
    actions = np.ascontiguousarray(actions, dtype=np.float64)
    default_joint = np.ascontiguousarray(default_joint, dtype=np.float64)
    pos_act_ids = np.ascontiguousarray(pos_act_ids, dtype=np.int32)
    body_ids = np.ascontiguousarray(body_ids, dtype=np.int32)
    nenv = len(datas)
    if actions.shape != (nenv, ACT_DIM):
        raise ValueError(f"actions 必须为 ({nenv},{ACT_DIM})，实际 {actions.shape}")
    if default_joint.shape != (ACT_DIM,) or pos_act_ids.shape != (ACT_DIM,):
        raise ValueError("default_joint/pos_act_ids 必须为 (22,)")
    if body_ids.ndim != 1 or body_ids.size < 1:
        raise ValueError("body_ids 必须为非空一维数组")
    if body_ids.min() < 0 or body_ids.max() >= model.nbody:
        raise ValueError("body_ids 超出模型 body 范围")
    if pos_act_ids.min() < 0 or pos_act_ids.max() >= model.nu:
        raise ValueError("pos_act_ids 超出模型 actuator 范围")

    qpos = np.empty((nenv, model.nq), dtype=np.float64)
    qvel = np.empty((nenv, model.nv), dtype=np.float64)
    xpos = np.empty((nenv, body_ids.size, 3), dtype=np.float64)
    xquat = np.empty((nenv, body_ids.size, 4), dtype=np.float64)
    module = _load_extension()
    module.step_batch(
        int(model._address),
        [int(data._address) for data in datas],
        actions,
        default_joint,
        pos_act_ids,
        body_ids,
        float(action_scale),
        int(steps),
        int(threads),
        qpos,
        qvel,
        xpos,
        xquat,
    )
    return {"qpos": qpos, "qvel": qvel, "xpos": xpos, "xquat": xquat}
