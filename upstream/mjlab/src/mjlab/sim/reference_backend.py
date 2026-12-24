"""Real MuJoCo-C reference backend used to validate the protocol in tests."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from .backend import BackendCapabilities, DataView, ModelInfo


class MuJoCoCReferenceBackend:
    """Single-process batched wrapper around independent MuJoCo MjData objects."""

    def __init__(self, model: mujoco.MjModel, num_envs: int):
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self._model = model
        self.num_envs = num_envs
        self.device = "cpu"
        self.capabilities = BackendCapabilities(cuda_graph=False)
        self.model_info = ModelInfo(
            nq=model.nq,
            nv=model.nv,
            nu=model.nu,
            nbody=model.nbody,
            njnt=model.njnt,
            timestep=float(model.opt.timestep),
            integrator=str(model.opt.integrator),
            solver=str(model.opt.solver),
        )
        self._datas = [mujoco.MjData(model) for _ in range(num_envs)]
        self.qpos = np.zeros((num_envs, model.nq), dtype=np.float64)
        self.qvel = np.zeros((num_envs, model.nv), dtype=np.float64)
        self.qacc = np.zeros((num_envs, model.nv), dtype=np.float64)
        self.ctrl = np.zeros((num_envs, model.nu), dtype=np.float64)
        self.xpos = np.zeros((num_envs, model.nbody, 3), dtype=np.float64)
        self.xquat = np.zeros((num_envs, model.nbody, 4), dtype=np.float64)
        self.cvel = np.zeros((num_envs, model.nbody, 6), dtype=np.float64)
        self.xfrc_applied = np.zeros((num_envs, model.nbody, 6), dtype=np.float64)
        self.ncon = np.zeros((num_envs,), dtype=np.int32)
        self.nefc = np.zeros((num_envs,), dtype=np.int32)
        self.solver_niter = np.zeros((num_envs,), dtype=np.int32)
        self.sensordata = np.zeros((num_envs, model.nsensordata), dtype=np.float64)
        self._sync()

    def _indices(self, env_ids: Any | None) -> range:
        if env_ids is None:
            return range(self.num_envs)
        indices = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        if indices.size and (indices.min() < 0 or indices.max() >= self.num_envs):
            raise IndexError("env_ids out of range")
        return (int(index) for index in indices)

    def _sync(self) -> None:
        for i, data in enumerate(self._datas):
            self.qpos[i] = data.qpos
            self.qvel[i] = data.qvel
            self.qacc[i] = data.qacc
            self.ctrl[i] = data.ctrl
            self.xpos[i] = data.xpos
            self.xquat[i] = data.xquat
            self.cvel[i] = data.cvel
            self.xfrc_applied[i] = data.xfrc_applied
            self.ncon[i] = data.ncon
            self.nefc[i] = data.nefc
            self.solver_niter[i] = data.solver_niter[0]
            self.sensordata[i] = data.sensordata

    def data_view(self) -> DataView:
        return self

    def step(self) -> None:
        for data in self._datas:
            mujoco.mj_step(self._model, data)
        self._sync()

    def forward(self) -> None:
        for data in self._datas:
            mujoco.mj_forward(self._model, data)
        self._sync()

    def reset(self, env_ids: Any | None = None) -> None:
        for i in self._indices(env_ids):
            data = self._datas[i]
            mujoco.mj_resetData(self._model, data)
            mujoco.mj_forward(self._model, data)
        self._sync()

    def write_state(
        self,
        *,
        qpos: Any | None = None,
        qvel: Any | None = None,
        ctrl: Any | None = None,
        xfrc_applied: Any | None = None,
    ) -> None:
        for i, data in enumerate(self._datas):
            if qpos is not None:
                data.qpos[:] = qpos[i]
            if qvel is not None:
                data.qvel[:] = qvel[i]
            if ctrl is not None:
                data.ctrl[:] = ctrl[i]
            if xfrc_applied is not None:
                data.xfrc_applied[:] = xfrc_applied[i]
        self.forward()

    def close(self) -> None:
        self._datas.clear()
