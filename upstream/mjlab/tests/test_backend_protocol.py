import importlib
import sys
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

_SRC = Path(__file__).parents[1] / "src" / "mjlab"
for _name, _path in (
    ("_q1_upstream_mjlab", _SRC),
    ("_q1_upstream_mjlab.sim", _SRC / "sim"),
):
    _module = types.ModuleType(_name)
    _module.__path__ = [str(_path)]
    sys.modules[_name] = _module

_backend = importlib.import_module("_q1_upstream_mjlab.sim.backend")
_reference = importlib.import_module("_q1_upstream_mjlab.sim.reference_backend")
BackendCapabilities = _backend.BackendCapabilities
PhysicsBackend = _backend.PhysicsBackend
UnsupportedCapabilityError = _backend.UnsupportedCapabilityError
require_capability = _backend.require_capability
MuJoCoCReferenceBackend = _reference.MuJoCoCReferenceBackend


def _model():
    return mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option timestep="0.002" integrator="implicitfast"/>
          <worldbody>
            <body pos="0 0 1">
              <freejoint/>
              <geom size="0.1"/>
              <body pos="0 0 -0.2">
                <joint name="hinge" type="hinge" axis="0 1 0"/>
                <geom size="0.05"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )


def test_reference_backend_satisfies_protocol():
    backend = MuJoCoCReferenceBackend(_model(), num_envs=2)
    try:
        assert isinstance(backend, PhysicsBackend)
        assert backend.model_info.nq == 8
        assert backend.model_info.nv == 7
        assert backend.data_view().qpos.shape == (2, 8)
    finally:
        backend.close()


def test_step_forward_reset_are_real_mujoco_operations():
    backend = MuJoCoCReferenceBackend(_model(), num_envs=2)
    try:
        qpos = backend.qpos.copy()
        qvel = backend.qvel.copy()
        qvel[:, 2] = -1.0
        backend.write_state(qpos=qpos, qvel=qvel)
        before = backend.qpos.copy()
        backend.step()
        assert not np.array_equal(before, backend.qpos)
        assert np.isfinite(backend.xpos).all()
        backend.reset(env_ids=[0])
        np.testing.assert_array_equal(backend.qpos[0], qpos[0])
        np.testing.assert_array_equal(backend.qvel[0], 0.0)
    finally:
        backend.close()


def test_unsupported_capability_is_explicit():
    backend = MuJoCoCReferenceBackend(_model(), num_envs=1)
    try:
        backend.capabilities = BackendCapabilities(cuda_graph=False)
        with pytest.raises(UnsupportedCapabilityError, match="cuda_graph"):
            require_capability(backend, "cuda_graph")
    finally:
        backend.close()
