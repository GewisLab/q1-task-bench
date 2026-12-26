import mujoco
import numpy as np
from q1_ascend.envs.q1_model import XML, build_q1_model
from q1_ascend.physics.config import ActuatorCfg, EntityCfg, Q1SpecCfg, SimulationCfg
from q1_ascend.physics.fp64_oracle import FPOracle


def test_config_builds_official_style_components():
    model = build_q1_model(XML)
    spec = Q1SpecCfg(XML).build(model)
    topology = EntityCfg().build(model)
    actuator = ActuatorCfg().build(model)
    simulation = SimulationCfg().build(model, topology)
    assert spec.nq == 29
    assert topology.num_bodies == 26
    assert actuator.default_joint.shape == (22,)
    assert isinstance(simulation, FPOracle)


def test_actuator_force_matches_mujoco():
    model = build_q1_model(XML)
    actuator = ActuatorCfg().build(model)
    rng = np.random.default_rng(7)
    qpos = np.zeros(29)
    qpos[3] = 1.0
    qpos[7:] = actuator.default_joint + rng.normal(scale=0.1, size=22)
    qvel = rng.normal(scale=0.2, size=28)
    target = actuator.default_joint + rng.normal(scale=0.05, size=22)
    force, saturated = actuator.force_numpy(qpos, qvel, target)
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = 0
    data.ctrl[actuator.actuator_ids] = target
    mujoco.mj_forward(model, data)
    expected = data.qfrc_actuator + data.qfrc_passive
    np.testing.assert_allclose(force, expected, atol=1e-12, rtol=0)
    assert saturated.shape == (22,)
