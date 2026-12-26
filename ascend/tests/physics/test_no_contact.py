from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from q1_ascend.envs.q1_model import XML, build_q1_model
from q1_ascend.envs.tracking_env import Q1TrackingEnv
from q1_ascend.physics.no_contact import NoContactStepper
from q1_ascend.physics.operators import explicit_integrate_positions_npu
from q1_ascend.physics.topology import Q1Topology

pytestmark = pytest.mark.npu


@pytest.fixture(scope="module")
def reference():
    env = Q1TrackingEnv(nenv=1, seed=0, joint_noise=0, start_mode="start")
    model = build_q1_model(XML)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    try:
        yield env, model, Q1Topology.from_model(model, tuple(env.all_body_ids))
    finally:
        env.close()


def _golden_state(frame=10):
    root = Path(__file__).resolve().parents[3]
    path = root / "reports/gpu_precision_replay_2026-12-24/dynamics/seed_42/policy_native_mujoco_500.npz"
    with np.load(path, allow_pickle=False) as data:
        return data["qpos"][frame, 0], data["qvel"][frame, 0], data["action"][frame, 0]


def _mujoco_substep(env, model, qpos, qvel, target):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = 0
    data.ctrl[env.pos_act_ids] = target
    mujoco.mj_step(model, data)
    return data


def test_no_contact_substep_matches_implicitfast(reference):
    env, model, topology = reference
    qpos, qvel, action = _golden_state()
    stepper = NoContactStepper(model, topology)
    stepper.reset(
        torch.from_numpy(qpos[None].astype(np.float32)).to("npu:0"),
        torch.from_numpy(qvel[None].astype(np.float32)).to("npu:0"),
    )
    target = env.default_joint + 0.25 * action
    qacc = stepper.substep(torch.from_numpy(target[None].astype(np.float32)).to("npu:0"))
    assert stepper.last_qacc_smooth is not None and stepper.last_qacc_implicit is not None
    assert torch.isfinite(stepper.last_qacc_smooth).all()
    assert torch.isfinite(stepper.last_qacc_implicit).all()
    expected = _mujoco_substep(env, model, qpos, qvel, target)
    np.testing.assert_allclose(qacc.cpu().numpy()[0], expected.qacc, atol=5e-4, rtol=1e-4)
    np.testing.assert_allclose(stepper.qvel.cpu().numpy()[0], expected.qvel, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(stepper.qpos.cpu().numpy()[0], expected.qpos, atol=2e-7, rtol=1e-5)


def test_no_contact_free_fall_uses_semi_implicit_velocity(reference):
    _env, model, topology = reference
    stepper = NoContactStepper(model, topology)
    qpos = np.zeros((1, 29), dtype=np.float32)
    qpos[0, 2] = 1.0
    qpos[0, 3] = 1.0
    qpos[0, 7:] = stepper.default_joint.cpu().numpy()
    stepper.reset(torch.from_numpy(qpos).to("npu:0"), torch.zeros((1, 28), device="npu:0"))
    stepper.substep(stepper.default_joint[None])
    np.testing.assert_allclose(stepper.qvel.cpu().numpy()[0, 2], -9.81 * stepper.dt, atol=2e-6)
    np.testing.assert_allclose(stepper.qpos.cpu().numpy()[0, 2], 1.0 - 9.81 * stepper.dt**2, atol=1e-8)


def test_position_integration_uses_local_angular_velocity():
    qpos = torch.zeros((1, 29), device="npu:0")
    qpos[0, 3] = 1.0
    qvel = torch.zeros((1, 28), device="npu:0")
    qvel[0, 5] = 1.0
    result = explicit_integrate_positions_npu(qpos, qvel, 0.1).cpu().numpy()[0]
    expected = np.array([np.cos(0.05), 0.0, 0.0, np.sin(0.05)])
    np.testing.assert_allclose(result[3:7], expected, atol=1e-7)


def test_no_contact_control_step_matches_twenty_steps(reference):
    env, model, topology = reference
    root = Path(__file__).resolve().parents[3]
    with np.load(root / "reports/gpu_precision_replay_2026-12-24/dynamics/seed_42/policy_native_mujoco_500.npz", allow_pickle=False) as data:
        qpos, qvel = data["qpos"][0, 0], data["qvel"][0, 0]
        actions = data["action"][:20, 0]
    stepper = NoContactStepper(model, topology)
    stepper.reset(
        torch.from_numpy(qpos[None].astype(np.float32)).to("npu:0"),
        torch.from_numpy(qvel[None].astype(np.float32)).to("npu:0"),
    )
    expected = mujoco.MjData(model)
    expected.qpos[:] = qpos
    expected.qvel[:] = qvel
    for action in actions:
        stepper.control_step(torch.from_numpy(action[None].astype(np.float32)).to("npu:0"))
        target = env.default_joint + 0.25 * action
        for _ in range(10):
            expected.ctrl[:] = 0
            expected.ctrl[env.pos_act_ids] = target
            mujoco.mj_step(model, expected)
    np.testing.assert_allclose(stepper.qvel.cpu().numpy()[0], expected.qvel, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(stepper.qpos.cpu().numpy()[0], expected.qpos, atol=1e-5, rtol=1e-4)
    assert expected.ncon == 0


def test_no_contact_substep_matches_active_joint_limit(reference):
    env, model, topology = reference
    root = Path(__file__).resolve().parents[3]
    with np.load(root / "reports/gpu_precision_replay_2026-12-24/dynamics/seed_42/policy_native_mujoco_500.npz", allow_pickle=False) as data:
        qpos, qvel, action = (data[name][201, 0] for name in ("qpos", "qvel", "action"))
    stepper = NoContactStepper(model, topology)
    stepper.reset(
        torch.from_numpy(qpos[None].astype(np.float32)).to("npu:0"),
        torch.from_numpy(qvel[None].astype(np.float32)).to("npu:0"),
    )
    target = env.default_joint + 0.25 * action
    qacc = stepper.substep(torch.from_numpy(target[None].astype(np.float32)).to("npu:0"))
    assert stepper.last_qacc_smooth is not None and stepper.last_qacc_implicit is not None
    assert torch.isfinite(stepper.last_qacc_smooth).all()
    assert torch.isfinite(stepper.last_qacc_implicit).all()
    expected = _mujoco_substep(env, model, qpos, qvel, target)
    np.testing.assert_allclose(qacc.cpu().numpy()[0], expected.qacc, atol=2e-3, rtol=1e-4)
    np.testing.assert_allclose(stepper.qvel.cpu().numpy()[0], expected.qvel, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(stepper.qpos.cpu().numpy()[0], expected.qpos, atol=2e-7, rtol=1e-5)
    assert stepper.last_limit_joint_ids.size >= 1
    assert stepper.last_kkt_residual < 1e-8


def test_no_contact_rejects_invalid_inputs(reference):
    _env, model, topology = reference
    with pytest.raises(ValueError, match="mass_backend"):
        NoContactStepper(model, topology, mass_backend="invalid")
    stepper = NoContactStepper(model, topology)
    with pytest.raises(RuntimeError, match="reset"):
        stepper.substep(torch.zeros((1, 22), device="npu:0"))
    with pytest.raises(ValueError, match="批次不能为空|非空"):
        stepper.reset(torch.zeros((0, 29), device="npu:0"), torch.zeros((0, 28), device="npu:0"))
    qpos = torch.zeros((1, 29), device="npu:0")
    qpos[0, 3] = 1.0
    qpos[0, 7:] = stepper.default_joint
    stepper.reset(qpos, torch.zeros((1, 28), device="npu:0"))
    previous_qpos = stepper.qpos.clone()
    previous_qvel = stepper.qvel.clone()
    target = stepper.default_joint[None].clone()
    target[0, 0] = float("nan")
    with pytest.raises(ValueError, match="target 必须有限"):
        stepper.substep(target)
    assert torch.equal(stepper.qpos, previous_qpos)
    assert torch.equal(stepper.qvel, previous_qvel)
