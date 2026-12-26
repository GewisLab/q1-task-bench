import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest
from q1_ascend.envs.q1_model import XML, build_q1_model
from q1_ascend.physics.fp64_oracle import FPOracle, _solve_limit_qp


@pytest.fixture(scope="module")
def reference():
    model = build_q1_model(XML)
    contact_disabled = copy.deepcopy(model)
    contact_disabled.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return model, contact_disabled, FPOracle(model)


def _golden(frame):
    root = Path(__file__).resolve().parents[3]
    path = root / "reports/gpu_precision_replay_2026-12-24/dynamics/seed_42/policy_native_mujoco_500.npz"
    with np.load(path, allow_pickle=False) as data:
        return data["qpos"][frame, 0], data["qvel"][frame, 0], data["action"][frame, 0]


def _reference_control(model, oracle, qpos, qvel, action):
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    target = oracle.default_joint + 0.25 * action
    for _ in range(10):
        data.ctrl[:] = 0
        data.ctrl[oracle.actuator_ids] = target
        mujoco.mj_step(model, data)
    return data


def _assert_result(result, expected, atol=1e-8):
    np.testing.assert_allclose(result.qacc, expected.qacc, atol=atol, rtol=0)
    np.testing.assert_allclose(result.qvel, expected.qvel, atol=atol, rtol=0)
    np.testing.assert_allclose(result.qpos, expected.qpos, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.qfrc_constraint, expected.qfrc_constraint, atol=atol, rtol=0)


def test_fp64_oracle_matches_without_limits(reference):
    _model, contact_disabled, oracle = reference
    qpos, qvel, action = _golden(10)
    oracle.reset(qpos, qvel)
    result = oracle.control_step(action)
    expected = _reference_control(contact_disabled, oracle, qpos, qvel, action)
    _assert_result(result, expected)
    assert result.limit_joint_ids.size == 0
    assert result.kkt_residual == 0


def test_fp64_oracle_matches_active_joint_limit(reference):
    _model, contact_disabled, oracle = reference
    qpos, qvel, action = _golden(201)
    oracle.reset(qpos, qvel)
    result = oracle.control_step(action)
    expected = _reference_control(contact_disabled, oracle, qpos, qvel, action)
    _assert_result(result, expected)
    assert result.limit_joint_ids.size >= 1
    assert expected.nefc >= 1
    assert result.kkt_residual < 1e-10


def test_fp64_oracle_matches_multiple_limits_and_force_saturation(reference):
    model, contact_disabled, oracle = reference
    qpos, qvel, action = _golden(201)
    qpos = qpos.copy()
    left_knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "left_knee_joint")
    right_knee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_knee_joint")
    qpos[model.jnt_qposadr[left_knee]] = model.jnt_range[left_knee, 1] + 0.05
    qpos[model.jnt_qposadr[right_knee]] = model.jnt_range[right_knee, 0] - 0.05
    action = np.full(22, 100.0)
    oracle.reset(qpos, qvel)
    result = oracle.control_step(action)
    expected = _reference_control(contact_disabled, oracle, qpos, qvel, action)
    _assert_result(result, expected)
    assert result.limit_joint_ids.size >= 2
    assert expected.nefc >= 2


def test_limit_qp_matches_analytic_single_constraint():
    force, residual = _solve_limit_qp(np.array([[4.0]]), np.array([-8.0]))
    np.testing.assert_allclose(force, [2.0], atol=1e-12)
    assert residual < 1e-12
    force, residual = _solve_limit_qp(np.array([[4.0]]), np.array([8.0]))
    np.testing.assert_allclose(force, [0.0], atol=1e-12)
    assert residual < 1e-12


def test_limit_qp_converges_for_ill_conditioned_spd_matrix():
    matrix = np.array([[1.4206004468343265, -0.17931281216827488], [-0.17931281216827488, 0.022742263516389676]])
    linear = np.array([-8.341402416646236, -6.6615995083515545])
    force, residual = _solve_limit_qp(matrix, linear)
    assert np.all(force >= 0)
    assert residual < 1e-8
    np.testing.assert_allclose(matrix @ force + linear, 0.0, atol=1e-8)


def test_fp64_oracle_skips_constraint_work_without_limits(reference):
    model, _contact_disabled, _oracle = reference
    oracle = FPOracle(model)
    qpos, qvel, action = _golden(10)
    oracle.reset(qpos, qvel)
    oracle.control_step(action)
    assert oracle.diagnostic_forward_count == 10
    assert oracle.constraint_forward_count == 0
    assert oracle.qp_count == 0
    assert oracle.linear_solve_count == 10


def test_fp64_oracle_rejects_invalid_state(reference):
    model, _contact_disabled, _oracle = reference
    oracle = FPOracle(model)
    with pytest.raises(ValueError, match="形状"):
        oracle.reset(np.zeros(28), np.zeros(28))
    with pytest.raises(ValueError, match="有限"):
        oracle.reset(np.full(29, np.nan), np.zeros(28))
    with pytest.raises(RuntimeError, match="reset"):
        oracle.control_step(np.zeros(22))
