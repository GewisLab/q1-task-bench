import numpy as np
from q1_ascend.contracts import (
    ACT_DIM,
    BODY_NAMES,
    JOINT_ORDER,
    OBS_DIM,
    validate_action,
    validate_joint_order,
    validate_observation,
)


def test_q1_contracts():
    assert len(JOINT_ORDER) == ACT_DIM == 22
    assert len(BODY_NAMES) == 14
    validate_joint_order(JOINT_ORDER)
    validate_observation(np.zeros((2, OBS_DIM), dtype=np.float32))
    validate_action(np.zeros((2, ACT_DIM), dtype=np.float32))


def test_contract_rejects_bad_shape_and_nan():
    try:
        validate_observation(np.zeros((1, 118), dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("错误观测维度应被拒绝")
    try:
        validate_action(np.full((1, ACT_DIM), np.nan, dtype=np.float32))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN 动作应被拒绝")
