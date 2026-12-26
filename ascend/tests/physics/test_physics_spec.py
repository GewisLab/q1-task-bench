import pytest
from q1_ascend.envs.q1_model import XML, build_q1_model
from q1_ascend.physics.capabilities import (
    NO_CONTACT_CAPABILITIES,
    NPU_NO_CONTACT_CAPABILITIES,
    OFFICIAL_MUJOCO_CAPABILITIES,
)
from q1_ascend.physics.spec import Q1Spec


def test_q1_spec_fingerprint_is_stable():
    model = build_q1_model(XML)
    spec = Q1Spec.from_model(model, XML)
    assert spec.fingerprint() == Q1Spec.from_model(model, XML).fingerprint()
    assert spec.nq == 29 and spec.nv == 28
    assert len(spec.body_ids) == 26
    assert spec.integrator == "IMPLICITFAST"
    assert spec.solver == "NEWTON"
    assert len(spec.xml_sha256) == 64


def test_capabilities_reject_unsupported_features_explicitly():
    with pytest.raises(NotImplementedError, match="contact"):
        NO_CONTACT_CAPABILITIES.require("contact")
    with pytest.raises(NotImplementedError, match="friction"):
        NO_CONTACT_CAPABILITIES.require("friction")
    assert OFFICIAL_MUJOCO_CAPABILITIES.contact
    assert NO_CONTACT_CAPABILITIES.joint_limits
    assert NO_CONTACT_CAPABILITIES.dtypes == ("float64",)
    assert NO_CONTACT_CAPABILITIES.devices == ("cpu",)
    assert NPU_NO_CONTACT_CAPABILITIES.dtypes == ("float32",)
    assert NPU_NO_CONTACT_CAPABILITIES.devices == ("npu",)
