import mujoco
from q1_ascend.contracts import SIM_DT
from q1_ascend.envs.tracking_env import XML, build_q1_model


def test_native_model_matches_official_structure():
    model = build_q1_model(XML)
    assert model.nbody == 28
    assert model.ngeom == 73
    assert model.nu == 44
    assert model.nq == 29
    assert model.opt.timestep == SIM_DT
    assert model.opt.integrator == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    assert model.opt.iterations == 10
    assert model.opt.ls_iterations == 20
    assert model.opt.ccd_iterations == 500
    assert model.opt.disableflags == 0
