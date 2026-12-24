#include <mujoco/mujoco.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

void step_batch(
    std::uintptr_t model_address,
    const std::vector<std::uintptr_t>& data_addresses,
    py::array_t<double, py::array::c_style | py::array::forcecast> actions,
    py::array_t<double, py::array::c_style | py::array::forcecast> default_joint,
    py::array_t<int, py::array::c_style | py::array::forcecast> pos_act_ids,
    py::array_t<int, py::array::c_style | py::array::forcecast> body_ids,
    double action_scale,
    int steps,
    int threads,
    py::array_t<double, py::array::c_style | py::array::forcecast> qpos_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> qvel_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> xpos_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> xquat_out) {
    auto* model = reinterpret_cast<mjModel*>(model_address);
    if (model == nullptr) {
        throw std::invalid_argument("model pointer is null");
    }
    const int nenv = static_cast<int>(data_addresses.size());
    if (nenv < 1 || steps < 1 || threads < 1) {
        throw std::invalid_argument("nenv/steps/threads must be positive");
    }
    if (actions.shape(0) != nenv || actions.shape(1) != 22 ||
        default_joint.shape(0) != 22 || pos_act_ids.shape(0) != 22 ||
        qpos_out.shape(0) != nenv || qpos_out.shape(1) != model->nq ||
        qvel_out.shape(0) != nenv || qvel_out.shape(1) != model->nv ||
        xpos_out.shape(0) != nenv || xpos_out.shape(1) != body_ids.shape(0) ||
        xpos_out.shape(2) != 3 || xquat_out.shape(0) != nenv ||
        xquat_out.shape(1) != body_ids.shape(0) || xquat_out.shape(2) != 4) {
        throw std::invalid_argument("input/output shape mismatch");
    }
    const double* action_data = actions.data();
    const double* default_data = default_joint.data();
    const int* actuator_ids = pos_act_ids.data();
    const int* bodies = body_ids.data();
    const int body_count = static_cast<int>(body_ids.shape(0));
    if (model->nu < 22 || model->nq < 29 || model->nv < 28) {
        throw std::invalid_argument("model is too small for Q1 rollout");
    }
    for (int index = 0; index < 22; ++index) {
        if (actuator_ids[index] < 0 || actuator_ids[index] >= model->nu) {
            throw std::invalid_argument("actuator index out of range");
        }
    }
    for (int index = 0; index < body_count; ++index) {
        if (bodies[index] < 0 || bodies[index] >= model->nbody) {
            throw std::invalid_argument("body index out of range");
        }
    }

    double* qpos_data = qpos_out.mutable_data();
    double* qvel_data = qvel_out.mutable_data();
    double* xpos_data = xpos_out.mutable_data();
    double* xquat_data = xquat_out.mutable_data();

    std::vector<mjData*> datas;
    datas.reserve(nenv);
    for (const auto address : data_addresses) {
        auto* data = reinterpret_cast<mjData*>(address);
        if (data == nullptr) {
            throw std::invalid_argument("data pointer is null");
        }
        datas.push_back(data);
    }

    py::gil_scoped_release release;

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int env = 0; env < nenv; ++env) {
        auto* data = datas[env];
        for (int step = 0; step < steps; ++step) {
            mju_zero(data->ctrl, model->nu);
            for (int joint = 0; joint < 22; ++joint) {
                data->ctrl[actuator_ids[joint]] =
                    default_data[joint] + action_data[env * 22 + joint] * action_scale;
            }
            mj_step(model, data);
        }
        for (int index = 0; index < model->nq; ++index) {
            qpos_data[env * model->nq + index] = data->qpos[index];
        }
        for (int index = 0; index < model->nv; ++index) {
            qvel_data[env * model->nv + index] = data->qvel[index];
        }
        for (int body = 0; body < body_count; ++body) {
            const int body_id = bodies[body];
            for (int axis = 0; axis < 3; ++axis) {
                xpos_data[(env * body_count + body) * 3 + axis] =
                    data->xpos[body_id * 3 + axis];
            }
            for (int axis = 0; axis < 4; ++axis) {
                xquat_data[(env * body_count + body) * 4 + axis] =
                    data->xquat[body_id * 4 + axis];
            }
        }
    }
}

}  // namespace

PYBIND11_MODULE(_q1_rollout, module) {
    module.def("step_batch", &step_batch);
}
