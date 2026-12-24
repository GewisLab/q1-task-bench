#include <mujoco/mujoco.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

void step_control_batch(
    std::uintptr_t model_address,
    const std::vector<std::uintptr_t>& data_addresses,
    py::array_t<double, py::array::c_style | py::array::forcecast> targets,
    py::array_t<int, py::array::c_style | py::array::forcecast> pos_act_ids,
    py::array_t<int, py::array::c_style | py::array::forcecast> body_ids,
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> robot_geom_mask,
    double force_threshold_sq,
    int threads,
    py::array_t<double, py::array::c_style | py::array::forcecast> qpos_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> qvel_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> qacc_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> xpos_out,
    py::array_t<double, py::array::c_style | py::array::forcecast> xquat_out,
    py::array_t<int, py::array::c_style | py::array::forcecast> contact_count_out,
    py::array_t<int, py::array::c_style | py::array::forcecast> nefc_out,
    py::array_t<int, py::array::c_style | py::array::forcecast> solver_niter_out,
    py::array_t<int, py::array::c_style | py::array::forcecast> self_hits_out) {
    auto* model = reinterpret_cast<mjModel*>(model_address);
    if (model == nullptr) {
        throw std::invalid_argument("model pointer is null");
    }
    const int nenv = static_cast<int>(data_addresses.size());
    const int num_actuators = static_cast<int>(pos_act_ids.shape(0));
    const int body_count = static_cast<int>(body_ids.shape(0));
    if (nenv < 1 || threads < 1 || num_actuators < 1 ||
        targets.ndim() != 3 || targets.shape(0) != nenv ||
        targets.shape(2) != num_actuators || targets.shape(1) < 1) {
        throw std::invalid_argument("invalid batch/control target shape");
    }
    const int steps = static_cast<int>(targets.shape(1));
    if (qpos_out.shape(0) != nenv || qpos_out.shape(1) != model->nq ||
        qvel_out.shape(0) != nenv || qvel_out.shape(1) != model->nv ||
        qacc_out.shape(0) != nenv || qacc_out.shape(1) != model->nv ||
        xpos_out.shape(0) != nenv || xpos_out.shape(1) != body_count ||
        xpos_out.shape(2) != 3 || xquat_out.shape(0) != nenv ||
        xquat_out.shape(1) != body_count || xquat_out.shape(2) != 4 ||
        contact_count_out.shape(0) != nenv || nefc_out.shape(0) != nenv ||
        solver_niter_out.shape(0) != nenv || self_hits_out.shape(0) != nenv) {
        throw std::invalid_argument("output shape mismatch");
    }
    if (robot_geom_mask.size() != static_cast<py::ssize_t>(model->ngeom)) {
        throw std::invalid_argument("robot geom mask size mismatch");
    }

    const double* target_data = targets.data();
    const int* actuator_ids = pos_act_ids.data();
    const int* bodies = body_ids.data();
    const std::uint8_t* robot_mask = robot_geom_mask.data();
    double* qpos_data = qpos_out.mutable_data();
    double* qvel_data = qvel_out.mutable_data();
    double* qacc_data = qacc_out.mutable_data();
    double* xpos_data = xpos_out.mutable_data();
    double* xquat_data = xquat_out.mutable_data();
    int* contact_count_data = contact_count_out.mutable_data();
    int* nefc_data = nefc_out.mutable_data();
    int* solver_niter_data = solver_niter_out.mutable_data();
    int* self_hits_data = self_hits_out.mutable_data();

    for (int index = 0; index < num_actuators; ++index) {
        if (actuator_ids[index] < 0 || actuator_ids[index] >= model->nu) {
            throw std::invalid_argument("actuator index out of range");
        }
    }
    for (int index = 0; index < body_count; ++index) {
        if (bodies[index] < 0 || bodies[index] >= model->nbody) {
            throw std::invalid_argument("body index out of range");
        }
    }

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
        int self_hits = 0;
        for (int step = 0; step < steps; ++step) {
            mju_zero(data->ctrl, model->nu);
            const double* step_targets = target_data +
                (static_cast<py::ssize_t>(env) * steps + step) * num_actuators;
            for (int actuator = 0; actuator < num_actuators; ++actuator) {
                data->ctrl[actuator_ids[actuator]] = step_targets[actuator];
            }
            mj_step(model, data);
            if (step >= steps - 4 && data->ncon > 0) {
                for (int contact = 0; contact < data->ncon; ++contact) {
                    const int geom1 = data->contact[contact].geom1;
                    const int geom2 = data->contact[contact].geom2;
                    if (!robot_mask[geom1] || !robot_mask[geom2]) {
                        continue;
                    }
                    mjtNum force[6];
                    mj_contactForce(model, data, contact, force);
                    const double norm_sq = force[0] * force[0] +
                        force[1] * force[1] + force[2] * force[2];
                    if (norm_sq > force_threshold_sq) {
                        ++self_hits;
                        break;
                    }
                }
            }
        }
        for (int index = 0; index < model->nq; ++index) {
            qpos_data[static_cast<py::ssize_t>(env) * model->nq + index] = data->qpos[index];
        }
        for (int index = 0; index < model->nv; ++index) {
            qvel_data[static_cast<py::ssize_t>(env) * model->nv + index] = data->qvel[index];
            qacc_data[static_cast<py::ssize_t>(env) * model->nv + index] = data->qacc[index];
        }
        for (int body = 0; body < body_count; ++body) {
            const int body_id = bodies[body];
            for (int axis = 0; axis < 3; ++axis) {
                xpos_data[(static_cast<py::ssize_t>(env) * body_count + body) * 3 + axis] =
                    data->xpos[body_id * 3 + axis];
            }
            for (int axis = 0; axis < 4; ++axis) {
                xquat_data[(static_cast<py::ssize_t>(env) * body_count + body) * 4 + axis] =
                    data->xquat[body_id * 4 + axis];
            }
        }
        contact_count_data[env] = data->ncon;
        nefc_data[env] = data->nefc;
        solver_niter_data[env] = data->solver_niter[0];
        self_hits_data[env] = self_hits;
    }
}

}  // namespace

PYBIND11_MODULE(_q1_rollout, module) {
    module.def("step_control_batch", &step_control_batch);
}
