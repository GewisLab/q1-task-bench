# q1-task-bench

Task definitions, motion datasets and a unified benchmark for the **Q1 (QYRO Q1) humanoid**.

> 中文文档见 [README.md](README.md)（AtomGit 主仓库默认中文）。

**Everything is Q1**: 22 DOF (legs 6×2 + arms 4×2 + waist 2), 26 links, 88 cm / 16 kg. MJCF/URDF assets come from the official QYRO repositories (referenced, not redistributed).

## Role

This repository is the **tasks, data and heterogeneous-execution hub** of the GewisLab Q1 stack:

```text
PrimebotTech/primebot_rl_mjlab  ← official Q1 tasks, assets and precision reference
            │
            ▼
GewisLab/q1-task-bench          ← tasks / data / benchmark + Ascend training, inference, physics ops
            │
            ▼
GewisLab/q1-docker              ← reproducible images and runtime orchestration (separate repo)
```

`ascend/` contains Ascend-specific implementations; generic device abstraction, benchmark schema and parity tools are contributed upstream as small PRs.

## Layout

| Directory | Contents |
|---|---|
| `tasks/` | Q1 task definitions and configs |
| `datasets/` | Motion dataset manifests and conversion scripts |
| `benchmark/` | Unified benchmark protocol and metrics |
| `ascend/` | NPU/GPU runtime, PPO, Triton kernels, physics ops, CLI and tests |
| `reports/` | Accuracy, performance, audit and reproduction evidence |
| `docs/` | Architecture, adaptation and upstream contribution docs |
| `scripts/` | Repository-level utility scripts |

## Unified benchmark metrics

Aligned with mjlab's official `scripts/benchmarks/generate_report.py`:

| Metric | Meaning | Unit | Direction |
|---|---|---|---|
| `success_rate` | Episode success rate (no termination triggered) | % | higher |
| `mpkpe` | Mean Per-Keypoint Position Error | m | lower |
| `r_mpkpe` | Root-aligned MPKPE (global drift removed) | m | lower |
| `ee_pos_error` | End-effector position error | m | lower |
| `ee_ori_error` | End-effector orientation error | rad | lower |
| `joint_vel_error` | Joint velocity error | rad/s | lower |
| `env_steps_per_sec` | Training throughput (env-steps/s) | - | higher |
| `physics_steps_per_sec` | Physics simulation throughput (physics steps/s) | - | higher |

## Quick start

```bash
# 1. Prepare the official Q1 stack (upstream, no long-lived fork)
git clone https://atomgit.com/PrimebotTech/primebot_rl_mjlab.git
git clone https://atomgit.com/PrimebotTech/mjlab.git

# 2. Install the Ascend runtime
cd ascend
pip install -r requirements-native.txt
pip install --no-deps -e .
cd ..

# 3. Point to official assets (referenced, not copied)
export Q1_XML=/path/to/primebot_rl_mjlab/src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
export Q1_MOTION=/path/to/primebot_rl_mjlab/src/assets/motions/q1/q1_getUp.npz

# 4. NPU training: automatically calibrate worker count
q1-ascend-train --device npu:0 --num-envs 2304 --workers auto \
  --iterations 3000 --gae-backend triton

# 5. Evaluation / benchmark / physics ops
q1-ascend-eval --ckpt logs/training/<run>/model_3000.pt --device npu:0
q1-ascend-bench --backend native --checkpoint logs/training/<run>/model_3000.pt \
  --device npu:0 --num-envs 512 --iterations 50
q1-ascend-physics-bench --output reports/physics_benchmark.json
```

## Datasets

| Dataset | Format | Scale | License | Purpose |
|---|---|---|---|---|
| `challenge-2026/challenge_data` | LeRobot v2.1 | ~5TB (official) | CC-BY-SA-4.0 | Bimanual household manipulation |
| `night-da/primebot-motion-dataset` | LeRobot v3.0 | 852 frames / 2 episodes | Apache-2.0 | Data pipeline validation |
| QYRO official motion library | npz | getUp / lie | official terms | Tracking baseline |

See `datasets/README.md` for details.

## Upstream collaboration

- Issue/PR flow uses a **temporary fork**: `ag-cli repo fork` → modify → PR → delete fork after merge
- In progress: PrimebotTech/primebot_rl_mjlab#1 (device abstraction discussion) + PR#1

## License

Original code in this repository is Apache-2.0. Official Q1 assets (MJCF/URDF/motion) follow their own repository terms; this repository only references them and does not redistribute them.
