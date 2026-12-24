"""多进程 VecEnv：shared-memory 传 obs/act，Barrier 同步（无 pickle 开销）。

支持两种后处理位置：
- worker: 每个 worker 在自己的 NPU 上执行 native 后处理；
- main: worker 只写 packed 状态，主进程一次批量 H2D/NPU/D2H。
"""

from __future__ import annotations

import multiprocessing as mp
import uuid
from multiprocessing import shared_memory
from pathlib import Path
from threading import BrokenBarrierError

import numpy as np

CMD_RESET = 0
CMD_STEP = 1
CMD_STOP = 2

TERM_KEYS = (
    "root_pos",
    "root_ori",
    "body_pos",
    "body_ori",
    "body_lin_vel",
    "body_ang_vel",
    "action_rate",
    "joint_limit",
    "self_collision",
)
_CONSTANT_INPUTS = {"default_joint", "joint_lower", "joint_upper"}


def _packed_views(buffer: np.ndarray, shapes: dict[str, tuple[int, ...]]) -> dict[str, np.ndarray]:
    views = {}
    offset = 0
    for name, shape in shapes.items():
        count = int(np.prod(shape))
        views[name] = buffer[offset:offset + count].reshape(shape)
        offset += count
    if offset != buffer.size:
        raise ValueError("packed buffer 与 shape 定义不一致")
    return views


def worker_main(
    rank: int,
    nenv: int,
    num_envs: int,
    seed: int,
    obs_noise: bool,
    act_delay_max: int,
    start_mode: str,
    obs_name: str,
    rew_name: str,
    done_name: str,
    act_name: str,
    cmd_name: str,
    term_name: str,
    timeout_name: str,
    barrier,
    motion_library: str | None = None,
    motion_file: str | None = None,
    post_device: str | None = None,
    post_mode: str = "worker",
    post_input_name: str | None = None,
    post_reset_obs_name: str | None = None,
    post_noise_name: str | None = None,
    physics_backend: str = "python",
    cpp_threads: int = 8,
):
    from q1_ascend.contracts import ACT_DIM as NU
    from q1_ascend.contracts import OBS_DIM
    from q1_ascend.envs.tracking_env import Q1TrackingEnv
    from q1_ascend.kernels.native_ops import native_input_shapes

    env = Q1TrackingEnv(
        nenv=nenv,
        seed=seed + rank,
        obs_noise=obs_noise,
        act_delay_max=act_delay_max,
        start_mode=start_mode,
        motion_library=motion_library,
        motion_file=motion_file,
        post_device=post_device,
        physics_backend=physics_backend,
        cpp_threads=cpp_threads,
    )
    names = [
        obs_name,
        rew_name,
        done_name,
        act_name,
        cmd_name,
        term_name,
        timeout_name,
    ]
    if post_mode == "main":
        names.extend([post_input_name, post_reset_obs_name, post_noise_name])
    shms = [shared_memory.SharedMemory(name=name) for name in names if name is not None]
    obs_shm, rew_shm, done_shm, act_shm, cmd_shm, term_shm, timeout_shm = shms[:7]

    obs_all = np.ndarray((num_envs, OBS_DIM), np.float32, buffer=obs_shm.buf)
    rew_all = np.ndarray((num_envs,), np.float64, buffer=rew_shm.buf)
    done_all = np.ndarray((num_envs,), np.uint8, buffer=done_shm.buf)
    act_all = np.ndarray((num_envs, NU), np.float32, buffer=act_shm.buf)
    term_all = np.ndarray((len(TERM_KEYS), num_envs), np.float64, buffer=term_shm.buf)
    timeout_all = np.ndarray((num_envs,), np.uint8, buffer=timeout_shm.buf)
    cmd = np.ndarray((1,), np.int64, buffer=cmd_shm.buf)

    base = rank * nenv
    sl = slice(base, base + nenv)
    act = act_all[sl]

    post_input_views = None
    reset_obs = None
    noise = None
    if post_mode == "main":
        input_shapes = native_input_shapes(num_envs)
        input_size = sum(int(np.prod(shape)) for shape in input_shapes.values())
        input_buffer = np.ndarray((input_size,), np.float32, buffer=shms[7].buf)
        all_input_views = _packed_views(input_buffer, input_shapes)
        post_input_views = {}
        for name, view in all_input_views.items():
            post_input_views[name] = view if name in _CONSTANT_INPUTS else view[sl]
        if rank == 0:
            post_input_views["default_joint"][:] = env.default_joint
            post_input_views["joint_lower"][:] = env.joint_ranges[:, 0]
            post_input_views["joint_upper"][:] = env.joint_ranges[:, 1]
        reset_obs = np.ndarray((num_envs, OBS_DIM), np.float32, buffer=shms[8].buf)
        noise = np.ndarray((num_envs, OBS_DIM), np.float32, buffer=shms[9].buf)

    try:
        while True:
            barrier.wait(timeout=180)
            command = int(cmd[0])
            if command == CMD_STOP:
                break
            if command == CMD_RESET:
                env.reset_all()
                obs_all[sl] = env._obs()
            else:
                if post_mode == "main":
                    _, _, dones, info = env.step(
                        np.array(act),
                        defer_postprocess=True,
                        npu_input_views=post_input_views,
                        reset_obs_out=reset_obs[sl],
                        noise_out=noise[sl],
                    )
                else:
                    obs, rewards, dones, info = env.step(np.array(act))
                    obs_all[sl] = obs
                    rew_all[sl] = rewards
                    for ti, key in enumerate(TERM_KEYS):
                        term_all[ti, sl] = info["terms"][key]
                done_all[sl] = dones.astype(np.uint8)
                timeout_all[sl] = info.get(
                    "time_outs", np.zeros_like(dones)
                ).astype(np.uint8)
            barrier.wait(timeout=180)
    finally:
        for shm in shms:
            shm.close()


class MultiProcessVecEnv:
    def __init__(
        self,
        num_envs: int,
        num_workers: int,
        seed: int = 0,
        obs_noise: bool = False,
        act_delay_max: int = 0,
        start_mode: str = "uniform",
        motion_library: str | None = None,
        motion_file: str | None = None,
        post_devices: list[str] | None = None,
        post_mode: str = "worker",
        physics_backend: str = "python",
        cpp_threads: int = 8,
    ):
        if num_envs < 1 or num_workers < 1 or num_envs % num_workers != 0:
            raise ValueError("num_envs 必须能被正整数 num_workers 整除")
        if post_mode not in {"worker", "main"}:
            raise ValueError("post_mode 必须为 worker 或 main")
        if physics_backend not in {"python", "cpp"}:
            raise ValueError("physics_backend 必须为 python 或 cpp")
        if cpp_threads < 1:
            raise ValueError("cpp_threads 必须 >= 1")
        from q1_ascend.contracts import ACT_DIM as NU
        from q1_ascend.contracts import OBS_DIM
        from q1_ascend.envs.q1_model import MOTION, validate_motion_file

        if motion_file is not None and not Path(motion_file).is_file():
            raise FileNotFoundError(f"motion 文件不存在: {motion_file}")
        if motion_library is not None and not Path(motion_library).exists():
            raise FileNotFoundError(f"动作库不存在: {motion_library}")
        if motion_library is None:
            validate_motion_file(motion_file or MOTION)
        if post_mode == "worker" and post_devices is not None and len(post_devices) != num_workers:
            raise ValueError("worker 后处理模式要求 post_devices 数量等于 num_workers")
        if post_mode == "main":
            if post_devices is None or len(post_devices) != 1:
                raise ValueError("main 后处理模式需要一个 post_device")
            if not post_devices[0].startswith("npu"):
                raise ValueError("main 后处理模式当前仅支持 NPU")

        self.num_envs = num_envs
        self.num_workers = num_workers
        self.nenv_per_worker = num_envs // num_workers
        self.post_mode = post_mode
        self.post_device = post_devices[0] if post_mode == "main" else None
        self.ctx = mp.get_context("spawn")

        tag = uuid.uuid4().hex[:8]
        shapes = {
            "obs": ((num_envs, OBS_DIM), np.float32),
            "rew": ((num_envs,), np.float64),
            "done": ((num_envs,), np.uint8),
            "act": ((num_envs, NU), np.float32),
            "cmd": ((1,), np.int64),
            "terms": ((len(TERM_KEYS), num_envs), np.float64),
            "timeouts": ((num_envs,), np.uint8),
        }
        self._shms = {}
        for key, (shape, dtype) in shapes.items():
            self._shms[key] = shared_memory.SharedMemory(
                create=True,
                size=np.zeros(shape, dtype).nbytes,
                name=f"q1vec_{key}_{tag}",
            )
        self.obs = np.ndarray(shapes["obs"][0], np.float32, buffer=self._shms["obs"].buf)
        self.rew = np.ndarray(shapes["rew"][0], np.float64, buffer=self._shms["rew"].buf)
        self.done = np.ndarray(shapes["done"][0], np.uint8, buffer=self._shms["done"].buf)
        self.act = np.ndarray(shapes["act"][0], np.float32, buffer=self._shms["act"].buf)
        self.cmd = np.ndarray(shapes["cmd"][0], np.int64, buffer=self._shms["cmd"].buf)
        self.terms = np.ndarray(
            shapes["terms"][0], np.float64, buffer=self._shms["terms"].buf
        )
        self.timeouts = np.ndarray(
            shapes["timeouts"][0], np.uint8, buffer=self._shms["timeouts"].buf
        )

        self._post_input_views = None
        self._post_reset_obs = None
        self._post_noise = None
        if post_mode == "main":
            from q1_ascend.kernels.native_ops import (
                native_input_shapes,
                native_output_shapes,
            )

            input_shapes = native_input_shapes(num_envs)
            input_size = sum(int(np.prod(shape)) for shape in input_shapes.values())
            self._shms["post_input"] = shared_memory.SharedMemory(
                create=True, size=input_size * 4, name=f"q1vec_post_input_{tag}"
            )
            self._shms["post_reset_obs"] = shared_memory.SharedMemory(
                create=True,
                size=num_envs * OBS_DIM * 4,
                name=f"q1vec_post_reset_obs_{tag}",
            )
            self._shms["post_noise"] = shared_memory.SharedMemory(
                create=True,
                size=num_envs * OBS_DIM * 4,
                name=f"q1vec_post_noise_{tag}",
            )
            input_buffer = np.ndarray(
                (input_size,), np.float32, buffer=self._shms["post_input"].buf
            )
            self._post_input_views = _packed_views(input_buffer, input_shapes)
            self._post_reset_obs = np.ndarray(
                (num_envs, OBS_DIM), np.float32, buffer=self._shms["post_reset_obs"].buf
            )
            self._post_noise = np.ndarray(
                (num_envs, OBS_DIM), np.float32, buffer=self._shms["post_noise"].buf
            )

            import torch
            import torch_npu  # noqa: F401

            output_shapes = native_output_shapes(num_envs)
            output_size = sum(int(np.prod(shape)) for shape in output_shapes.values())
            self._npu_packed_input = torch.empty(
                input_size, dtype=torch.float32, device=self.post_device
            )
            self._npu_inputs = {}
            offset = 0
            for name, shape in input_shapes.items():
                count = int(np.prod(shape))
                self._npu_inputs[name] = self._npu_packed_input[
                    offset:offset + count
                ].view(shape)
                offset += count
            self._npu_packed_output = torch.empty(
                output_size, dtype=torch.float32, device=self.post_device
            )
            self._npu_outputs = {}
            offset = 0
            for name, shape in output_shapes.items():
                count = int(np.prod(shape))
                self._npu_outputs[name] = self._npu_packed_output[
                    offset:offset + count
                ].view(shape)
                offset += count
            self._post_output_buffer = np.empty(output_size, dtype=np.float32)
            self._post_output_views = _packed_views(
                self._post_output_buffer, output_shapes
            )

        self.barrier = self.ctx.Barrier(num_workers + 1)
        worker_post_devices = None if post_mode == "main" else post_devices
        self.procs = [
            self.ctx.Process(
                target=worker_main,
                args=(
                    rank,
                    self.nenv_per_worker,
                    num_envs,
                    seed,
                    obs_noise,
                    act_delay_max,
                    start_mode,
                    self._shms["obs"].name,
                    self._shms["rew"].name,
                    self._shms["done"].name,
                    self._shms["act"].name,
                    self._shms["cmd"].name,
                    self._shms["terms"].name,
                    self._shms["timeouts"].name,
                    self.barrier,
                    motion_library,
                    motion_file,
                    worker_post_devices[rank] if worker_post_devices else None,
                    post_mode,
                    self._shms["post_input"].name if post_mode == "main" else None,
                    self._shms["post_reset_obs"].name if post_mode == "main" else None,
                    self._shms["post_noise"].name if post_mode == "main" else None,
                    physics_backend,
                    cpp_threads,
                ),
                daemon=True,
            )
            for rank in range(num_workers)
        ]
        for process in self.procs:
            process.start()

    def _run(self, command: int) -> None:
        self.cmd[0] = command
        if command != CMD_STOP:
            dead = [process.pid for process in self.procs if not process.is_alive()]
            if dead:
                raise RuntimeError(f"VecEnv worker 已退出: {dead}")
        try:
            self.barrier.wait(timeout=60)
            if command != CMD_STOP:
                self.barrier.wait(timeout=60)
        except BrokenBarrierError as exc:
            raise RuntimeError("VecEnv Barrier 损坏，worker 可能初始化失败") from exc

    def _postprocess_main(self) -> None:
        import torch

        from q1_ascend.kernels.native_ops import native_step_ops_npu

        input_flat = np.ndarray(
            (self._npu_packed_input.numel(),),
            np.float32,
            buffer=self._shms["post_input"].buf,
        )
        self._npu_packed_input.copy_(torch.from_numpy(input_flat))
        native_step_ops_npu(self._npu_inputs, out=self._npu_outputs)
        self._post_output_buffer[:] = self._npu_packed_output.cpu().numpy()
        self.obs[:] = self._post_output_views["obs"]
        self.obs += self._post_noise
        self.rew[:] = self._post_output_views["reward"]
        self.terms[:] = self._post_output_views["terms"].T
        finished = self.done.astype(bool)
        self.obs[finished] = self._post_reset_obs[finished]

    def reset(self) -> np.ndarray:
        self._run(CMD_RESET)
        return self.obs.copy()

    def step(self, actions: np.ndarray):
        self.act[:] = actions
        self._run(CMD_STEP)
        if self.post_mode == "main":
            self._postprocess_main()
        info = {
            "terms": {
                key: float(self.terms[index].mean())
                for index, key in enumerate(TERM_KEYS)
            },
            "time_outs": self.timeouts.astype(bool),
        }
        return self.obs.copy(), self.rew.copy(), self.done.astype(bool), info

    def close(self) -> None:
        try:
            if any(process.is_alive() for process in self.procs):
                self._run(CMD_STOP)
        except RuntimeError:
            for process in self.procs:
                if process.is_alive():
                    process.terminate()
        finally:
            for process in self.procs:
                process.join(timeout=10)
            for shm in self._shms.values():
                try:
                    shm.close()
                    shm.unlink()
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    import time

    env = MultiProcessVecEnv(num_envs=64, num_workers=4, seed=0)
    obs = env.reset()
    print("reset obs:", obs.shape, obs.dtype)
    acts = np.zeros((64, 22), dtype=np.float32)
    started = time.perf_counter()
    for _ in range(20):
        obs, rewards, dones, _ = env.step(acts)
    elapsed = (time.perf_counter() - started) / 20
    print(
        f"{elapsed * 1000:.1f} ms/global-step @64 envs/4 workers "
        f"-> {64 / elapsed:.0f} env-steps/s"
    )
    print("rew mean:", rewards.mean().round(3), "done:", dones.sum())
    env.close()
