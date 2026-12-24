"""多进程 VecEnv：shared-memory 传 obs/act，Barrier 同步（无 pickle 开销）。

架构：主进程（训练） <-> N 个 worker（各自持有一个 Q1TrackingEnv，内部批量仿真）。
吞吐实测（M3）：32-64 workers × 32-64 envs 是甜点区。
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

TERM_KEYS = ("root_pos", "root_ori", "body_pos", "body_ori",
             "body_lin_vel", "body_ang_vel", "action_rate",
             "joint_limit", "self_collision")


def worker_main(rank: int, nenv: int, num_envs: int, seed: int,
                obs_noise: bool, act_delay_max: int, start_mode: str,
                obs_name: str, rew_name: str, done_name: str, act_name: str,
                cmd_name: str, term_name: str, timeout_name: str, barrier,
                motion_library: str | None = None, motion_file: str | None = None,
                post_device: str | None = None):
    from q1_ascend.envs.tracking_env import NU, OBS_DIM, Q1TrackingEnv

    env = Q1TrackingEnv(nenv=nenv, seed=seed + rank,
                        obs_noise=obs_noise, act_delay_max=act_delay_max,
                        start_mode=start_mode, motion_library=motion_library,
                        motion_file=motion_file, post_device=post_device)
    shms = [shared_memory.SharedMemory(name=n) for n in
            (obs_name, rew_name, done_name, act_name, cmd_name, term_name, timeout_name)]
    obs_shm, rew_shm, done_shm, act_shm, cmd_shm, term_shm, timeout_shm = shms

    # 全量视图 + 本 worker 的行切片（rank * nenv 起始），各 worker 互不覆盖
    obs_all = np.ndarray((num_envs, OBS_DIM), np.float32, buffer=obs_shm.buf)
    rew_all = np.ndarray((num_envs,), np.float64, buffer=rew_shm.buf)
    done_all = np.ndarray((num_envs,), np.uint8, buffer=done_shm.buf)
    act_all = np.ndarray((num_envs, NU), np.float32, buffer=act_shm.buf)
    term_all = np.ndarray((len(TERM_KEYS), num_envs), np.float64, buffer=term_shm.buf)
    timeout_all = np.ndarray((num_envs,), np.uint8, buffer=timeout_shm.buf)
    cmd = np.ndarray((1,), np.int64, buffer=cmd_shm.buf)

    base = rank * nenv
    sl = slice(base, base + nenv)
    act = act_all[sl]          # 本 worker 的 action 子视图

    try:
        while True:
            barrier.wait(timeout=180)
            c = int(cmd[0])
            if c == CMD_STOP:
                break
            if c == CMD_RESET:
                env.reset_all()
                obs_all[sl] = env._obs()
            else:
                o, r, d, info = env.step(np.array(act))   # 拷贝后步进，避免与主进程写竞争
                obs_all[sl] = o
                rew_all[sl] = r
                done_all[sl] = d.astype(np.uint8)
                timeout_all[sl] = info.get("time_outs", np.zeros_like(d)).astype(np.uint8)
                for ti, k in enumerate(TERM_KEYS):
                    term_all[ti, sl] = info["terms"][k]
            barrier.wait(timeout=180)
    finally:
        for s in shms:
            s.close()


class MultiProcessVecEnv:
    def __init__(self, num_envs: int, num_workers: int, seed: int = 0,
                 obs_noise: bool = False, act_delay_max: int = 0,
                 start_mode: str = "uniform", motion_library: str | None = None,
                 motion_file: str | None = None,
                 post_devices: list[str] | None = None):
        assert num_envs % num_workers == 0, "num_envs 必须能被 num_workers 整除"
        from q1_ascend.envs.tracking_env import (
            MOTION,
            NU,
            OBS_DIM,
            validate_motion_file,
        )

        if motion_file is not None and not Path(motion_file).is_file():
            raise FileNotFoundError(f"motion 文件不存在: {motion_file}")
        if motion_library is not None and not Path(motion_library).exists():
            raise FileNotFoundError(f"动作库不存在: {motion_library}")
        if motion_library is None:
            validate_motion_file(motion_file or MOTION)
        if post_devices is not None and len(post_devices) != num_workers:
            raise ValueError("post_devices 数量必须等于 num_workers")

        self.num_envs = num_envs
        self.num_workers = num_workers
        self.nenv_per_worker = num_envs // num_workers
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
        for k, (shape, dtype) in shapes.items():
            self._shms[k] = shared_memory.SharedMemory(create=True, size=np.zeros(shape, dtype).nbytes,
                                                       name=f"q1vec_{k}_{tag}")
        self.obs = np.ndarray(shapes["obs"][0], np.float32, buffer=self._shms["obs"].buf)
        self.rew = np.ndarray(shapes["rew"][0], np.float64, buffer=self._shms["rew"].buf)
        self.done = np.ndarray(shapes["done"][0], np.uint8, buffer=self._shms["done"].buf)
        self.act = np.ndarray(shapes["act"][0], np.float32, buffer=self._shms["act"].buf)
        self.cmd = np.ndarray(shapes["cmd"][0], np.int64, buffer=self._shms["cmd"].buf)
        self.terms = np.ndarray(shapes["terms"][0], np.float64, buffer=self._shms["terms"].buf)
        self.timeouts = np.ndarray(shapes["timeouts"][0], np.uint8, buffer=self._shms["timeouts"].buf)

        self.barrier = self.ctx.Barrier(num_workers + 1)
        self.procs = [
            self.ctx.Process(target=worker_main,
                             args=(r, self.nenv_per_worker, num_envs, seed,
                                   obs_noise, act_delay_max, start_mode,
                                   self._shms["obs"].name, self._shms["rew"].name,
                                   self._shms["done"].name, self._shms["act"].name,
                                   self._shms["cmd"].name, self._shms["terms"].name,
                                   self._shms["timeouts"].name, self.barrier, motion_library,
                                   motion_file, post_devices[r] if post_devices is not None else None),
                             daemon=True)
            for r in range(num_workers)
        ]
        for p in self.procs:
            p.start()

    # ---- barrier 协议：主进程与 worker 每命令各 wait 两次 ----
    def _run(self, c: int) -> None:
        self.cmd[0] = c
        if c != CMD_STOP:
            dead = [p.pid for p in self.procs if not p.is_alive()]
            if dead:
                raise RuntimeError(f"VecEnv worker 已退出: {dead}")
        try:
            self.barrier.wait(timeout=60)   # 放行 worker
            if c != CMD_STOP:
                self.barrier.wait(timeout=60)   # 等 worker 完成
        except BrokenBarrierError as exc:
            raise RuntimeError("VecEnv Barrier 损坏，worker 可能初始化失败") from exc

    def reset(self) -> np.ndarray:
        self._run(CMD_RESET)
        return self.obs.copy()

    def step(self, actions: np.ndarray):
        self.act[:] = actions
        self._run(CMD_STEP)
        info = {
            "terms": {k: float(self.terms[i].mean()) for i, k in enumerate(TERM_KEYS)},
            "time_outs": self.timeouts.astype(bool),
        }
        return self.obs.copy(), self.rew.copy(), self.done.astype(bool), info

    def close(self) -> None:
        try:
            if any(p.is_alive() for p in self.procs):
                self._run(CMD_STOP)
        except RuntimeError:
            for p in self.procs:
                if p.is_alive():
                    p.terminate()
        finally:
            for p in self.procs:
                p.join(timeout=10)
            for s in self._shms.values():
                try:
                    s.close()
                    s.unlink()
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    import time
    env = MultiProcessVecEnv(num_envs=64, num_workers=4, seed=0)
    obs = env.reset()
    print("reset obs:", obs.shape, obs.dtype)
    acts = np.zeros((64, 22), dtype=np.float32)
    t0 = time.perf_counter()
    N = 20
    for _ in range(N):
        obs, rew, done, _ = env.step(acts)
    dt = (time.perf_counter() - t0) / N
    print(f"{dt*1000:.1f} ms/global-step @64 envs/4 workers -> {64/dt:.0f} env-steps/s")
    print("rew mean:", rew.mean().round(3), "done:", done.sum())
    env.close()