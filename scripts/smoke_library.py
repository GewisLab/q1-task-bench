"""临时冒烟：多动作库 + 多进程 VecEnv。用完可删。"""
import sys

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")
from q1_ascend.envs.tracking_env import OBS_DIM  # noqa: E402
from q1_ascend.envs.vec_env import MultiProcessVecEnv  # noqa: E402

LIB = "/workspace/q1-ascend/data/q1_motions/q1_motion_library"


def main() -> None:
    env = MultiProcessVecEnv(num_envs=32, num_workers=4, seed=0,
                             start_mode="adaptive", motion_library=LIB)
    obs = env.reset()
    print("reset", obs.shape, "OBS_DIM", OBS_DIM)
    rng = np.random.default_rng(0)
    acts = (rng.standard_normal((32, 22)) * 0.3).astype(np.float32)
    for _ in range(30):
        obs, rew, done, info = env.step(acts)
    nz = int((np.abs(obs).sum(1) > 0).sum())
    print("obs 非零行: %d/32, rew mean %.3f, done %d" % (nz, rew.mean(), int(done.sum())))
    print("PASS" if nz == 32 else "FAIL")
    env.close()


if __name__ == "__main__":
    main()
