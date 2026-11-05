"""冒烟测试：多进程 VecEnv 的切片隔离、奖励非零、obs 每环境独立。

用法：python3 test_vec_env.py
（注意：spawn 上下文要求从真实 .py 文件运行，stdin/heredoc 不可用。）
"""
import numpy as np

from q1_ascend.envs.tracking_env import OBS_DIM
from q1_ascend.envs.vec_env import MultiProcessVecEnv


def main():
    num_envs, num_workers = 16, 4
    nenv = num_envs // num_workers

    env = MultiProcessVecEnv(num_envs=num_envs, num_workers=num_workers, seed=0)
    obs = env.reset()
    assert obs.shape == (num_envs, OBS_DIM), obs.shape

    rng = np.random.default_rng(0)
    acts = (rng.standard_normal((num_envs, 22)) * 0.3).astype(np.float32)
    obs2, rew, done, info = env.step(acts)

    n_nonzero = int((np.abs(obs2).sum(1) > 0).sum())
    assert n_nonzero == num_envs, f"只有 {n_nonzero}/{num_envs} 个环境的 obs 非零（切片串了）"

    assert abs(float(rew.mean())) > 0.5, f"奖励异常: {rew.mean()}"
    assert float(obs2.std(0).mean()) > 1e-6, "各环境 obs 完全一致（切片串了）"

    # 不同 worker 分段的奖励应各有数值（非全零段）
    seg_means = [float(rew[i * nenv:(i + 1) * nenv].mean()) for i in range(num_workers)]
    assert all(abs(s) > 1e-6 for s in seg_means), f"存在全零 worker 段: {seg_means}"

    print("obs nonzero rows:", n_nonzero, "/", num_envs)
    print("rew per worker segment:", [round(s, 3) for s in seg_means])
    print("terms:", {k: round(v, 3) for k, v in info["terms"].items()})
    env.close()
    print("PASS")


if __name__ == "__main__":
    main()