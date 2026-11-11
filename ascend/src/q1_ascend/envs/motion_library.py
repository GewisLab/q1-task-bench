"""动作库：真 memmap 的 .npy 目录，多个 worker 进程共享同一份 page cache。

设计动机
--------
VecEnv 用 spawn 起 worker，没有 fork 的 copy-on-write。如果让每个 worker
各自加载一千个 npz：内存放大 N 份，文件描述符也爆。所以把所有动作拼成
**一组连续数组**，用 `np.load(mmap_mode="r")` 打开——物理页由操作系统在
各进程间共享，每个 worker 只多一份页表，不复制数据。

**为什么是 .npy 而不是 .npz**（踩过，代价是 10 倍 slowdown）
-----------------------------------------------------------
`np.load(mmap_mode="r")` 对 `.npz` **不生效**——npz 是 zip 归档，numpy 只能
通过 zip 流式读取，每次 `arr[a:b]` 都会重新 seek + zlib 解压。实测 20 个
环境跑 20 步就发生 17862 次 zip 读取、1.08 秒，占掉 73% 的 step 时间。
`.npy` 是裸数组头 + 数据，mmap 是真的，切片零成本。
所以库落盘成**目录**，每个数组一个 .npy；`MotionLibrary` 也接受 .npz
（此时退化为整包读进内存，仅用于小规模调试）。

只存奖励/观测用到的那 14 个 body 之外的 26 个全存（见 build_motion_library.py
的说明：本机内存充裕，用体积换零索引风险）。float32 存储：物理是 double，
参考数据 float32 的 ~1e-7 相对误差远小于对标残差（2.7%）。

与单文件路径的关系
------------------
`Q1TrackingEnv` 两种模式：
  - `motion_library=None`：老路径，读单个 npz（`Q1_MOTION`），用于对标/评估
  - `motion_library=<目录 或 .npz>`：本模块，多动作按回合采样，用于正式训练

库由 `datasets/scripts/build_motion_library.py` 生成。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: 库里的 body 字段（顺序必须与 build_motion_library.py 一致）
BODY_KEYS = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
#: 大数组字段名（这些走 mmap）
ARRAY_KEYS = ("joint_pos", "joint_vel") + BODY_KEYS


class MotionLibrary:
    """memmap 式只读动作库。`slice(mid)` 返回该动作各字段的视图（零拷贝）。"""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"动作库不存在: {self.path}")

        self._mmaps: dict[str, np.ndarray] = {}
        self._ram: dict[str, np.ndarray] = {}
        if self.path.is_dir():
            self._open_npy_dir(self.path)
        else:
            self._open_npz(self.path)

        self.offsets = self._get("offsets")
        self.lens = self._get("lens")
        self.orig_lens = self._get("orig_lens")
        self.pad_frames = int(np.asarray(self._get("pad_frames")).reshape(-1)[0])
        self.fps = self._get("fps")
        self.names = [str(x) for x in np.asarray(self._get("names")).tolist()]
        self.M = int(self.lens.shape[0])
        if self.M == 0:
            raise ValueError(f"动作库为空: {self.path}")
        # 每动作的 bin 数，与单文件路径同公式：bin 宽 = 1/(SIM_DT*DECIMATION) = 1 s
        # （SIM_DT=0.002, DECIMATION=10 → 1/0.02 = 50 帧一个 bin）
        self.bin_counts = (self.lens // 50) + 1
        self.bin_offsets = np.zeros(self.M + 1, dtype=np.int64)
        np.cumsum(self.bin_counts, out=self.bin_offsets[1:])
        self.total_bins = int(self.bin_offsets[-1])
        self.total_frames = int(self.offsets[-1])

    # ---------------- 两种落盘格式 ----------------
    def _open_npy_dir(self, d: Path) -> None:
        for key in ARRAY_KEYS + ("offsets", "lens", "orig_lens", "pad_frames",
                                 "fps", "names"):
            f = d / f"{key}.npy"
            if not f.is_file():
                raise FileNotFoundError(f"动作库缺 {f.name}")
            self._mmaps[key] = np.load(f, mmap_mode="r")

    def _open_npz(self, p: Path) -> None:
        """.npz 退化路径：整包读进内存（npz 无法 memmap，见模块 docstring）。"""
        z = np.load(p, allow_pickle=True)
        for key in ARRAY_KEYS + ("offsets", "lens", "orig_lens", "pad_frames",
                                 "fps", "names"):
            if key not in z:
                raise FileNotFoundError(f"动作库缺字段 {key}")
            self._ram[key] = np.asarray(z[key])

    def _get(self, key: str) -> np.ndarray:
        if key in self._mmaps:
            return self._mmaps[key]
        return self._ram[key]

    # ---------------- 取数 ----------------
    def slice(self, mid: int) -> dict:
        """返回第 mid 个动作的各字段视图。字段名与环境单文件路径保持一致。"""
        a, b = int(self.offsets[mid]), int(self.offsets[mid + 1])
        out = {
            "joint_pos": self._get("joint_pos")[a:b],
            "joint_vel": self._get("joint_vel")[a:b],
            "fps": float(self.fps[mid]),
            "len": b - a,
            "orig_len": int(self.orig_lens[mid]),
        }
        for k in BODY_KEYS:
            out[k] = self._get(k)[a:b]
        return out

    def stats(self) -> dict:
        lens = self.orig_lens
        size = (sum(f.stat().st_size for f in self.path.rglob("*.npy"))
                if self.path.is_dir() else self.path.stat().st_size)
        return {
            "num_motions": self.M,
            "total_frames": self.total_frames,
            "orig_len_min": int(lens.min()),
            "orig_len_median": int(np.median(lens)),
            "orig_len_max": int(lens.max()),
            "pad_frames": self.pad_frames,
            "bytes_on_disk": size,
            "first": self.names[0],
            "last": self.names[-1],
        }

    def __repr__(self) -> str:  # pragma: no cover
        s = self.stats()
        return (f"MotionLibrary({self.path.name}: {s['num_motions']} 段, "
                f"{s['total_frames']} 帧, {s['bytes_on_disk'] / 1e6:.0f} MB)")
