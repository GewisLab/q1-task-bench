#!/usr/bin/env python3
"""训练中录制 ~30 秒、1080p、内容不重复的视频（包装官方 train.py，不改进代码）。

用法（官方 CLI 本来就支持，本脚本只做参数拼装 + 产物校验）：

    python benchmark/record_training_videos.py \
        --motion-file <q1_getUp.npz> --num-videos 3 --seconds 30 \
        --width 1920 --height 1080 --num-envs 2048

要点：
  - 帧率 = 1/step_dt = 1/(0.002×10) = **50 fps**，所以 30 秒 = **1500 帧**
    （`--video-length 1500`）；
  - 分辨率走 tyro 嵌套字段 `--env.viewer.width/height`（play.py 用同一套配置，
    train.py 没显式暴露但 tyro 能传）；
  - 无头环境必须套 `xvfb-run`（MuJoCo 离屏渲染要 OpenGL 上下文，否则回落
    GLFW/X11 报 DISPLAY missing）；
  - `--video-interval` 控制间隔，取大于 video_length 可让相邻视频策略差异更大。

不重复校验：逐对对比视频的**内容指纹**（抽帧求均值哈希距离）。训练中每次录制
都处于不同迭代（策略不同）且动作由 RSI 随机采样，内容理应不同；本脚本把这个
"理应"变成实测数字。若两段视频指纹距离为 0，说明内容完全重复，会报出来。

退出码：0 = 全部通过（时长/分辨率/非重复）；1 = 有问题。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/repos/primebot_rl_mjlab")
PY = "/root/miniconda3/envs/q1-official/bin/python"
XVFB = "xvfb-run"


def main() -> int:
    parser = argparse.ArgumentParser(description="训练中录制 30 秒 1080p 不重复视频")
    parser.add_argument("--task", default="Q1-Tracking-No-State-Estimation")
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--num-videos", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--fps", type=float, default=50.0,
                        help="= 1/step_dt；改了 decimation/timestep 才需要动")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--gap-fraction", type=float, default=1.4,
                        help="录制间隔 = video_length × 该系数；>1 让相邻视频策略差异更大")
    parser.add_argument("--experiment-name", default="train_videos")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    video_length = int(round(args.seconds * args.fps))
    interval = max(video_length + 1, int(round(video_length * args.gap_fraction)))
    # 需要跑够的步数：最后一段视频起点 + 长度
    steps_needed = (args.num_videos - 1) * interval + video_length
    iters_needed = steps_needed // 24 + 2

    print("=" * 72)
    print(" 训练中录制视频")
    print("=" * 72)
    print(f"  目标      : {args.num_videos} 段 × {args.seconds:.0f} 秒，"
          f"{args.width}×{args.height} @ {args.fps:.0f}fps")
    print(f"  每段帧数  : {video_length}（--video-length）")
    print(f"  录制间隔  : {interval} 步（--video-interval）")
    print(f"  训练规模  : {args.num_envs} envs × {iters_needed} iterations")
    print(f"  预计渲染  : {args.num_videos * video_length} 帧")
    print("=" * 72)

    cmd = [
        PY, "scripts/train.py", args.task,
        "--agent.max-iterations", str(iters_needed),
        "--env.scene.num-envs", str(args.num_envs),
        "--agent.logger", "tensorboard",
        "--motion-file", args.motion_file,
        "--video", "True",
        "--video-length", str(video_length),
        "--video-interval", str(interval),
        "--env.viewer.width", str(args.width),
        "--env.viewer.height", str(args.height),
        "--agent.experiment-name", args.experiment_name,
    ]
    full = [XVFB, "-a", "-s", f"-screen 0 {args.width}x{args.height}x24", *cmd]
    print(f"\n$ {' '.join(full[:6])} …\n", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.run(full, cwd=REPO, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-2000:] + "\n")
        print(f"[ERROR] 训练失败（退出码 {proc.returncode}）", file=sys.stderr)
        return 1

    # 找本次运行的视频目录
    run_dirs = sorted((REPO / "logs" / "rsl_rl" / args.experiment_name).glob("*"),
                      key=lambda p: p.stat().st_mtime)
    run_dir = run_dirs[-1]
    videos = sorted((run_dir / "videos" / "train").glob("*.mp4"))
    print(f"[INFO] 墙钟 {wall:.0f}s；视频目录 {run_dir}")

    if not videos:
        print("[ERROR] 没有产出视频", file=sys.stderr)
        return 1

    print()
    print("=" * 72)
    print(" 产物校验")
    print("=" * 72)
    infos = []
    ok = True
    for v in videos:
        info = probe(v)
        infos.append(info)
        # ffprobe 的 duration 是字符串，必须转 float
        try:
            dur = float(info.get("duration", 0.0))
        except (TypeError, ValueError):
            dur = 0.0
        w, h = info.get("width"), info.get("height")
        good = (abs(dur - args.seconds) < args.seconds * 0.15
                and w == args.width and h == args.height)
        ok = ok and good
        print(f"  {v.name:<28} {w}×{h}  {dur:>6.2f}s  "
              f"{info.get('nb_frames')} 帧  {'✅' if good else '❌'}")
    if len(videos) < args.num_videos:
        print(f"  [WARN] 只录到 {len(videos)}/{args.num_videos} 段")
        ok = False

    # 非重复：逐对比对内容指纹
    print()
    print(" 内容非重复校验（抽帧均值指纹的 L1 距离，0 = 完全相同）：")
    fps_list = [frame_fingerprint(v) for v in videos]
    min_dist = None
    for i in range(len(videos)):
        for j in range(i + 1, len(videos)):
            d = fingerprint_distance(fps_list[i], fps_list[j])
            min_dist = d if min_dist is None else min(min_dist, d)
            verdict = "✅ 不同" if d > 1e-6 else "❌ 完全重复"
            print(f"   {videos[i].name} vs {videos[j].name}: 距离 {d:.4f}  {verdict}")
            if d <= 1e-6:
                ok = False
    print("=" * 72)
    print(f" 判定：{'全部通过' if ok else '存在问题'}"
          + (f"（最小指纹距离 {min_dist:.4f}）" if min_dist is not None else ""))
    print("=" * 72)

    payload = {"wall_s": round(wall, 1), "videos": infos,
               "min_fingerprint_distance": min_dist, "ok": ok,
               "config": vars(args)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"\n报告已写入 {args.output}")
    return 0 if ok else 1


def probe(path: Path) -> dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,nb_frames,r_frame_rate,duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=120).stdout
        s = json.loads(out)["streams"][0]
        return {"width": s.get("width"), "height": s.get("height"),
                "nb_frames": s.get("nb_frames"), "duration": s.get("duration"),
                "fps": s.get("r_frame_rate")}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def frame_fingerprint(path: Path, n: int = 12) -> list[float]:
    """抽 n 帧，每帧缩到 8×8 灰度，取均值 → 内容指纹。"""
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        return []
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vf",
             f"select='not(mod(n\\,{max(1, 1500 // n)}))',scale=8:8,format=gray",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True, timeout=180).stdout
        arr = np.frombuffer(out, dtype=np.uint8)
        if arr.size == 0 or arr.size % 64 != 0:
            return []
        frames = arr.reshape(-1, 64).astype(np.float64)
        return frames.mean(axis=1).tolist()
    except Exception:  # noqa: BLE001
        return []


def fingerprint_distance(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return float("nan")
    n = min(len(a), len(b))
    return sum(abs(x - y) for x, y in zip(a[:n], b[:n])) / n


if __name__ == "__main__":
    raise SystemExit(main())
