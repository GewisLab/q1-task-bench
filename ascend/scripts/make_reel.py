"""把多个动作的还原视频拼成一个合集：每段带标题卡，展示策略 vs 参考的对比。

为什么做合集而不是给一堆单文件
------------------------------
"高清还原"要能一眼看出广度——单个视频只能说明一个动作。合集按数据集铺开，
每段 3 秒，标题卡写清动作来源和实时指标，一眼看完策略在多少类动作上什么水平。

依赖：render_policy.py 产出的单动作 mp4 + ffmpeg concat。
用法：
    python3 make_reel.py <ckpt> <lib> [--per 3] [--n 10] [--out reel.mp4]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/src")

FONT = "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc"


def pick_motions(lib_path: str, n: int) -> list[tuple[int, str, str]]:
    """按数据集分层抽 n 个动作，返回 (索引, 数据集, 动作名)。"""
    from q1_ascend.envs.motion_library import MotionLibrary

    lib = MotionLibrary(lib_path)
    import collections
    groups = collections.defaultdict(list)
    for i, nm in enumerate(lib.names):
        groups[nm.split("__")[0]].append(i)
    rng = np.random.default_rng(0)
    picked = []
    for k in sorted(groups):
        picked.append((int(rng.choice(groups[k])), k, lib.names[int(rng.choice(groups[k]))]))
        if len(picked) >= n:
            break
    return picked


def title_card(text: str, sub: str, w: int, h: int, secs: float, fps: int,
               out: Path) -> None:
    """黑底白字标题卡。"""
    from PIL import Image, ImageDraw, ImageFont

    frames = int(secs * fps)
    img = Image.new("RGB", (w, h), (12, 14, 18))
    d = ImageDraw.Draw(img)
    f1 = ImageFont.truetype(FONT, size=h // 12)
    f2 = ImageFont.truetype(FONT, size=h // 22)
    d.text((w // 2, h // 2 - h // 14), text, font=f1, fill=(235, 240, 250),
           anchor="mm")
    d.text((w // 2, h // 2 + h // 12), sub, font=f2, fill=(150, 160, 180),
           anchor="mm")
    tmp = out.parent / (out.stem + "_frames")
    tmp.mkdir(parents=True, exist_ok=True)
    for i in range(frames):
        img.save(tmp / f"f_{i:06d}.png")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps),
                    "-i", str(tmp / "f_%06d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                   check=True, capture_output=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("lib")
    ap.add_argument("--per", type=float, default=3.0, help="每个动作录几秒")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="/workspace/q1-ascend/videos/q1_reel.mp4")
    ap.add_argument("--panel", default="640x360")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    import os
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    pw, ph = (int(x) for x in args.panel.split("x"))
    w = pw * 2 + 6

    motions = pick_motions(args.lib, args.n)
    print(f"抽 {len(motions)} 个动作，每个 {args.per}s，输出 {w}x{ph} @ {args.fps}fps")

    tmp = Path(tempfile.mkdtemp(prefix="q1reel_"))
    parts: list[Path] = []

    for i, (idx, src, name) in enumerate(motions):
        card = tmp / f"card{i:02d}.mp4"
        title_card(f"{i + 1}/{len(motions)}  {src}",
                   name[:52], w, ph, 1.2, args.fps, card)
        parts.append(card)
        clip = tmp / f"clip{i:02d}.mp4"
        cmd = ["python3",
               "/workspace/q1-ascend/gewislab/q1-task-bench/ascend/scripts/render_policy.py",
               "--ckpt", args.ckpt, "--motion-library", args.lib,
               "--motion-index", str(idx), "--out", str(clip),
               "--fps", str(args.fps), "--panel", args.panel,
               "--steps", str(int(args.per * args.fps)),
               "--camera", "side", "--no-terminate"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not clip.exists():
            print(f"  [skip] #{idx} {name}: {r.stderr.strip().splitlines()[-1:] }")
            continue
        parts.append(clip)
        print(f"  [ok] #{idx} {src} {name[:40]}")

    lst = tmp / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-c", "copy", str(out)],
                   check=True, capture_output=True)
    print(f"[done] {out}  ({out.stat().st_size / 1e6:.1f} MB, "
          f"{len(parts)} 段含标题卡)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
