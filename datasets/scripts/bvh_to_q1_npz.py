#!/usr/bin/env python3
"""单个 BVH → Q1 mjlab npz 的一站式转换（GMR 重定向 + 方言转换 + 校验）。

``batch_retarget_lafan1.sh`` 是批量版（幂等、可断点续跑、带主题过滤）；
本脚本是单文件版，用于临时转换某一个 BVH，例如把新下载的动作快速试一下。
两步都复用同一套代码，不存在第二条实现：

    BVH ──① GMR IK 重定向（retarget_via_pty.py 包 pty，无头环境必须）──▶ gmr_raw npz
        ──② 方言转换（gmr_npz_to_mjlab.py：配置空间重采样 + MuJoCo FK）──▶ mjlab npz
        ──③ 校验（verify_npz.py，含 MuJoCo FK 复现与骨长检查）

环境要求（与批量脚本一致）：
  - GMR 已安装（pip install -e GMR/），路径用 --gmr-repo 或 GMR_REPO 指定
  - 无头环境：本脚本检测不到 DISPLAY 时自动套 xvfb-run
  - mujoco（第 ②③ 步的 FK 与校验）

用法：
    python3 bvh_to_q1_npz.py INPUT.bvh [-o OUT.npz] [--robot q1] [--format lafan1]
        [--fps 50] [--gmr-repo PATH] [--workdir DIR] [--keep-intermediate]

退出码：0 = 成功且校验通过；非 0 = 失败。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: GMR 默认仓库位置（可用 --gmr-repo 或 GMR_REPO 覆盖）
DEFAULT_GMR_REPO = os.environ.get("GMR_REPO", "/root/autodl-tmp/repos/GMR")


def run(cmd: list[str], desc: str) -> None:
    """执行子命令，失败即抛异常（带上完整命令行便于复现）。"""
    print(f"── {desc}")
    print(f"   $ {' '.join(cmd)}")
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise RuntimeError(f"{desc} 失败（退出码 {proc.returncode}）")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="BVH → GMR 重定向 → mjlab npz（单文件一站式转换）")
    parser.add_argument("bvh", type=Path, help="输入 BVH 文件")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="输出 mjlab npz（默认与 BVH 同名同目录）")
    parser.add_argument("--robot", default="q1", help="目标机器人（默认 q1）")
    parser.add_argument("--format", default="lafan1", dest="fmt",
                        help="BVH 骨架格式（默认 lafan1）")
    parser.add_argument("--fps", type=float, default=50.0, help="目标帧率（mjlab 基准 50）")
    parser.add_argument("--gmr-repo", type=Path, default=Path(DEFAULT_GMR_REPO),
                        help="GMR 仓库路径")
    parser.add_argument("--timeout", type=int, default=1200, help="GMR 重定向超时（秒）")
    parser.add_argument("--workdir", type=Path, default=None,
                        help="中间产物目录（默认临时目录，随 --keep-intermediate 保留）")
    parser.add_argument("--keep-intermediate", action="store_true",
                        help="保留 GMR 原始 npz（默认用临时目录并清理）")
    args = parser.parse_args()

    bvh = args.bvh.resolve()
    if not bvh.is_file():
        print(f"[ERROR] BVH 文件不存在: {bvh}", file=sys.stderr)
        return 2
    gmr_repo = args.gmr_repo.resolve()
    if not (gmr_repo / "scripts" / "bvh_to_robot.py").is_file():
        print(f"[ERROR] GMR 仓库里找不到 scripts/bvh_to_robot.py: {gmr_repo}", file=sys.stderr)
        return 2

    dst = args.output or bvh.with_suffix(".npz")
    name = bvh.stem

    if args.workdir:
        workdir = args.workdir.resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        workdir = Path(tempfile.mkdtemp(prefix=f"bvh2q1_{name}_"))
        cleanup = None if args.keep_intermediate else workdir

    try:
        # ---- ① GMR 重定向（pty 包装；无头环境套 xvfb） ----
        gmr_npz = workdir / f"{name}.npz"
        cmd = [
            sys.executable, str(HERE / "retarget_via_pty.py"),
            "--bvh-file", str(bvh), "--robot", args.robot, "--format", args.fmt,
            "--save-path", str(workdir), "--save-as-npz", "True",
            "--gmr-repo", str(gmr_repo), "--timeout", str(args.timeout),
        ]
        if not os.environ.get("DISPLAY"):
            # GMR 的 RobotMotionViewer 要 GLFW 显示；无头环境必须虚拟显示
            xvfb = shutil.which("xvfb-run")
            if xvfb:
                cmd = [xvfb, "-a", "-s", "-screen 0 1920x1080x24", *cmd]
                print("── 未检测到 DISPLAY，自动套 xvfb-run")
            else:
                print("[WARN] 未检测到 DISPLAY 且没有 xvfb-run，GMR 可能因无法开窗而失败",
                      file=sys.stderr)
        run(cmd, f"① GMR 重定向 {bvh.name} → {gmr_npz.name}")
        if not gmr_npz.is_file():
            print(f"[ERROR] GMR 未生成 {gmr_npz}", file=sys.stderr)
            return 1

        # ---- ② 方言转换 ----
        run([sys.executable, str(HERE / "gmr_npz_to_mjlab.py"),
             str(gmr_npz), "-o", str(dst), "--fps", str(args.fps), "--verify"],
            f"② 方言转换 → {dst.name}")

        # ---- ③ 完整校验 ----
        run([sys.executable, str(HERE / "verify_npz.py"), str(dst), "--fk"],
            f"③ 校验 {dst.name}")

        print()
        print(f"[OK] 完成: {dst}")
        if cleanup is not None:
            print(f"     GMR 中间产物已清理（{workdir}）；--keep-intermediate 可保留")
        return 0

    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if cleanup is not None and workdir.is_dir():
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
