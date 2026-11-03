#!/usr/bin/env python3
"""用伪终端（pty）跑 GMR 的 bvh_to_robot.py，绕过其对 TTY 的硬依赖。

背景：GMR 的 scripts/bvh_to_robot.py 在重定向循环里做了
    fd = sys.stdin.fileno()
    old_term = termios.tcgetattr(fd)   # ← 非 TTY 直接抛异常，随后 segfault
在无头环境（CI/Docker/ssh 非交互）里 stdin 不是 TTY，脚本必崩。
用 pty.spawn 包一层即可让它"以为"自己在交互终端里跑，无需改上游代码。

同时它还需要显示环境（GLFW）：GMR 的 RobotMotionViewer 会开窗口。
本脚本不处理显示，调用方用 xvfb-run 包一层即可（见 batch_retarget_lafan1.sh）。

用法：
    python3 retarget_via_pty.py --bvh-file X.bvh --robot q1 \
        --save-path OUT_DIR [--save-as-npz True] [--format lafan1] [--timeout 900]

退出码：0 = GMR 成功；非 0 = 失败（含超时 124）。
"""

from __future__ import annotations

import argparse
import os
import pty
import sys
from pathlib import Path

#: GMR 仓库位置（可用 --gmr-repo 或环境变量覆盖）
DEFAULT_GMR_REPO = os.environ.get("GMR_REPO", "/root/autodl-tmp/repos/GMR")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="pty 包装器：无头环境跑 GMR 重定向")
    p.add_argument("--bvh-file", required=True, help="输入 BVH 文件")
    p.add_argument("--robot", default="q1", help="目标机器人（默认 q1）")
    p.add_argument("--format", default="lafan1", dest="fmt", help="BVH 格式（默认 lafan1）")
    p.add_argument("--save-path", required=True, help="GMR 输出目录")
    p.add_argument("--save-as-npz", default="True", help="是否存 npz（True/False）")
    p.add_argument("--gmr-repo", default=DEFAULT_GMR_REPO, help="GMR 仓库路径")
    p.add_argument("--timeout", type=int, default=900, help="超时秒数")
    p.add_argument("--script", default="scripts/bvh_to_robot.py", help="GMR 脚本相对路径")
    return p


def main() -> int:
    args = build_parser().parse_args()

    bvh = Path(args.bvh_file).resolve()
    if not bvh.is_file():
        print(f"[ERROR] BVH 文件不存在: {bvh}", file=sys.stderr)
        return 2

    script = Path(args.gmr_repo).resolve() / args.script
    if not script.is_file():
        print(f"[ERROR] GMR 脚本不存在: {script}", file=sys.stderr)
        return 2

    cmd = [
        sys.executable,
        str(script),
        "--bvh_file", str(bvh),
        "--format", args.fmt,
        "--robot", args.robot,
        "--save_path", args.save_path,
        "--save_as_npz", args.save_as_npz,
    ]

    print(f"[pty] 启动 GMR 重定向: {bvh.name}", flush=True)

    # pty.spawn：fork 子进程连到伪终端，父进程转发其全部输出，
    # 阻塞直到子进程退出并返回其退出码。超时由外层 timeout 命令控制
    # （本脚本再套一层 alarm 兜底，防止子进程挂死）。
    import signal

    def _alarm(signum, frame):  # noqa: ANN001
        print(f"[ERROR] 超过 {args.timeout}s 未完成，强制退出", file=sys.stderr)
        os._exit(124)

    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(args.timeout)

    code = pty.spawn(cmd)
    signal.alarm(0)

    print(f"[pty] GMR 退出码: {code}")
    # pty.spawn 返回 waitstatus；按 Linux 约定转成退出码
    if os.WIFEXITED(code):
        return os.WEXITSTATUS(code)
    if os.WIFSIGNALED(code):
        return 128 + os.WTERMSIG(code)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
