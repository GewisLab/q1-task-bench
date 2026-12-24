"""把 train.csv 画成 SVG 曲线（零依赖，便于进仓库/README）。

用法：python3 plot_curve.py <run_dir>/train.csv [-o out.svg] [--metric mean_ep_ret]
"""
from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path

W, H = 900, 380
PAD_L, PAD_R, PAD_T, PAD_B = 70, 20, 30, 45


def load(csv_path: Path, metric: str):
    xs, ys = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                v = float(row[metric])
            except (KeyError, ValueError, TypeError):
                continue
            if math.isnan(v):
                continue
            xs.append(float(row["iter"]))
            ys.append(v)
    return xs, ys


def nice_ticks(lo, hi, n=6):
    if hi == lo:
        hi = lo + 1
    span = hi - lo
    step = 10 ** (len(str(int(abs(span)))) - 1)
    for mult in (1, 2, 5, 10):
        if span / (step * mult) <= n:
            step *= mult
            break
    start = (lo // step) * step
    ticks = []
    t = start
    while t <= hi + step * 0.5:
        ticks.append(t)
        t += step
    return ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--metric", default="mean_ep_ret")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    csv_path = Path(args.csv_path)
    xs, ys = load(csv_path, args.metric)
    if not xs:
        raise SystemExit(f"{csv_path} 中没有可绘制的 {args.metric} 数据")

    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if y_lo > 0:
        y_lo = 0.0
    y_ticks = nice_ticks(y_lo, y_hi)
    x_ticks = nice_ticks(x_lo, x_hi, 8)

    def sx(x):
        return PAD_L + (x - x_lo) / max(x_hi - x_lo, 1e-9) * (W - PAD_L - PAD_R)

    def sy(y):
        return H - PAD_B - (y - y_lo) / max(y_hi - y_lo, 1e-9) * (H - PAD_T - PAD_B)

    pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    title = args.title or f"{csv_path.parent.name} — {args.metric}"

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif">'
        ),
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{PAD_L}" y="20" font-size="14" fill="#111">{html.escape(title)}</text>',
    ]
    for t in y_ticks:
        y = sy(t)
        parts.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" '
                     f'stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" font-size="11" fill="#555" '
                     f'text-anchor="end">{t:g}</text>')
    for t in x_ticks:
        x = sx(t)
        parts.append(f'<text x="{x:.1f}" y="{H-PAD_B+18}" font-size="11" fill="#555" '
                     f'text-anchor="middle">{t:g}</text>')
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#2563eb" stroke-width="2"/>')
    parts.append(f'<text x="{W-PAD_R}" y="{H-8}" font-size="11" fill="#555" '
                 f'text-anchor="end">iterations</text>')
    parts.append("</svg>")

    out = Path(args.out) if args.out else csv_path.with_name(f"curve_{args.metric}.svg")
    out.write_text("\n".join(parts))
    print(f"written {out} ({len(xs)} points, {args.metric}: {ys[0]:.1f} -> {ys[-1]:.1f})")


if __name__ == "__main__":
    main()