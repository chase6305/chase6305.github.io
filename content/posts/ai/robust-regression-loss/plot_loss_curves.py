"""Render both article figures. Requires Matplotlib, Pillow and a Chinese font.

Example: python plot_loss_curves.py --output figures
"""
import argparse
from io import BytesIO
import math
from pathlib import Path


def draw_chart(path, font, curves, xlabel, ylabel, xticks, yticks, endpoints=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    colors = ("#174c70", "#aa4218", "#22694c")
    styles = ("-", "--", "-.")
    with plt.rc_context({"font.family": font, "font.size": 15, "axes.unicode_minus": False}):
        figure, axis = plt.subplots(figsize=(6.5, 4.7), layout="constrained")
        for (x, y, label), color, style in zip(curves, colors, styles):
            axis.plot(x, y, style, color=color, linewidth=2.7, label=label)
        for curve, closed in endpoints:
            x, y, _ = curves[curve]
            axis.plot(x[-1], y[-1], "o", markeredgecolor=colors[curve],
                      markerfacecolor=colors[curve] if closed else "white",
                      markeredgewidth=1.8, markersize=6, clip_on=False)
        axis.set(xlabel=xlabel, ylabel=ylabel, xticks=xticks, yticks=yticks,
                 xlim=(xticks[0], xticks[-1]), ylim=(-0.02 * yticks[-1], 1.12 * yticks[-1]))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d1d8db", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, loc="upper left" if endpoints else "center right", fontsize=13)
        with BytesIO() as data:
            figure.savefig(data, format="png", dpi=220, facecolor="white")
            plt.close(figure)
            data.seek(0)
            with Image.open(data) as picture:
                picture.convert("RGB").save(path, lossless=True, method=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", default="Noto Sans CJK JP",
                        help="Installed font family containing Chinese glyphs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    angles = [i / 4 for i in range(721)]
    radians = [math.radians(angle) for angle in angles]
    delta = math.radians(5)
    draw_chart(args.output / "rotation-slopes.webp", args.font, [
        (angles, radians, "测地半平方"),
        (angles, [min(t, delta) for t in radians], "角度 Huber（阈值 5°）"),
        (angles, [math.sin(t) for t in radians], "矩阵弦长损失"),
    ], "最短旋转角（度）", "对角度的导数（按弧度）",
        [0, 30, 60, 90, 120, 150, 180], [0, 1, 2, 3],
        endpoints=[(0, False), (1, False), (2, True)])

    residuals = [i / 200 for i in range(601)]
    draw_chart(args.output / "robust-slopes.webp", args.font, [
        (residuals, [min(r, 1) for r in residuals], "Huber"),
        (residuals, [r / (1 + r*r) for r in residuals], "Cauchy"),
        (residuals, [r * (1 - r*r)**2 if r < 1 else 0 for r in residuals], "Tukey"),
    ], "正残差（尺度 c = 1）", "对残差的导数", [0, 0.5, 1, 1.5, 2, 2.5, 3],
        [0, 0.25, 0.5, 0.75, 1])


if __name__ == "__main__":
    main()
