"""Render Lento 1.0 Tables 3 and 5 with Pillow and Noto Sans CJK SC."""
import argparse
import runpy
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

bundle = Path(__file__).resolve().parents[1] / "content/posts/ai/lento-1"
checks = runpy.run_path(str(bundle / "lento_checks.py"))
counts = checks["FRANKA"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dynamic", type=Path, help="RUAInfer JSON for the LIBERO-Dynamic comparison")
args = parser.parse_args()
colors = ["#526783", "#007769", "#7152AA"]
ink = "#192B45"
image = Image.new("RGB", (1600, 1010), "white")
draw = ImageDraw.Draw(image)


def label(x, y, text, size=36, fill=ink, anchor="lm", weight="Medium"):
    font = ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc",
                              size, index=2)
    draw.text((x, y), text, font=font, anchor=anchor, fill=fill)


label(70, 74, "Franka   /   四组桌面抓放", 50, weight="Bold")
label(1530, 74, "每组 10 次    ·    实心格为成功", 34, "#45546B", "rm")
for i, title in enumerate(("多物体", "灯光变化", "桌布变化", "指令跟随")):
    x, y = 56 + 760 * (i % 2), 156 + 417 * (i // 2)
    draw.rounded_rectangle((x, y, x + 727, y + 386), 26, "#F8FAFD", "#CBD6E5", width=3)
    label(x + 36, y + 61, title, 42, weight="Bold")
    for j, (name, values) in enumerate(counts.items()):
        cy, n = y + 151 + j * 84, values[i]
        label(x + 36, cy, name, 34, colors[j])
        for k in range(10):
            cx = x + 280 + k * 38
            draw.rounded_rectangle((cx - 14, cy - 19, cx + 14, cy + 19), 6,
                                   colors[j] if k < n else "white",
                                   colors[j] if k < n else "#9AA7B9", width=2)
        label(x + 687, cy, str(n), 36, colors[j], "rm", "Bold")
image.save(bundle / "assets/franka.webp", lossless=True, method=2)

if args.dynamic:
    results = checks["dynamic_report"](args.dynamic)
    image = Image.new("RGB", (1600, 950), "white")
    draw = ImageDraw.Draw(image)
    label(70, 76, "LIBERO-Dynamic   /   每项 30 次", 50, weight="Bold")
    label(1530, 76, "目标漂移速度   0.03 m/s", 36, "#45546B", "rm")
    for i, title in enumerate(("Spatial", "Object", "Goal", "Long")):
        x, y = 56 + 760 * (i % 2), 158 + 346 * (i // 2)
        draw.rounded_rectangle((x, y, x + 727, y + 318), 26, "#F8FAFD", "#CBD6E5", width=3)
        label(x + 36, y + 56, title, 42, weight="Bold")
        for j, (name, values) in enumerate(results.items()):
            cy, n, color = y + 150 + j * 93, values[i], colors[1 - j]
            label(x + 36, cy, name, 32, color)
            start = x + 267
            draw.rectangle((start, cy - 20, start + 360, cy + 20), "#E2E9F3")
            draw.rectangle((start, cy - 20, start + 12 * n, cy + 20), color)
            for tick in (10, 20):
                pos = start + 12 * tick
                draw.line((pos, cy - 20, pos, cy + 20), "white", width=4)
            label(x + 687, cy, str(n), 36, color, "rm", "Bold")
    label(800, 887, "成功次数    /    每格 10 次，三组随机种子合计", 36, "#45546B", "mm")
    image.save(bundle / "assets/dynamic.webp", lossless=True, method=2)
