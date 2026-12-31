"""Check the printed shot scale using Poppler coordinates and actual grayscale ink."""
import re
import subprocess
from math import sqrt
from pathlib import Path
from xml.etree import ElementTree


def printed_row(page):
    # Keep all coordinates in 144 dpi pixels. PDF text boxes use 72 pt per inch.
    words = [(w.text, float(w.get("xMin")) + float(w.get("xMax")), 2 * float(w.get("yMin")))
             for w in page.findall(".//{*}word") if w.text]
    for text, _, y in words:
        if text != "−2":
            continue
        row = sorted((wx, label) for label, wx, wy in words if abs(wy - y) <= 4)
        if [item[1] for item in row] != ["−2", "0", "1", "3"]:
            continue
        if not any("三角" in label and 0 < y - wy < 180 for label, _, wy in words):
            continue
        return [x for x, label in row], round(y)
    return None


def check_scale(path: Path, action: float):
    data = subprocess.check_output(["pdftotext", "-bbox", path, "-"], timeout=45)
    pages = ElementTree.fromstring(data).findall(".//{*}page")
    found = [(n, row) for n, page in enumerate(pages, 1) if (row := printed_row(page))]
    if len(found) != 1:
        raise ValueError(f"{path.name}: expected one labeled shot scale, got {found}")

    number, (ticks, label_y) = found[0]
    x0, zero, target, x3 = ticks
    unit = (x3 - x0) / 5
    if unit < 40 or abs(zero - x0 - 2 * unit) > 4 or abs(target - x0 - 3 * unit) > 4:
        raise ValueError(f"{path.name}: uneven tick marks {ticks}")

    data = subprocess.check_output(["pdftoppm", "-gray", "-r", "144", "-singlefile",
                                    "-f", str(number), "-l", str(number), path], timeout=45)
    signature, size, level, pixels = data.split(b"\n", 3)
    width, height = map(int, size.split())
    if signature != b"P5" or level != b"255" or len(pixels) != width * height:
        raise ValueError("Expected a single grayscale PGM image")

    def runs(top, bottom):
        for y in range(max(0, top), min(height, bottom)):
            line = pixels[y * width:(y + 1) * width]
            for run in re.finditer(rb"[\x00-\x88]{5,}", line):
                yield y, run.start(), run.end()

    # Find both sides of the outlined interval in the band just above the labels.
    left, right = target - sqrt(2) * unit, target + sqrt(2) * unit
    band = [y for y, a, b in runs(label_y - 36, label_y + 33)
            if abs(a - left) <= 4 and abs(b - right) <= 4]
    if not band or max(band) - min(band) < 5:
        raise ValueError(f"{path.name}, page {number}: score interval missing near {label_y}")

    # The filled, downward-pointing marker must be at the requested position.
    top, center = min(band), x0 + (action + 2) * unit
    widths = [b - a for _, a, b in runs(top - 33, top)
              if abs((a + b) / 2 - center) <= 4 and b - a <= 36]
    if len(widths) < 7 or max(widths[:4]) < widths[-1] + 5:
        raise ValueError(f"{path.name}, page {number}: pointer missing at {action}, ink widths {widths}")
    return number
