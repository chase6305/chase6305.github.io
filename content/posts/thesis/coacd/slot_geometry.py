"""Exact rational cross sections for the equal-volume teaching example.

Distances in mm, volumes in mm^3. The probe moves straight along z.
This script does not call CoACD or a simulation engine.
"""
import argparse
from fractions import Fraction as F
import json
from math import isclose, pi


def box_distance_sq(point, box):
    return sum(max(lo - x, 0, x - hi)**2 for x, (lo, hi) in zip(point, box))


def bracket(width):
    if type(width) is not int or not 8 <= width <= 24:
        raise ValueError("Use an integer opening from 8 to 24 mm")
    half = F(width, 2)
    floor = 30 - F(192, width)
    depth = (-4, 4)
    return [((-18, 18), (0, floor), depth),
            ((-18, -half), (floor, 30), depth),
            ((half, 18), (floor, 30), depth)]


def measure(width):
    base, left, right = parts = bracket(width)
    volume = sum((x1 - x0) * (y1 - y0) * (z1 - z0)
                 for (x0, x1), (y0, y1), (z0, z1) in parts)
    added = 36 * 30 * 8 - volume
    radius = (3 * float(added) / (4 * pi)) ** (1 / 3)
    # Witness at the midpoint of the mouth. The text proves maximality.
    squared = min(box_distance_sq((0, 30, 0), box) for box in parts)
    boundary = float(squared)**.5
    if base[1][1] >= 24:
        raise ValueError("The gauge may hit the base")
    gap = min(-5 - left[0][1], right[0][0] - 5)
    return dict(width=width, depth=float(30 - base[1][1]), volume=int(added),
                gap=float(gap), radius=radius, boundary=boundary, score=max(radius, boundary))


def check():
    for width in range(8, 25):
        m = measure(width)
        boxes = bracket(width)
        if m["volume"] != 1536 or not isclose(m["radius"]**3 * 4 * pi / 3, 1536):
            raise AssertionError(m)
        # A second calculation samples the plane at quarter-width intervals
        # across the opening and at 1 mm intervals down its center line.
        distances = [min(box_distance_sq((F(i * width, 4), y, 0), b) for b in boxes)
                     for i in range(-2, 3) for y in range(31)]
        if not isclose(float(max(distances)), m["boundary"]**2):
            raise AssertionError(m)
        gauge = ((-5, 5), (24, 28), (-4, 4))
        intersects = any(all(lo <= b and a <= hi for (lo, hi), (a, b) in zip(part, gauge))
                         for part in boxes)
        if intersects != (m["gap"] <= 0):
            raise AssertionError(m)
    if not (measure(8)["score"] == measure(10)["score"] == measure(12)["score"]
            and measure(8)["gap"] < measure(10)["gap"] == 0 < measure(12)["gap"]):
        raise AssertionError("The three equal-score cases must have different fits")
    print("17 slot widths, fixed volume, distance witnesses and gauge contacts passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--width", type=int, choices=range(8, 25), default=16)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        rows = [measure(w) for w in range(8, 25)] if args.all else measure(args.width)
        print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
