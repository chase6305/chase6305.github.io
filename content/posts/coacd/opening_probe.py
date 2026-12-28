"""A 24 mm slot and a straight, full-depth sweep of a rectangular gauge.

Each separate OBJ is interpreted as the convex hull of its vertices, in the
original frame and in mm. This is an analytic projection test, not a simulator.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
import trimesh


def bracket():
    # Counterclockwise top outline. The central opening spans x=[-12,12].
    rim = [(-18, 0), (18, 0), (18, 30), (12, 30),
           (12, 6), (-12, 6), (-12, 30), (-18, 30)]
    top = [(0, 1, 4), (0, 4, 5), (1, 2, 3), (1, 3, 4), (0, 5, 6), (0, 6, 7)]
    vertices = [(x, y, z) for z in (-4, 4) for x, y in rim]
    faces = [(i + 8, j + 8, k + 8) for i, j, k in top]
    faces.extend((i, k, j) for i, j, k in top)
    for i in range(8):
        j = (i + 1) % 8
        faces.extend([(i, j, j + 8), (i, j + 8, i + 8)])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if not mesh.is_volume or abs(mesh.volume - (36 * 6 + 2 * 6 * 24) * 8) > 1e-8:
        raise ValueError("Expected a closed, consistently oriented U-shaped solid")
    return mesh


def span(vertices, bottom=18.0, top=22.0):
    """Horizontal projection of one convex component clipped to a y strip."""
    xy = np.unique(np.asarray(vertices, dtype=float)[:, :2], axis=0)
    polygon = xy[ConvexHull(xy).vertices]
    xs = [x for x, y in polygon if bottom <= y <= top]
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        for y in (bottom, top):
            if min(y0, y1) < y < max(y0, y1):
                xs.append(x0 + (x1 - x0) * (y - y0) / (y1 - y0))
    return (float(min(xs)), float(max(xs))) if xs else None


def clearance(intervals, offset):
    """A zero means contact or overlap. We do not measure penetration."""
    if not np.isfinite(offset) or abs(offset) > 2:
        raise ValueError("Use a finite offset in [-2, 2] mm for this fixture")
    if not intervals:
        raise ValueError("No part reaches the probe strip. Check units and transforms")
    nearest = min(max(a - offset, offset - b, 0.0) for a, b in intervals)
    return max(nearest - 10.0, 0.0)


def load(directory):
    record = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected = [directory / f"part-{i:03d}.obj" for i in range(record["parts"])]
    if not expected or set(expected) != set(directory.glob("part-*.obj")):
        raise ValueError("The part list does not match the manifest")
    if not np.allclose(record["input_bounds"], bracket().bounds, rtol=0, atol=1e-6):
        raise ValueError("Unexpected bounds for the U bracket in mm")
    intervals = []
    for path in expected:
        mesh = trimesh.load(path, force="mesh", process=False)
        if mesh.is_empty or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"Invalid vertices in {path}")
        section = span(mesh.vertices)
        if section is not None:
            intervals.append(section)
    return sorted(intervals)


def check():
    piece = bracket()
    if span(piece.vertices) != (-18, 18):
        raise AssertionError("A single hull must block the slot")
    if span([(1, 10), (3, 10), (3, 14)]) is not None:
        raise AssertionError("The bottom bar must stay outside the strip")
    if span([(0, 16), (4, 20), (0, 24)], 17, 18) != (0, 2):
        raise AssertionError("Sloped edges must be clipped at both strip boundaries")
    for intrusion, offset, want in [(0, 0, 2), (1.5, 0, .5), (0, -1, 1), (0, 2, 0)]:
        sides = [(-18, -12 + intrusion), (12 - intrusion, 18)]
        if clearance(sides, offset) != want or clearance([(-18, 18)], offset) != 0:
            raise AssertionError((intrusion, offset))
    print("Closed 4032 mm^3 bracket, clipped spans and gauge checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", type=Path, metavar="BRACKET.obj")
    group.add_argument("--parts", type=Path, metavar="FOLDER")
    parser.add_argument("--offset", type=float, default=0.0, help="x offset in mm")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.write:
        obj = bracket().export(file_type="obj", include_normals=False)
        with args.write.open("x", encoding="utf-8") as stream:
            stream.write(obj)
    else:
        intervals = load(args.parts)
        gap = clearance(intervals, args.offset)
        print("x intervals at 18 <= y <= 22 mm:", intervals)
        print(f"offset={args.offset:g} mm, lateral clearance={gap:.6f} mm")
        if not gap:
            print("Contact or overlap")


if __name__ == "__main__":
    main()
