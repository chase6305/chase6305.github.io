"""Check the Lento article's arithmetic and optional pinned RPent geometry.

Use Python 3.10+. The default checks need only the standard library.
For --source, save these two raw files under their basenames in one directory:
https://github.com/RLinf/RPent/blob/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/libero/lento/observation.py
https://github.com/RLinf/RPent/blob/ab9af4932367e65c9bf5f7f3fad2691fee671df8/components/tools/lento/state_format.py
Only the selected definitions are loaded, after checking both file digests.
The synthetic camera and point selector do not exercise model inference or robotics.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import statistics
import time
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

DIGESTS = {
    "observation.py": "a7009ded59dc653eb9d630a765e3ec6d7d9a193fe42e1320957c59cad8fbc40f",
    "state_format.py": "727deecbf83993e1a8dd83524d7976ace1952f0165d22b8019d877965b386eba",
}
FRANKA = {
    "Base Qwen": (7, 2, 2, 1),
    "Lento": (10, 7, 8, 8),
    "GPT-6 Astra": (10, 10, 10, 9),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def world(col, row, depth, shift=0):
    """One example camera, metric optical depth, world rotation diag(1,-1,-1)."""
    return (0.4 + (col + shift - 256) * depth / 500,
            0.1 - (row + shift - 256) * depth / 500, 0.8 - depth)


def arithmetic():
    episodes = sum((1649, 2296, 1870, 769))
    cells = sum((20632, 25163, 54124, 8332))
    check(episodes == 6253 + 331 == 6584, "episode split")
    check(cells == 102865 + 5386 == 108251, "cell split")
    print(f"Dataset: {episodes} episodes, {cells} cells")
    scores = list(map(Decimal, "84.87 64 39.21 39.50 76.67 8.33 31.82 65.50 55.50 59".split()))
    seen, unseen = sum(scores[:4]) / 4, sum(scores[4:]) / 6
    overall = sum(scores) / 10
    check((seen, unseen, overall) == tuple(map(Decimal, ("56.895", "49.47", "52.44"))),
          "Table 1 split means")
    print(f"Table 1: {seen=}, {unseen=}, {overall=}")
    recovered = "74.10 61.25 62 29.33 25.77 54.17 19.23"
    check(sum(map(Decimal, recovered.split())) / 7 == Decimal("46.55"), "Table 15")
    for failed in (50, 70):
        print(f"Recovered: {(70-30)/100:.2%} overall, {(70-30)/failed:.2%} given failure")
    for (name, counts), expected in zip(FRANKA.items(), (12, 33, 39), strict=True):
        check(sum(counts) == expected, name)
        print(f"{name}: {sum(counts)}/40 = {sum(counts)/40:.1%}")
    print(f"Mean latency ratios: action {11.10/0.89:.2f}, episode {165.9/70.8:.2f}")
    print(f"Wait ratio: {1380/97:.2f}")
    for shift, expected in [(0, (0.46, 0.13, 0.20)), (0.5, (0.4606, 0.1294, 0.20))]:
        point = world(306, 231, 0.6, shift)
        check(math.dist(point, expected) < 1e-12, "camera example")
        print(f"World (m), pixel shift {shift}: {tuple(round(x, 4) for x in point)}")


def dynamic_report(path):
    """Recompute Table 5 rows from RUAInfer's public three-seed summary."""
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() ==
          "8a892101c62d85117d2e9908e760e2d8af5adf89e6af72624713be71bd90e375",
          "Expected RUAInfer 243f48a, LIBERO-Dynamic L1 three-seed summary")
    report = json.loads(data)
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    result = {}
    for name, expected in [("Lento-Async", [9, 21, 19, 10]), ("PEAR-Native", [12, 14, 13, 5])]:
        rows = [r for r in report["per_seed"] if r["model"].startswith(name)]
        check(sorted(r["seed"] for r in rows) == [0, 1, 2], "seed coverage")
        for row in rows:
            check(all(row["by_suite"][s]["n"] == 10 for s in suites), "suite denominator")
            check(sum(row["by_suite"][s]["succ"] for s in suites) == row["succ"],
                  "suite successes")
        counts = [sum(row["by_suite"][s]["succ"] for row in rows) for s in suites]
        check(counts == expected, "counts by suite")
        rates = [row["succ"] / row["n"] for row in rows]
        summary = next(r for r in report["summary"]
                       if r["model"] == rows[0]["model"] and r["suite"] == "overall")
        check(summary["n"] == 120 and sum(counts) == summary["succ"], "total counts")
        check(math.isclose(statistics.mean(rates), summary["sr_2000"]), "mean success")
        check(math.isclose(statistics.stdev(rates), summary["seed_std"]), "sample deviation")
        for key in ["wall_s", "coder_or_llm_s"]:
            check(math.isclose(statistics.mean(r[key] for r in rows), summary[key]), key)
        print(f"{name}: {counts} -> {sum(counts)}/120, "
              f"{statistics.mean(rates):.2%} +/- {statistics.stdev(rates):.2%}, "
              f"episode {summary['wall_s']:.1f} s")
        result[name] = counts
    return result


def probe(directory):
    sources = {}
    for name, digest in DIGESTS.items():
        data = (directory / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {name}")
        sources[name] = data

    import numpy as np

    scope = {"np": np, "time": time, "deepcopy": deepcopy}
    selected = {"backproject_depth_to_world", "backproject_pixel_to_world",
                "MolmoSurfaceGrounding"}
    for name, data in sources.items():
        tree = ast.parse(data, name)
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in selected]
        exec(compile(tree, name, "exec"), scope)
    depth = np.full((240, 320), 0.6)
    depth[2, 3] = 0.0
    k = np.array([[500, 0, 256], [0, 500, 256], [0, 0, 1]])
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [0.4, 0.1, 0.8]
    grid = scope["backproject_depth_to_world"](depth, k, transform)
    pixel = scope["backproject_pixel_to_world"]
    for col, row in ((0, 0), (306, 231), (319, 239), (104, 39)):
        np.testing.assert_allclose(grid[row, col], world(col, row, 0.6), atol=1e-12, rtol=0)
        half, error = pixel(depth, k, transform, col, row)
        check(error is None, "unexpected pixel error")
        np.testing.assert_allclose(half, world(col, row, 0.6, 0.5), atol=1e-7, rtol=0)
    check(np.isnan(grid[2, 3]).all(), "invalid depth")
    check(pixel(depth, k, transform, 3, 2)[0] is None, "zero-depth point")

    frame = SimpleNamespace(rgb=np.zeros((240, 320, 3), dtype=np.uint8),
                            world_xyz=grid, depth_meters=depth)
    record = SimpleNamespace(observation_id="frame1", episode_id="demo", frame=lambda _: frame)
    cache = SimpleNamespace(current=record, get=lambda: record)
    answer = SimpleNamespace(found=True, point_xy=(306, 231), image_size=(320, 240))
    client = SimpleNamespace(ground_surface=lambda rgb, query: answer)
    locator = scope["MolmoSurfaceGrounding"](client, cache)
    result = locator.ground("red block")
    np.testing.assert_allclose(result["world_xyz"], world(306, 231, 0.6), atol=1e-12, rtol=0)
    for coords, size in [((3, 2), (320, 240)), ((320, 0), (320, 240)),
                         ((0, 0), (240, 320)), ((float("nan"), 1), (320, 240))]:
        answer.point_xy, answer.image_size = coords, size
        check(not locator.ground("red block")["found"], "invalid point accepted")
    answer.point_xy, answer.image_size = (306, 231), (320, 240)

    def change_frame(rgb, query):
        cache.current = object()
        return answer

    client.ground_surface = change_frame
    check(not locator.ground("red block")["found"], "stale observation accepted")
    check(len(locator.measurements) == 1, "unexpected measurement retained")
    print("RPent ab9af493: grid, half-pixel, valid and invalid synthetic observations passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="directory containing the two pinned files")
    parser.add_argument("--dynamic", type=Path, help="RUAInfer three-seed JSON from article")
    args = parser.parse_args()
    if args.dynamic:
        dynamic_report(args.dynamic)
    arithmetic()
    if args.source:
        probe(args.source)
