import argparse
from pathlib import Path

import numpy as np
import open3d as o3d

parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
parser.add_argument("--check-only", action="store_true")
args = parser.parse_args()
files = sorted(args.directory.glob("part-*.obj"))
if not files:
    raise ValueError("没有找到导出的组件")
rng = np.random.default_rng(42)
visuals = []
for path in files:
    part = o3d.io.read_triangle_mesh(str(path))
    if not part.has_vertices() or not part.has_triangles():
        raise ValueError(f"组件为空: {path.name}")
    points = np.asarray(part.vertices)
    if not np.isfinite(points).all():
        raise ValueError(f"组件含非有限坐标: {path.name}")
    print(path.name, "bounds:", part.get_min_bound(), part.get_max_bound())
    part.compute_vertex_normals()
    part.paint_uniform_color(rng.uniform(0.25, 0.9, 3))
    visuals.append(part)
if not args.check_only:
    o3d.visualization.draw_geometries(visuals, window_name="CoACD parts")
