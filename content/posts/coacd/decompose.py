import argparse
import hashlib
import inspect
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import coacd
import numpy as np
import trimesh

parser = argparse.ArgumentParser()
parser.add_argument("mesh")
parser.add_argument("output")
parser.add_argument("--threshold", type=float, default=0.05)
parser.add_argument("--max-parts", type=int)
args = parser.parse_args()
if not 0 < args.threshold <= 1:
    parser.error("请在归一化示例中使用 (0, 1] 范围内的阈值")
if args.max_parts is not None and args.max_parts < 1:
    parser.error("组件数上限必须为正整数")

mesh = trimesh.load(args.mesh, force="mesh")
if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
    raise ValueError("需要非空三角网格")
if not np.isfinite(mesh.vertices).all() or mesh.faces.shape[1] != 3:
    raise ValueError("输入包含非有限坐标或非三角面")
print("bounds:", mesh.bounds, "watertight:", mesh.is_watertight)
print("run_coacd:", inspect.signature(coacd.run_coacd))

destination = Path(args.output)
destination.mkdir(parents=True, exist_ok=False)
start = perf_counter()
parameters = {"threshold": args.threshold, "seed": 42}
if args.max_parts is not None:
    parameters["max_convex_hull"] = args.max_parts
parts = coacd.run_coacd(
    coacd.Mesh(mesh.vertices, mesh.faces),
    **parameters,
)
if not parts:
    raise RuntimeError("分解没有返回组件")
seconds = perf_counter() - start
print(f"parts={len(parts)}, seconds={seconds:.3f}")

for index, (vertices, faces) in enumerate(parts):
    part = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    part.export(destination / f"part-{index:03d}.obj")

manifest = {
    "input": Path(args.mesh).name,
    "sha256": hashlib.sha256(Path(args.mesh).read_bytes()).hexdigest(),
    "versions": {name: version(name) for name in ("coacd", "trimesh", "numpy")},
    "parameters": parameters,
    "api_signature": str(inspect.signature(coacd.run_coacd)),
    "input_bounds": mesh.bounds.tolist(),
    "parts": len(parts),
    "seconds": seconds,
}
(destination / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
)
