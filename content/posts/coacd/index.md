---
title: "用 CoACD 分解碰撞网格并检查凹槽间隙"
date: 2025-04-03
lastmod: 2026-12-27
draft: false
tags: ["CoACD", "Mesh Processing", "Collision Geometry"]
categories: ["三维视觉"]
authors: ["chase"]
images: ["assets/convex-parts-opening.webp"]
summary: "用 U 形开口解释凸分解，演示 CoACD 网格检查、逐块导出与可视化，并说明阈值单位和物理引擎加载边界。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用 U 形开口解释凸分解，演示 CoACD 网格检查、逐块导出与可视化，并说明阈值单位和物理引擎加载边界。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python、三角网格与碰撞几何"
reading_focus: "用夹爪尺寸检验凸分解后留下的开口，再到仿真引擎复查。"
related_posts:
  - "/posts/thesis/coacd"
  - "/posts/open3d/introduction"
---

在屏幕上看，杯子的把手明明有孔，仿真里的手指却伸不进去。碰撞检测用的形状，和屏幕上画出的形状，可能相差一个孔。

<!-- reading-guide -->

## 先确认输入与输出的用途

CoACD 是面向碰撞几何的近似凸分解方法。输入是三角网格，输出是多个凸组件；它不是纹理简化器，也不保证物体所有功能孔洞在任意阈值下都保留。

本文演示 Python 分解与 Open3D 检查，并保留已有分解结果用于对照。

### 为什么不能只取一个凸包

想象一个 U 形支架，中央开口要让细杆穿过。凸集要求任意两点之间的整条线段都在集合内；因此，单个凸包只要包含两侧支臂，也会填入它们之间原本空着的区域。渲染模型仍有开口，碰撞模型却可能把细杆挡住。

用左臂、底座、右臂三个凸长方体的**并集**，就能表达这个理想 U 形轮廓。每一块各自是凸的，并集不必是凸的；这正是“多个凸组件”能保留凹结构的原因。真实网格的分解数量和切面由算法与参数决定，不一定恰好是这三块。

<figure class="article-figure">
{{< post-image src="assets/convex-parts-opening.webp" alt="同一 U 形轮廓的三种表达：原始模型保留开口，单个凸包填满开口，三个独立凸组件的并集保留开口" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">二维理想轮廓说明集合表示的差异。三块长方体是便于解释的人工划分，不是某次 CoACD 分解结果；实际碰撞引擎还需保留各组件的独立形状与正确变换。</span></figcaption>
</figure>

因此，验收至少包含两步：先检查分解后的组件并集是否保留关键开口，再在最终引擎中让测试几何体通过该开口。只看到组件数增加，或把颜色区分开的零件截图保存下来，都不足以证明碰撞行为正确。

## 安装与版本记录

```bash
python -m pip install coacd trimesh numpy
python -m pip show coacd trimesh numpy
```

在独立环境中运行，记录版本和输入模型。分解与导出不依赖 Open3D；可视化放在另一个进程中，需要时再安装 `open3d` 或相应平台的 `open3d-cpu`。两者使用同一导入名，不应混装。

## 一个可复用的分解脚本

下载 [decompose.py](decompose.py)，运行 `python decompose.py doll.obj output-parts`。把 `doll.obj` 换成本地的三角网格。如果手边没有模型，可以先用[下文的 U 形件](#slot-test)。每次都指定新输出目录，保留旧实验。

```python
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
```

每块单独导出，便于在物理引擎中配置为多个碰撞体。如果把所有块合成一个资产，而引擎又对整个资产取一次凸包，孔洞会再次消失。`manifest.json` 记录显式参数、该版本的默认参数签名及输入摘要；实际工程还应记录网格的物理单位。

### 在单独进程中读取与显示

下载 [view_parts.py](view_parts.py)。`python view_parts.py output-parts --check-only` 只检查读取与包围盒；有图形会话时去掉 `--check-only` 查看各组件。这个进程只导入 Open3D，不导入 CoACD。

```python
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
```

本文在 Linux / Python 3.10、CoACD 1.0.14 与 Open3D CPU 0.19.0 的组合中，复现过“先导入 CoACD，再导入 Open3D”时的原生库崩溃；崩溃发生在读取网格之前。

拆分进程后，L 形网格的分解、导出和重新读取通过。这个记录仅对应所测组合，不代表所有版本都冲突；若遇到类似问题，可用 `python -X faulthandler` 定位阶段，不要把导入失败直接归因于网格拓扑。

![分解前的原始网格历史截图](ori_coacd.jpg)

![CoACD 分解后以不同颜色显示的凸组件历史截图](coacd.jpg)

## 调参先看什么

| 参数或设置 | 作用 | 注意事项 |
| --- | --- | --- |
| `threshold` | 控制允许的近似凹度 | 先确认归一化或真实单位模式 |
| `preprocess_mode` | 控制流形预处理 | 关闭前确认输入是有效实体，预处理也可能改变细节 |
| `mcts_iterations` / `mcts_max_depth` | 控制搜索预算 | 更多计算不等于每个模型都获得更好结果 |
| `max_convex_hull` | 限制最终组件数量 | 强制合并可能超出原凹度阈值 |
| `seed` | 固定随机采样 | 同时固定库版本和其他参数 |
{.table-readable}

Python 参数名与命令行短选项不同，使用 `inspect.signature` 检查已安装版本，不沿用未定义的 `max_iter`。新版本提供 `real_metric=True` 时，可在米制网格上按真实长度设置阈值；旧版本未必支持，默认归一化模式不能直接把 `0.05` 解释成 5 cm。

以上接口与模式说明见[作者仓库的参数文档](https://github.com/SarahWeiii/CoACD)。

## 与 V-HACD 如何比较

两者都用凸组件近似非凸网格。CoACD 重点在碰撞感知度量、直接网格切割与多步搜索；不能因此一概推断它总是更精确，或 V-HACD 可以实时处理所有大网格。

公平比较需固定输入尺度、预处理、组件/顶点预算，并记录具体实现与版本。除了耗时和组件数，还要测试关键孔洞能否通过、抓手接触是否合理，以及物理引擎加载后是否保持这些性质。


## 夹爪还能穿过分解后的开口吗？ {#worked-case}

假设原模型有一条 24 mm 宽的直槽，凸近似在两侧各向槽内伸出 1.5 mm，最窄处就只剩 21 mm。宽 20 mm 的指尖居中时，两侧各剩 0.5 mm。

若测试要求每侧至少留 1 mm，这组分解就不合格。把指尖沿插入路径逐段扫过，在最终碰撞模型上记录最小间隙。只比较整体体积，槽口这一小片误差很容易被大块实体淹没。

### 从空目录复查一次直槽 {#slot-test}

下载 [opening_probe.py](opening_probe.py) 和上面的分解脚本，放入同一空目录。量规沿 z 轴穿过整件，横截面宽 20 mm、高 4 mm，中心在 y = 20 mm。U 形件外宽 36 mm，底座厚 6 mm，左右两臂各宽 6 mm，内侧边位于 x = ±12 mm。先在纸上算，量规居中时应有 2 mm 横向间隙。

```bash
python -m pip install coacd==1.0.14 trimesh==4.12.2 numpy==2.2.6 scipy==1.15.3
python opening_probe.py --check
python opening_probe.py --write bracket.obj
python decompose.py bracket.obj ordinary
python decompose.py bracket.obj merged --max-parts 1
python opening_probe.py --parts ordinary
python opening_probe.py --parts ordinary --offset 1.5
python opening_probe.py --parts merged
```

脚本从每个 OBJ 的顶点独立取凸包。由于量规沿 z 轴贯穿全程，可以把每块投影到 xy 平面，裁出 18 ≤ y ≤ 22 mm 的窄带，求其中最靠近量规的横坐标。斜边可能在带内穿过边界，脚本会补算交点。把各块的顶点合起来再取一次凸包会直接封住槽口。

| 模型 | 量规居中 | 向右偏 1.5 mm |
| --- | ---: | ---: |
| 设计尺寸 | 2.00 mm | 0.50 mm |
| 默认阈值 0.05，导出 3 块 | 1.56 mm | 0.49 mm |
| 要求至多 1 块，实际导出 1 块 | 接触或重叠 | 接触或重叠 |

这次用 Linux x86-64、Python 3.10.12、单个 OpenMP 线程和种子 42。默认分解后，左臂最靠内的 x 约为 −11.557 mm，右臂约为 11.992 mm。居中时左侧更紧，右移后右侧更紧，所以不能直接拿 1.56 减 1.5。限制块数时程序还打印了合并警告，我检查了清单、逐块文件和重载结果，表中按实际输出计数。

另在装有 Open3D CPU 0.19.0 的独立环境里，分别对两个目录执行 `python view_parts.py 目录名 --check-only`，确认全部组件都能读回。这里测的是给定方向的横向余量。若要斜插、绕轴转动，或者引擎还会设置碰撞边距，需要在最终模型中另测完整路径。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 同一份带槽网格有两种分解，一份 4 块，一份 9 块。应直接选择 4 块的结果吗？</summary>

先确认输入的单位、拓扑和连通分量，再选一条穿过槽口的测试路径。若 4 块的近似填平了凹槽，就可能把本可通过的位置判成碰撞。结合槽宽误差、块数和耗时，才能比较两组参数。

[回看分解参数的选择依据](#调参先看什么)

</details>

<details class="blog-question">
<summary>2. 导出前把每个凸块都移到自己的中心，重载后形状还在，槽口为什么消失了？</summary>

各块的局部形状没变，块与块之间的相对位置却丢了。要么始终保留原坐标，要么逐块保存局部到原模型的变换，重载时按原变换组装。只看单块预览很难发现这个错误。

[回看所有凸块的独立重载](#在单独进程中读取与显示)

</details>

**动手验收** 在独立进程里同时重载全部凸块，叠加原网格。固定模型单位和测试路径，对比两组参数的槽口间隙、块数、近似误差与耗时。
