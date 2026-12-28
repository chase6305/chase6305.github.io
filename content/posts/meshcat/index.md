---
title: "用 MeshCat 显示三维场景与机器人坐标变换"
date: 2025-04-01
lastmod: 2026-12-27
draft: false
tags: ["MeshCat", "3D Visualization", "Robotics"]
categories: ["机器人技术"]
authors: ["chase"]
summary: "用 MeshCat Python 客户端构建几何场景，理解父子变换与对象更新，并配置受保护的远程浏览器查看。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "用 MeshCat Python 客户端构建几何场景，理解父子变换与对象更新，并配置受保护的远程浏览器查看。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python、齐次变换与浏览器基础"
reading_focus: "在小场景里转动父节点，检查子节点的局部坐标和世界坐标。"
related_posts:
  - "/posts/open3d/introduction"
  - "/posts/robotics/kinematics/pinocchio"
math: true
---

在 Python 中移动一个坐标系，浏览器里的模型也跟着移动。中间经过三步。客户端用 `meshcat.Visualizer` 指定场景树里的节点并发送更新，服务器转发消息，浏览器用 three.js 绘制结果。

<!-- reading-guide -->

## Python 客户端、服务器和浏览器各做什么

读示例时要分清调用层次。Python 代码通常操作可视化对象，底层协议里的 JSON 或 MsgPack 描述的是客户端和服务之间传递的数据。

参考：[meshcat-python](https://github.com/rdeits/meshcat-python)、[MeshCat 查看器](https://github.com/rdeits/meshcat)。

## 安装与最小场景

```bash
python -m pip install meshcat numpy
python -m pip show meshcat
```

如果只想核对矩阵，先运行[文末的离线例子](#worked-case)。要查看交互场景，再保存下方程序并打开它打印的地址。坐标单位由应用约定，示例按米理解。`set_transform` 使用 $4\times4$ 齐次矩阵，平移位于最后一列。

先确认开发机器的网络隔离或防火墙策略。本文核对的 meshcat-python 0.3.2 虽会打印 `127.0.0.1` URL，但其 HTTP 服务启动代码未限定监听地址；**打印本地 URL 不代表只监听本机**。不要在不受保护的共享服务器上直接运行这个默认服务，远程使用前还要确认下文的两个服务端口。

```python
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np

vis = meshcat.Visualizer()
print("Viewer URL:", vis.url())

vis["demo/cube"].set_object(
    g.Box([0.4, 0.4, 0.4]), g.MeshLambertMaterial(color=0x79A9D1)
)
vis["demo/cube"].set_transform(tf.translation_matrix([0.6, 0, 0.2]))
vis["demo/sphere"].set_object(
    g.Sphere(0.2), g.MeshLambertMaterial(color=0x99C7AA)
)
vis["demo/sphere"].set_transform(tf.translation_matrix([-0.6, 0, 0.2]))
vis["demo/cylinder"].set_object(g.Cylinder(0.6, 0.15))
# three.js 圆柱的高度沿局部 Y 轴；旋转后让它沿世界 Z 轴直立。
cylinder_pose = tf.translation_matrix([0, 0.5, 0.3]) @ tf.rotation_matrix(
    np.pi / 2, [1, 0, 0]
)
vis["demo/cylinder"].set_transform(cylinder_pose)

# 四面体：顶点和三角面分别是 (N, 3) 与 (M, 3)。
vertices = np.array([
    [0, 0, 0], [0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.4]
], dtype=np.float32)
faces = np.array([
    [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]
], dtype=np.int32)
vis["demo/tetrahedron"].set_object(g.TriangularMeshGeometry(vertices, faces))
input("Open the viewer, then press Enter to finish...\n")
```

几何体以自己的局部坐标建模：圆柱默认沿 Y 轴，不是 Z 轴。这里先绕 X 轴旋转，再平移，使高度为 0.6 的圆柱中心位于 z=0.3、底面接触 z=0；矩阵乘法顺序不能交换。`Cylinder` 仍是圆柱，不会因命名为 `cone` 变成圆锥。需要特殊几何时，应使用已确认支持的几何参数或导入真实网格。

局部轴的实现可对照 [three.js CylinderGeometry 源码](https://github.com/mrdoob/three.js/blob/master/src/geometries/CylinderGeometry.js)，其中高度写入顶点的 Y 分量。

![MeshCat 浏览器查看器中的历史几何体演示](meshcat.png)

## 场景树与局部变换

路径形成父子关系，例如 `robot/arm/tool`。对父节点设置变换，会影响所有子节点；工具在世界坐标中的位姿是沿路径的局部变换连乘。

常用操作片段，放在上面完整场景的 `input(...)` 之前：

```python
vis["demo/cube"].set_property("visible", False)
vis["demo/cube"].set_property("visible", True)
vis["demo/cube"].set_transform(tf.translation_matrix([0.8, 0, 0.2]))
vis["demo/tetrahedron"].delete()  # 只删除这个子树
```

更新运动时优先复用对象并改变变换，不必每帧重新发送大网格。先确认物体的局部轴与机器人 FK 轴一致，再连接实时数据。

## 远程查看与安全边界

远程服务器通常不会替你打开本机浏览器。确认服务监听地址和实际端口，再使用 SSH 本地转发，例如：

```bash
ssh -L 7000:127.0.0.1:7000 user@server
```

`7000` 只是示例，必须与 `vis.url()` 和服务配置一致。用 `ss -ltnp` 检查实际监听：浏览器使用 HTTP/WebSocket 端口，Python 客户端另使用 ZeroMQ 端口，两者都需要保护。SSH 隧道只提供访问路径，不会自动收窄原服务的监听范围；应使用已配置的网络隔离、防火墙或经验证的服务端绑定设置。不要直接暴露公网，访问控制和身份认证需要独立处理。

版本核对依据：[meshcat-python 服务启动实现](https://github.com/meshcat-dev/meshcat-python/blob/v0.3.2/src/meshcat/servers/zmqserver.py)。升级后应再次检查实际监听，而不是依赖本文的旧版本默认值。

## 排障顺序

1. 浏览器完全打不开：检查服务器进程、URL、端口与转发。
2. 页面打开但场景不更新：查看浏览器 WebSocket 和脚本错误，确认客户端连接的是同一服务。
3. 几何体不可见：检查尺度、相机、透明度、父节点可见性和矩阵方向。
4. 动画抖动：检查发送频率与时间戳；MeshCat 是可视化工具，不是硬实时控制通道。

底层协议会随查看器版本变化，不应使用未经该版本文档确认的 `set_render_callback` 等消息。普通使用先从 Python 客户端公开 API 开始。


## 父节点转了 90°，子节点应该移到哪里？ {#worked-case}

父节点在世界系的 (1, 0, 0) m，绕世界 z 轴按右手规则旋转 +90°。子节点沿父系 x 轴偏移 0.2 m。这个局部偏移转到世界系后指向正 y，子节点应落在 (1, 0.2, 0) m。

把两个节点的原点都画成小球，再画一条连线。若子节点落在 (1.2, 0, 0) m，先查是否直接把局部偏移加到了世界坐标。若父节点也偏了，先沿场景树向上找第一个不符合预期的变换。

下载 [transform_check.py](transform_check.py)，在安装了 `meshcat==0.3.2` 和 `numpy==1.26.4` 的环境执行 `python transform_check.py`。脚本把客户端发出的消息存进内存，经过一次 MessagePack 编解码后，按列顺序还原矩阵。它只给子节点设置一次偏移，接下来只改父节点。

| 父节点朝向 | 子节点的世界坐标，单位 m |
| ---: | --- |
| 0° | (1.2, 0, 0) |
| 90° | (1, 0.2, 0) |
| 180° | (0.8, 0, 0) |

再看圆柱。把两端点的局部坐标 (0, ±0.3, 0) 代入，世界高度应为 0 和 0.6 m。交换矩阵顺序后，连圆柱中心都会从 (0, 0.5, 0.3) 变成 (0, −0.3, 0.5)。全程无需启动服务器，因而这一步能单独检查客户端坐标处理，浏览器连接和绘制要分开确认。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 父节点在世界坐标里向右平移 2 米，子节点在父坐标里向左偏 0.5 米。只移动父节点后，哪些数值会变？</summary>

若两套轴方向相同，子节点的世界横坐标是 1.5 米。再把父节点向右移 1 米，世界横坐标变成 2.5 米，而子节点的局部偏移仍为 −0.5 米。若重复叠加世界平移，先查是否把世界坐标写到了子节点。

[回看父子节点的变换复合](#场景树与局部变换)

</details>

<details class="blog-question">
<summary>2. 浏览器已经显示 MeshCat 页面，为什么还看不到刚创建的几何体？</summary>

页面加载和几何消息抵达是两件事。先确认 Python 服务仍在运行，浏览器地址和端口指向本次实例，使用隧道时还要核对本地映射。再在原点添加一个尺寸已知的物体，检查场景路径、变换和相机视角。

[回看空白场景的排查顺序](#排障顺序)

</details>

**动手验收** 用一个几何体记录父节点移动前后的两组局部与世界坐标。将手算位置与显示结果对照，并保留本次服务地址和连接方式。
