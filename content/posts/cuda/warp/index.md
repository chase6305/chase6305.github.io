---
title: "CUDA 的硬件 warp 与 NVIDIA Warp 编程库有什么区别"
date: 2025-04-11
lastmod: 2026-12-30
draft: false
tags: ["CUDA", "GPU Programming", "NVIDIA Warp"]
categories: ["编程开发"]
authors: ["chase"]
images: ["assets/cuda-warp-vs-library.webp"]
summary: "区分 CUDA 硬件 warp 与 NVIDIA Warp 库，说明 SIMT、分支、shuffle、核函数和自动微分的正确使用边界。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "区分 CUDA 硬件 warp 与 NVIDIA Warp 库，说明 SIMT、分支、shuffle、核函数和自动微分的正确使用边界。"
contentLanguage: "zh-CN"
reading_prerequisites: "GPU 线程模型与 Python"
reading_focus: "用线性线程编号确定 warp 分组，检查哪些线程参与数据交换。"
related_posts:
  - "/posts/ai/distributed-training-memory"
  - "/posts/cuda/gcc"
math: true
---

一个用 NVIDIA Warp 编写的 kernel 在 GPU 上运行时，可能用到许多个 CUDA warp。前者是 Python 数值计算库，后者是 GPU 执行模型里的线程组。

<!-- reading-guide -->

库的用法见 [NVIDIA Warp 文档](https://nvidia.github.io/warp/)和[源码仓库](https://github.com/NVIDIA/warp)。

![CUDA 中的 32 线程组与 NVIDIA Warp 的 Python 到 CPU 或 GPU 编译执行流程对比](assets/cuda-warp-vs-library.webp "左侧说明 GPU 线程如何分组，右侧说明库如何把 kernel 编译并启动。一个库 kernel 的执行可以涉及许多 CUDA warp。")

---

## **1. CUDA Warp（硬件/编程模型概念）**

### **1.1 定义与核心概念**

- **定义**：
  CUDA Warp 是 NVIDIA GPU 的线程调度单位，由 **32 个连续线程** 组成（Volta 架构后支持独立线程调度）。
- **核心特性**：
  - **SIMT 执行模型**：同一 Warp 内的线程执行相同指令，但处理不同数据。
  - **分支发散**：同一 Warp 的活跃线程走不同路径时，可能降低有效吞吐；影响大小取决于工作负载。
  - **内存访问优化**：需对齐和连续的全局内存访问（合并内存事务）。
- **目标**：
  最大化 GPU 吞吐量，通过减少分支发散和优化内存访问提升性能。

### **1.2 Warp 的关键特性**

#### **(1) 线程调度**

- GPU 以 Warp 为单位调度线程到流多处理器（SM）。
- 每个 SM 可同时管理多个活跃的 Warp，通过上下文切换隐藏内存延迟（Latency Hiding）。

#### **(2) 内存访问模式**

- **合并内存访问（Coalesced Memory Access）**：
  - 同一 Warp 的线程访问全局内存时，若地址连续且对齐，GPU 可合并为少数内存事务。
  - 跨距或不对齐的访问可能增加内存事务；需要结合缓存命中与实际带宽判断代价。
- **共享内存（Shared Memory）**：
  - 共享内存可以复用数据、重排访问，但也会占用每个 SM 的有限容量，并可能产生 bank conflict。

#### **(3) 分支发散处理**

- 若 Warp 内线程的条件分支不同，GPU 会执行所有分支路径，跳过不满足条件的线程。
- 分歧路径可能降低有效吞吐，但实际耗时还受分支长度、活跃掩码、访存与调度影响，不能简单等同于两条路径耗时相加。

### **1.3 Warp 的使用方式**

#### **(1) 显式控制线程逻辑**

- 通过 `threadIdx.x` 计算线程在 Warp 内的位置：

  ```c
  // 仅适用于一维 thread block；多维 block 先展平成线性索引。
  int lane_id = threadIdx.x % 32;  // Warp 内的线程编号（0~31）
  int warp_id = threadIdx.x / 32;  // Warp 的索引
  ```

- 利用 `lane_id` 进行 Warp 内的数据交换（如 Shuffle 指令）。

#### **(2) 避免分支发散**

- **优化分支条件**：尽量让同一 Warp 内的线程走相同分支。

  ```c
  // 差：可能导致分支发散
  if (threadIdx.x % 2 == 0) { ... } else { ... }

  // 示意：按完整 warp 分组；仅在允许重排工作且不改变语义时使用
  if ((threadIdx.x / 32) % 2 == 0) { ... } else { ... }
  ```

#### **(3) 使用 Warp 级原语**

- **Shuffle 指令**（Warp Shuffle Functions）：
  - 允许同一 Warp 内的线程直接交换数据，无需通过共享内存。
  - 例如 `__shfl_sync()`、`__shfl_up_sync()` 等函数。

  ```c
  int value = __shfl_sync(0xffffffff, input_value, src_lane);
  ```

#### **(4) Warp 级规约（Reduction）**

- 在 Warp 内进行高效规约（如求和、最大值）：

  ```c
  for (int offset = 16; offset > 0; offset /= 2)
      value += __shfl_down_sync(0xffffffff, value, offset);
  ```

上面的全掩码 shuffle 规约要求同一 warp 的 32 个线程都参与，且按同一掩码调用；结果仅在 lane 0 是完整和。尾部不满的 warp 或条件执行需要另行设计参与掩码和规约逻辑。独立线程调度也不允许依赖隐式同步。参见 [NVIDIA Warp 级原语说明](https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/)。

### **1.4 优化技巧**

1. **最小化分支发散**：
   - 重构代码，确保同一 Warp 的线程执行相同分支。
   - 使用掩码（如 `__ballot_sync()`）统计条件满足的线程数。

2. **内存访问对齐**：
   - 确保全局内存访问是连续的（如 `threadIdx.x` 对应内存地址连续）。
   - 使用 `cudaMallocPitch` 处理二维数组的内存对齐。

3. **利用活跃 Warp 隐藏延迟**：
   - 提高内核的“Occupancy”（SM 中活跃 Warp 的比例），通过调整线程块大小和共享内存使用。

4. **避免 Warp 内线程的负载不均衡**：
   - 均匀分配任务，避免部分线程空闲。

#### 先把多维线程编号展开

前面的 `threadIdx.x % 32` 只用于一维 block。多维 block 的线性线程编号按 x 最快变化的顺序计算：

```c
unsigned linear_id = threadIdx.x + blockDim.x *
                     (threadIdx.y + blockDim.y * threadIdx.z);
unsigned lane_id = linear_id % warpSize;
unsigned warp_id = linear_id / warpSize;
```

例如 `blockDim=(16,4,1)` 共 64 个线程：第一个 warp 包含 y=0 与 y=1 的两行，每行 x 从 0 到 15；第二个包含 y=2 与 y=3。若只看 x，两个不同 lane 会得到相同编号。这里说的是同一 block 内的编号，不能据此推出不同 block 的执行先后。[CUDA 编程指南的线程组织](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#thread-hierarchy)

#### 占用率不是越高越好的成绩单

Occupancy 描述一个 SM 上活跃 warp 数量相对硬件上限的比例，不等于“GPU 有用计算比例”。增加活跃 warp 可能帮助隐藏等待，但如果为了提高占用率而过度限制寄存器，导致数据溢出到局部内存，执行时间反而可能增加。

比较配置时，固定输入与数值结果，先预热，再用能够覆盖 GPU 实际执行的计时方法记录耗时，并结合寄存器、共享内存和访存指标解释原因。首次 JIT 编译、CPU→GPU 复制和 kernel 计算应按测量目的分开或明确合并；只测 Python 发起异步调用的时间，不能作为 GPU 完成时间。[NVIDIA 的 Occupancy 说明](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

### **1.5 使用场景**

- **高性能计算**：如矩阵运算、物理模拟、深度学习推理。
- **优化方向**：
  - 减少分支发散（重组线程逻辑）。
  - 合并内存访问（连续地址对齐）。
  - 利用 Warp 级原语（如 Shuffle 指令）。

### **1.6 示例代码（CUDA C++）**

#### **(1) 向量加法与尾部边界** {#1-向量加法无分支发散}

若 n = 35，每个块启动 32 个线程，第二个块只有 3 个线程需要写回。边界判断必须保留。整块都参与、只有部分值有效、物理线程数不足 32，这三种情况要分开考虑。

```c
__global__ void add_vectors(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] = a[idx] + b[idx];  // 保护尾部线程，避免越界
}
```

#### **(2) Warp 级求和规约**

```c
__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}
```

---

## **2. Warp-Python（高性能 GPU 编程库）**

### **2.1 定义与核心概念**

NVIDIA Warp 把带有 `@wp.kernel` 的 Python 函数编译到目标后端。在下面的 CPU 例子里，`wp.launch` 指定计算范围，`wp.tid()` 给出当前计算元素的索引。即使没有使用 GPU，这套逻辑索引也能正常工作。

例如，向量相加用一维索引 i，矩阵乘法用二维索引 (i, j)。先把每个输出元素归给一个执行实例，再检查多个实例会不会同时写入同一地址。若都要更新同一个计数器，就需要处理写入冲突。

### **2.2 使用场景**

| 任务 | 每个执行实例处理什么 | 最方便的对照 |
| --- | --- | --- |
| 向量相加 | 一个元素 | NumPy 逐项相加 |
| 矩阵乘法 | 输出矩阵的一个元素 | NumPy 矩阵乘法 |
| 共享计数 | 对同一地址原子加一 | 已知的调用次数 |
| 粒子积分 | 一个粒子的位置和速度 | 离散求和公式 |
| 平方误差求导 | 一个分量的误差贡献 | 解析梯度与中心差分 |

### **2.3 安装 Warp**

在独立环境中安装。以下五组数值例子用 Python 3.10.12 和 CPU 后端验证过。

```bash
python -m pip install warp-lang==1.17.0 numpy==2.2.6
```

验证安装：

```python
import warp as wp
print(wp.__version__)
```

### **2.4 示例代码（Warp-Python）**

下载 [warp_examples.py](warp_examples.py)，运行 `python warp_examples.py`。它按顺序组合了本节和 2.5 节的五个片段，后续片段复用首例的导入与初始化。先用 CPU 后端核对数值。若后来迁移到 CUDA，需要明确设备，单独记录初次编译，再预热并在计时边界同步。

Warp 的装饰器编译通常需要能读取 Python 源文件，因此应保存为文件执行，而不是依赖任意字符串 exec 环境。参见 [NVIDIA Warp 官方文档](https://nvidia.github.io/warp/)。

#### **(1) 简单向量加法**

```python
import warp as wp
import numpy as np

# 初始化上下文并明确默认设备；验证后可改为 cuda:0。
wp.init()
wp.set_device("cpu")
rng = np.random.default_rng(42)

# 在选定设备上定义数组
n = 1024
a = wp.array(rng.random(n), dtype=wp.float32)
b = wp.array(rng.random(n), dtype=wp.float32)
c = wp.zeros(n, dtype=wp.float32)

# 定义 GPU 内核（@wp.kernel 装饰器）
@wp.kernel
def add_vectors(a: wp.array(dtype=wp.float32),
                b: wp.array(dtype=wp.float32),
                c: wp.array(dtype=wp.float32)):
    i = wp.tid()  # 获取线程索引
    c[i] = a[i] + b[i]

# 启动内核（指定线程数）
wp.launch(kernel=add_vectors, dim=n, inputs=[a, b, c])

# 将结果拷贝回 CPU
result = c.numpy()
np.testing.assert_allclose(result, a.numpy() + b.numpy(), rtol=1e-6)
print("vector addition passed on", c.device)
```

#### **(2) 矩阵乘法**

```python
@wp.kernel
def matrix_mult(a: wp.array2d(dtype=wp.float32),
                b: wp.array2d(dtype=wp.float32),
                c: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    c[i, j] = 0.0
    for k in range(a.shape[1]):
        c[i, j] += a[i, k] * b[k, j]

# 定义矩阵
a = wp.array(rng.random((64, 64)), dtype=wp.float32)
b = wp.array(rng.random((64, 64)), dtype=wp.float32)
c = wp.zeros((64, 64), dtype=wp.float32)

# 执行矩阵乘法
wp.launch(matrix_mult, dim=(64, 64), inputs=[a, b, c])
np.testing.assert_allclose(c.numpy(), a.numpy() @ b.numpy(), rtol=1e-5, atol=1e-5)
```

#### **(3) 自定义原子操作**

```python
@wp.kernel
def atomic_add_example(counter: wp.array(dtype=wp.int32)):
    wp.atomic_add(counter, 0, 1)  # 原子加操作

counter = wp.zeros(1, dtype=wp.int32)
wp.launch(atomic_add_example, dim=100, inputs=[counter])
np.testing.assert_array_equal(counter.numpy(), [100])
print(counter.numpy())
```

### **2.5 高级功能案例**

#### **(1) 物理模拟（粒子系统）**

```python
@wp.kernel
def update_particles(positions: wp.array(dtype=wp.vec3),
                     velocities: wp.array(dtype=wp.vec3),
                     dt: float):
    tid = wp.tid()
    velocities[tid] += wp.vec3(0.0, -9.8, 0.0) * dt  # 重力加速度
    positions[tid] += velocities[tid] * dt

# 初始化粒子
num_particles = 1000
positions = wp.array(rng.random((num_particles, 3)), dtype=wp.vec3)
velocities = wp.zeros(num_particles, dtype=wp.vec3)
initial = positions.numpy().copy()

# 模拟多步
for _ in range(100):
    wp.launch(update_particles, dim=num_particles, inputs=[positions, velocities, 0.01])

delta_y = -9.8 * 0.01**2 * (100 * 101 / 2)
np.testing.assert_allclose(positions.numpy()[:, 1] - initial[:, 1], delta_y, atol=1e-5)
np.testing.assert_allclose(velocities.numpy()[:, 1], -9.8, atol=1e-5)
np.testing.assert_array_equal(positions.numpy()[:, [0, 2]], initial[:, [0, 2]])
```

**为什么一秒后下降了 4.949 m？** 这里先更新速度，再用新速度更新位置。第 k 步的竖直速度是 −9.8 × k × 0.01 m/s。把第 1 步到第 100 步的位移相加，得到 −4.949 m。连续匀加速模型给出 −4.9 m，差的 4.9 cm 来自积分顺序。若改成先用旧速度更新位置，求和范围就变为 0 到 99，位移为 −4.851 m。

#### **(2) 自动微分（Autograd）**

给定一个数和一个目标，程序会算出两者相差多远。现在反过来问，**把输入调大一点，误差会变大还是变小？** 输入为 −2，目标为 1，误差平方是 9。往右挪到 −1.9，误差平方降到 8.41。只看梯度也能猜到这次变化。损失对输入的导数是 $2(-2-1)=-6$，所以增加 0.1，损失大约减小 0.6。

下面让十个线程分别计算各自的误差平方，累加到同一个数。用 [Warp 的 Tape](https://nvidia.github.io/warp/stable/user_guide/differentiability.html) 记录核函数调用，再从这个总损失向前追溯，分别求出十个输入的梯度。

```python
@wp.kernel
def loss_function(x: wp.array(dtype=wp.float32),
                  y: wp.array(dtype=wp.float32),
                  loss: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    difference = x[tid] - y[tid]
    wp.atomic_add(loss, 0, difference * difference)

# kernel 通过输出数组写结果；wp.launch 不返回一个标量损失。
x = wp.array(rng.random(10), dtype=wp.float32, requires_grad=True)
y = wp.zeros(10, dtype=wp.float32, device=x.device)
loss = wp.zeros(1, dtype=wp.float32, device=x.device, requires_grad=True)

with wp.Tape() as tape:
    wp.launch(loss_function, dim=10, inputs=[x, y], outputs=[loss],
              device=x.device)

tape.backward(loss=loss)
np.testing.assert_allclose(loss.numpy()[0], np.sum(x.numpy() ** 2), rtol=1e-5)
np.testing.assert_allclose(x.grad.numpy(), 2.0 * x.numpy(), rtol=1e-5)
print(x.grad.numpy())
```

这里目标 `y` 全为零，所以每项梯度刚好是对应输入的两倍。换成非零目标时，先逐项减去 `y` 再乘 2。用差分检查时，只改变一个输入分量，其他九个保持原样。

<details>
<summary>再算一次，为什么要分别清空损失和梯度？</summary>

假设输入为 (1, −2)，目标为 (0, 1)。第一次求和得到 10，梯度是 (2, −6)。在相同输入上再跑一次，`wp.atomic_add` 会从原来的 10 继续加。下一次前向求和前执行 `loss.zero_()`，可以让累加从 0 开始。

反向传播也会累加。想用同一份记录再算一次独立的梯度，可以在两次 `tape.backward(loss=loss)` 之间执行 `tape.zero()`。它清空的是梯度，原先的损失数值仍保留在 `loss` 中。

</details>

**如果要对整段运动求导呢？** 上一节落体实验只读最后的位置和速度，算完一步就把新值写回原数组。训练小车时，第二次推多大力取决于第一秒末还差多远。反向求导要用到当时的距离，覆盖它可能让前向轨迹看起来正确，梯度却出了错。

下载 [force_loop.py](/posts/robotics/dynamics/analytic-policy-gradient/force_loop.py)，在上面的环境里运行 `python force_loop.py --warp --check --steps 5 6`。先读 `control`、`advance` 和 `score` 三个核函数，再看 `via_warp` 如何把每步结果存入新的 `next_state`。这里在 CPU 上用双精度计算，两秒内只选两次推力。

每秒算 5 步时，终点在 3.03 米，损失对增益的导数为 +0.1656。算 6 步时，终点约为 2.995 米，导数约为 −0.02854。可以在[小车实验](/posts/robotics/dynamics/analytic-policy-gradient/#force-loop)里调步数，看看终点越过 3 米时，调整推力的建议为何也跟着变了。

### **2.6 关键 API 和功能**

| **功能**                | **API/语法**                         | **说明**                         |
|-------------------------|--------------------------------------|----------------------------------|
| 定义内核                | `@wp.kernel`                         | 将受支持的 Python 函数编译为 CPU/CUDA 内核 |
| 启动内核                | `wp.launch(kernel, dim, inputs)`     | 指定线程数和输入参数             |
| 数组操作                | `wp.array(data, dtype)`              | 在所选设备上创建数组，需核对 dtype 与布局 |
| 原子操作                | `wp.atomic_add()`, `wp.atomic_max()` | 线程安全的原子操作               |
| 数学函数                | `wp.sqrt()`, `wp.sin()`              | 支持 GPU 加速的数学函数          |
| 自动微分                | `wp.Tape()`                          | 记录计算图并计算梯度             |
{.table-readable}

---

### **2.7 测试案例**

下载 [mandelbrot.py](mandelbrot.py)，先运行 `python mandelbrot.py`。程序在 CPU 上算一帧 256 × 256 的灰度值，打印范围后退出。

有桌面时可以另装 `opencv-python==4.11.0.86`，运行 `python mandelbrot.py --preview` 查看 120 帧的短动画，按 q 提前关闭。两种模式都在 CPU 上运行，预览还用到了虚拟 X11 窗口。这是独立程序，无需先运行前五个片段。

每个线程负责一个像素。令复数 z 从 0 出发，重复计算 z² + c，直到模长超过 2 或迭代满 200 次。取 c = −2 时，z 依次为 −2、2、2、…，刚好停在边界上。取 c = 2 时，第一步也是模长 2，下一步却变成 6。因而不能把“等于 2”当成已逃逸，也不能刚遇到等号就结束循环并判成内部点。

```python
import argparse
import numpy as np
import warp as wp


@wp.func
def shade(c: wp.vec2):
    z = wp.vec2(0.0, 0.0)
    steps = int(0)
    while wp.length(z) <= 2.0 and steps < 200:
        z = wp.vec2(z[0] * z[0] - z[1] * z[1] + c[0],
                    2.0 * z[0] * z[1] + c[1])
        steps += 1
    if wp.length(z) > 2.0:
        smooth = float(steps) + 1.0 - wp.log2(wp.log2(wp.length(z)))
        return wp.clamp(smooth / 200.0, 0.0, 1.0)
    return 1.0


@wp.kernel
def paint(p: wp.array2d(dtype=wp.float32), t: float):
    i, j = wp.tid()
    zoom = 2.8 + wp.sin(t * 0.2) * 0.5
    center_x = -0.5 + wp.cos(t * 0.1) * 0.1
    center_y = wp.sin(t * 0.15) * 0.1
    x = ((float(j) + 0.5) / float(p.shape[1]) - 0.5) * zoom + center_x
    y = ((float(i) + 0.5) / float(p.shape[0]) - 0.5) * zoom + center_y
    p[i, j] = shade(wp.vec2(x, y))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if args.preview:
        import cv2
    pixels = wp.zeros((256, 256), dtype=wp.float32, device="cpu")
    try:
        for frame in range(120 if args.preview else 1):
            wp.launch(paint, dim=pixels.shape, inputs=[pixels, frame * 0.05],
                      device=pixels.device)
            values = pixels.numpy()
            if not np.isfinite(values).all() or not 0 <= values.min() < values.max() <= 1:
                raise ValueError("Check kernel output before converting to bytes")
            if frame == 0:
                print(values.shape, float(values.min()), float(values.max()))
            if args.preview:
                image = np.rint(values * 255).astype(np.uint8)
                cv2.imshow("Mandelbrot", cv2.applyColorMap(image, cv2.COLORMAP_MAGMA))
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
    finally:
        if args.preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
```

颜色 1 只表示在本次预算和平滑规则下达到了色阶上限。有限次迭代不能证明一个点永远不会逃逸。缩放到边界附近时，相邻像素的循环次数可能相差很大。若在 CUDA 上执行，同组线程可能先后离开循环，具体耗时还要结合实际运行测量。

## **3. 核心区别与联系**

| **特性**                | **CUDA Warp**                          | **Warp-Python**                          |
|-------------------------|----------------------------------------|------------------------------------------|
| **定位**                | GPU 硬件执行单元/编程模型概念           | Python 库，用于简化 GPU 编程              |
| **使用语言**            | CUDA C++                               | Python                                   |
| **控制粒度**            | 直接操作线程、Warp 和内存               | 通过高阶 API 抽象（如 `wp.array` 和内核） |
| **性能优化**            | 需手动优化分支发散和内存访问            | 生成编译代码，仍需分析布局、分支与传输成本 |
| **适用场景**            | 需要极致性能优化的底层开发              | 快速原型设计、科学计算、机器学习          |
| **依赖关系**            | CUDA 开发依赖对应工具链                  | CPU / CUDA 后端依赖不同，应按发行版核对    |
{.table-compact}

---

## **4. 联合使用场景**

### **4.1 在 Warp-Python 中利用 CUDA Warp 知识**

- **优化 Warp-Python 内核**：
  这个片段把逻辑索引拆成组号与组内偏移，仍然给每个元素加一。没有改变数据次序和分支条件，所以不能据此声称速度提升。

  ```python
  @wp.kernel
  def optimized_kernel(data: wp.array(dtype=wp.float32)):
      tid = wp.tid()
      warp_id = tid // 32  # 逻辑索引分组，不是硬件调度控制
      lane_id = tid % 32
      # 这里仅展示索引分解，不会改变硬件调度或自动建立线程同步。
      data[tid] = data[tid] + 1.0
  ```

- **内存访问优化**：
  使用 `wp.array` 的连续内存布局，避免全局内存访问碎片化。

### **4.2 示例：结合两者的粒子模拟**

```python
@wp.kernel
def particle_update(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    dt: float
):
    tid = wp.tid()
    # Warp 级优化：同一 Warp 内的线程处理连续数据
    # 线程索引分组本身不构成同步；每个线程独立更新自己的粒子。
    velocities[tid] += wp.vec3(0.0, -9.8, 0.0) * dt
    positions[tid] += velocities[tid] * dt
```

---

## **5. 关键注意事项**

### **5.1 CUDA Warp**

- **分支发散**：避免同一 Warp 内线程执行不同条件分支。
- **内存对齐**：全局内存访问需连续对齐（如 `threadIdx.x` 对应连续地址）。
- **Volta+ 架构**：支持独立线程调度，但需注意隐式同步问题。

### **5.2 Warp-Python**

- **安装依赖**：CPU 与 CUDA 后端的要求不同。根据当前 Warp 发行版检查 Python、驱动和预编译包要求；不要把本地 CUDA Toolkit 视为所有运行方式的前提。
- **性能瓶颈**：避免频繁的 CPU-GPU 数据传输（利用 `wp.array` 驻留 GPU 内存）。
- **调试工具**：使用 `wp.synchronize()` 确保内核执行完成。

---

## **6. 总结**

排查速度问题时，先看自己在改哪一层。写程序时可以用 Python 组织计算。分析这段程序在 GPU 上的执行效率时，仍然要看同一组线程怎样读内存、走分支。

| 场景 | 工具 | 可以做什么 |
| --- | --- | --- |
| 内核调优 | CUDA C++ | 安排线程读写，控制同一 warp 内的数据交换 |
| 算法原型 | NVIDIA Warp | 用 Python 写核函数，由库生成并编译代码 |
| 可微仿真 | NVIDIA Warp | 记录支持求导的计算，从损失反传到输入 |
{.table-compact}

下面从一次核函数启动中找出同属一个 warp 的线程。

## 二维线程块里，哪些线程在同一个 warp？ {#worked-case}

取二维线程块，x 方向 20 个线程，y 方向 3 个线程。按 x 最快的顺序线性化，第一行编号 0 到 19，第二行 20 到 39，第三行 40 到 59。

第一个 warp 包含第一行全部线程和第二行前 12 个线程。第二个 warp 包含剩下的 8 个线程以及第三行的 20 个线程，只有 28 个实际线程。若按整行设计归约，要检查行边界和参与掩码，不能假设每行恰好落入一个 warp。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 用 NVIDIA Warp 写的矩阵乘法，第一次调用远慢于后续调用。怎样比较两份实现的速度？</summary>

先记录使用的 CPU 或 CUDA 设备，用相同的 `float32` 输入和 NumPy 对照向量加法与矩阵乘法。再单列首次编译，预热后在计时区间两端同步设备并重复测量。这里的 Warp 是编程库，CUDA 的 warp 才指 32 个线程的执行组。

[回看硬件执行组与编程库的区别](#3-核心区别与联系)

</details>

<details class="blog-question">
<summary>2. 取输入 (1, −2)、目标 (0, 1)，对两个平方误差求和。输入梯度为什么不能直接照抄示例的两倍输入？</summary>

示例的目标为零。这里误差为 (1, −3)，损失为 10，对输入的梯度是误差的两倍，即 (2, −6)。可逐个分量做中心差分，改变扰动步长，检查误差是否与数值精度相称。

[回看平方误差的自动微分实验](#2-自动微分autograd)

</details>

<details class="blog-question">
<summary>3. 总损失为 10，梯度为 (2, −6)。只执行 tape.zero()，然后再从相同的损失反传一次，读到的两个结果是什么？</summary>

总损失仍是 10。梯度先清零，再由同一份记录算回 (2, −6)。如果要重新运行前向的原子加法，还需要先用 `loss.zero_()` 清零累加器。

[回看 Tape 中记录的计算](#2-自动微分autograd)

</details>

**动手验收** 保留前向结果、解析梯度和差分梯度的最大误差与容差。计时记录中写清设备、精度、预热、同步位置和重复次数。
