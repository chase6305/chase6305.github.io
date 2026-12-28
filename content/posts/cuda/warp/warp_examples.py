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


@wp.kernel
def atomic_add_example(counter: wp.array(dtype=wp.int32)):
    wp.atomic_add(counter, 0, 1)  # 原子加操作

counter = wp.zeros(1, dtype=wp.int32)
wp.launch(atomic_add_example, dim=100, inputs=[counter])
np.testing.assert_array_equal(counter.numpy(), [100])
print(counter.numpy())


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
