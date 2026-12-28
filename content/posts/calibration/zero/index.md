---
title: "机器人关节零位标定与偏置验证"
math: true
date: 2025-04-01
lastmod: 2026-12-27
draft: false
tags: ["Calibration", "Robot Zeroing"]
categories: ["机器人技术"]
authors: ["chase"]
summary: "区分已知测量位置与未知固定点的零偏模型，用 SVD 和三连杆反例解释不可观测自由度，避免把近零接触残差当作绝对位置精度。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "区分已知测量位置与未知固定点的零偏模型，用 SVD 和三连杆反例解释不可观测自由度，避免把近零接触残差当作绝对位置精度。"
contentLanguage: "zh-CN"
reading_prerequisites: "FK、位置 Jacobian 与矩阵秩"
reading_focus: "把偏置写进观测方程，找出重复计入或无法单独估计的参数。"
related_posts:
  - "/posts/calibration/kinematics"
  - "/posts/robotics/kinematics/jacobian"
---

每次回到同一组编码器读数，夹爪总是偏向一侧。假如有一个关节把略微弯曲的位置当成了零度，能从几组末端位置反推出它偏了多少吗？

<!-- reading-guide -->

## 零位标定能修正什么

关节零位偏置使编码器读数与模型中的关节角不一致。本文采用约定 $q_{\mathrm{model}}=q_{\mathrm{encoder}}+\phi$，估计偏置 $\phi$；写入控制器前必须核对厂商的符号、单位和补偿位置，避免软件和控制器重复补偿。

零位标定不能代替连杆几何、基座、工具或相机外参标定。模型误差也不能全部归因于编码器零点。

![末端针尖与固定基准点的接触关系](tcp.png)

### 先用单关节看清偏置符号和误差量级

设一根长度 0.5 m 的平面连杆，编码器报告零角度，但真实几何角度为 $+0.01$ rad。采用本文“编码器加偏置”的约定，真实末端（单位 m）为：

$$
p=(0.5\cos0.01,0.5\sin0.01).
$$

未补偿 FK 则给出 $(0.5,0)$ m。

两者的 y 向差约为 5 mm，x 向差约为 −0.025 mm。零位处的位置 Jacobian 为 $[0,0.5]^T$ m/rad，一阶预测 $J\phi=[0,0.005]^T$ m，能够解释主导的 y 向误差。x 向小量来自二阶项，因此初始误差较大时需要迭代重新线性化。

这个例子还说明，同样 0.01 rad 的角度偏置，在不同臂长和姿态下会表现成不同的位置误差；不能由“一次量到 5 mm”直接给所有关节减去同一个角度。符号应通过明确的 FK 和观测残差确定，控制器采用相反偏置定义时还需转换。

## 两种观测，不能混用

设 $p(q)$ 为同一基坐标系下的 TCP 位置，$J_p(q)\in\mathbb R^{3\times m}$ 为位置对关节角的 Jacobian。小偏置的一阶模型为：

$$
p(q_i+\phi)\approx p(q_i)+J_p(q_i)\phi.
$$

### 已知每次测量的 TCP 位置

若外部测量系统给出 $p_i^{\mathrm{meas}}$，则堆叠：

$$
Y=\begin{bmatrix}p_1^{\mathrm{meas}}-p(q_1)\\ \vdots\\p_n^{\mathrm{meas}}-p(q_n)\end{bmatrix},
\qquad
B=\begin{bmatrix}J_p(q_1)\\ \vdots\\J_p(q_n)\end{bmatrix},
\qquad B\phi\approx Y.
$$

测量值与 FK 必须使用同一坐标系、同一 TCP 定义及米/弧度等一致单位。

### 只知道多次触碰的是同一个未知点

固定点 $P$ 未知时，不能凭空填入 `p_real`。可以通过与参考姿态作差消去 $P$：

$$
[J_p(q_i)-J_p(q_1)]\phi
\approx p(q_1)-p(q_i),\qquad i=2,\dots,n.
$$

另一种方式是联合估计 $\phi$ 和 $P$，构造：

$$
[J_p(q_i),-I][\phi^\top,P^\top]^\top\approx-p(q_i).
$$

两种方式都需分析秩；差分会引入相关噪声，精密估计应使用合适的加权最小二乘。

![通过改变机械臂姿态重复触碰固定基准点](calibrate_tcp1.gif)

## 用 SVD/QR 求解，不显式求逆

求解 $\min_\phi\|B\phi-Y\|_2^2$。不要把正规方程的显式逆作为默认实现，它会放大病态问题。以下是验证求解过程的合成数据，不是实测精度报告：

```python
import numpy as np


def fk_and_jacobian(q):
    q = np.asarray(q, dtype=float)
    a, b = q[:, 0], q[:, 0] + q[:, 1]
    l1, l2 = 0.8, 0.6
    p = np.column_stack((l1 * np.cos(a) + l2 * np.cos(b),
                         l1 * np.sin(a) + l2 * np.sin(b)))
    first = np.column_stack((-l1 * np.sin(a) - l2 * np.sin(b),
                              l1 * np.cos(a) + l2 * np.cos(b)))
    second = np.column_stack((-l2 * np.sin(b), l2 * np.cos(b)))
    return p, np.stack((first, second), axis=-1)  # [N,2], [N,2,2]


rng = np.random.default_rng(42)
q_encoder = rng.uniform([-1.2, 0.3], [1.2, 2.3], size=(30, 2))
phi_true = np.array([0.018, -0.026])  # rad；仅用于合成数据
p_measured, _ = fk_and_jacobian(q_encoder + phi_true)
train = 20
phi = np.zeros(2)
for iteration in range(20):
    predicted, jacobian = fk_and_jacobian(q_encoder[:train] + phi)
    B = jacobian.reshape(-1, 2)
    Y = (p_measured[:train] - predicted).ravel()
    delta, _, rank, singular_values = np.linalg.lstsq(B, Y, rcond=None)
    if rank < B.shape[1]:
        raise ValueError("Unidentifiable offsets; change observations or model")
    phi += delta
    if np.linalg.norm(delta) < 1e-12:
        break
else:
    raise RuntimeError("Calibration iteration budget exceeded")

np.testing.assert_allclose(phi, phi_true, atol=1e-10)
validation, _ = fk_and_jacobian(q_encoder[train:] + phi)
errors = np.linalg.norm(validation - p_measured[train:], axis=1)
assert errors.max() < 1e-10
print("offset [rad]:", phi)
print("singular values:", singular_values)
print("held-out position error [m]:", errors.max())
```

上例是两连杆平面模型的已知位置观测，用 20 组姿态估计两个零偏，再用另外 10 组验证；每轮在更新后的 $q+\phi$ 处重新计算 FK 和 Jacobian。真实模型偏差较大或有噪声时，还需步长控制、鲁棒性与参数尺度检查，不能把无噪声示例的近机器精度容差直接作为实机门槛。

## 采样数量不等于可观测性

“采 20 个点”只是经验选择，不是保证。已知位置时，$3n\ge m$ 只是必要的维度条件，真正需要的是 $B$ 对待估参数满列秩，且最小奇异值不过小。未知点或附加工具参数会改变未知量数量。

尽量覆盖不同肘部形态、关节组合和末端姿态，避免只在相邻姿态重复采集。保留独立验证姿态，报告标定前后的均方根误差、最大误差及重复测量误差；训练残差下降不代表工作空间整体精度提高。

### 一个反例：触碰 40 次，也不能确定全部零位

考虑平面三转动关节机械臂，三根连杆长度为 `0.8、0.6、0.4 m`，用 40 种不同姿态触碰同一个未知点。基座坐标系固定，但固定点的坐标没有外部测量。

若第一关节的零偏整体增加 $\alpha$，所有 TCP 位置会绕基座旋转同样角度。把待估固定点也旋转 $\alpha$，每次“是否触碰同一点”的残差完全不变：

$$
p(q_i+\phi+\alpha e_1)=R(\alpha)p(q_i+\phi),\qquad
P'=R(\alpha)P.
$$

所以，仅靠这些接触条件，无法区分这一整族解。在线性化后的联合系统中，$J_p$ 第一列在接触姿态下都等于 $[-P_y,P_x]^\top$，于是存在零空间方向：

$$
\begin{bmatrix}J_p(q_i)&-I\end{bmatrix}
\begin{bmatrix}1&0&0&-P_y&P_x\end{bmatrix}^{\!\top}=0.
$$

对所有姿态作差时，第一列也会完全消失。这是观测模型缺少绝对方向基准，增加同类接触姿态不能消除它。这里是平面 3R 模型的具体反例，不是宣称所有空间机械臂都恰好缺少同一个参数；真实结构要重新建立观测 Jacobian。

[unknown_pivot.py](unknown_pivot.py) 可以直接验证这个结论：

```bash
python -m pip install numpy
python -B unknown_pivot.py
```

| 同一组姿态的观测模型 | 未知数 | 实际矩阵秩 | 能否唯一确定全部参数 |
| --- | ---: | ---: | --- |
| 点坐标已由外部系统测得 | 3 个关节零偏 | 3 | 本例局部可以 |
| 同时估计未知点 | 3 个零偏 + 2 个点坐标 | 4 / 5 | 有一个旋转自由度 |
| 通过姿态差分消去点坐标 | 3 个零偏 | 2 / 3 | 同一个自由度仍在 |
| 未知点，同时固定第一零偏为 0 | 2 个零偏 + 2 个点坐标 | 4 / 4 | 在所选规范下可解 |
{.table-readable}

最后一行是一种**选定坐标规范**的方法，不是通过软件约束证明第一关节的真实零偏为零。若要得到物理零位，需要另加能打破该自由度的观测，例如已知基坐标中的固定点方向或独立测得的第一关节偏置。

### 留出接触姿态也可能共享同一个盲区

实验设置真实零偏为 `[0.02, -0.03, 0.025] rad`，固定第一零偏为 0 后，拟合得到 `[0, -0.03, 0.025] rad`，并把未知固定点旋转到另一个位置。另用 11 组未参与拟合的接触姿态检查：

- 相对于**拟合出的未知点**，最大接触残差小于 `1e-10 m`。
- 相对于**外部已知的真实点**，位置误差约为 `0.02596 m`，即 `25.96 mm`。

这些都是无噪声合成数据。第二个误差可用下面的表达式独立复算：

$$
2\|P\|\sin(|0.02|/2).
$$

第一个极小残差只说明共同接触约束成立，没有验证绝对位置。留出数据必须对应真正关心的可观测量，否则换了一批姿态仍看不到同一个系统偏差。

脚本在精确接触解处计算秩，并验证有限角度旋转后残差仍为零。联合矩阵中角度与位置参数单位不同，因此原始奇异值只用来演示精确秩亏；比较实际可辨识程度前，还要按参数尺度归一化，见[运动学标定中的尺度与可辨识性]({{< relref "/posts/calibration/kinematics" >}})。

## 上机前检查

- 离线验证偏置方向、角度单位、关节顺序和 TCP 定义。
- 检查偏置是否合理，若异常大，先检查机械装配、模型和测量坐标变换。
- 先在仿真或安全速度下验证关节限位、碰撞和急停，不直接将示例数值写入机器人。


## 偏置加了两遍，残差会怎样变化？ {#worked-case}

按编码器读数加偏置的约定，原始读数为 30°，独立参考为 31°。只补一次 +1° 就与参考吻合。如果上游已经输出 31°，下游又加一次，模型就会用 32° 做正运动学。

用“模型减参考”记残差，三个阶段依次是 −1°、0°、+1°。只看绝对值，首尾都是 1°。保留每层接口的角度、单位和有符号残差，更容易发现补偿重复发生的位置。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 多次触碰同一个针尖，只知道各次接触位置应当相同。能直接把基座原点当作针尖坐标吗？</summary>

这样会额外强加一个错误的位置约束。已知参考点时可直接计算位置残差。未知支点时要联合估计它的坐标，或对不同姿态的位置作差消去支点。共用同一参考帧的差分还可能带来相关噪声。

[回看已知坐标与未知支点的观测模型](#两种观测不能混用)

</details>

<details class="blog-question">
<summary>2. 两组零偏都能让接触残差接近零，但其中一组的首关节偏置大得多。怎样判断谁更可信？</summary>

先查观测矩阵的秩与小奇异值对应的参数方向。如果首关节与未知支点可以一起旋转，继续在同一支点上验证也可能无法区分。引入独立的位置或方向参考，并核对偏置的物理范围和符号。

[回看采样数量与可观测性的关系](#采样数量不等于可观测性)

</details>

**动手验收** 为同一组合成零偏分别建立已知参考点与未知支点模型。对照真值、秩、留出姿态的误差，标明哪些方向还需要外部参考。
