---
title: "姿态与回归损失怎么算：SO(3) 角误差、Huber 与梯度"
date: 2026-12-11
draft: false
authors: ["chase"]
categories: ["人工智能", "机器人"]
tags: ["Robust Regression", "SO(3)", "PyTorch"]
summary: "同样偏了 179°，应该大力纠正、限制梯度，还是只算 1°？从夹爪对称性算到四元数反传，再用五个读数比较 Huber、MSE、MAE 和分位数损失。"
description: "同样偏了 179°，应该大力纠正、限制梯度，还是只算 1°？从夹爪对称性算到四元数反传，再用五个读数比较 Huber、MSE、MAE 和分位数损失。"
contentLanguage: "zh-CN"
math: true
toc: true
imageZoom: true
eagerOriginalImages: ["assets/rotation-slopes.webp", "assets/robust-slopes.webp"]
images: ["assets/rotation-slopes.webp"]
reading_prerequisites: "能读懂向量范数、矩阵乘法和一阶导数。运行示例需要 Python，姿态示例分别使用 SciPy 或 PyTorch。"
reading_focus: "先根据抓取要求确定有效目标，再看误差经过罚函数、坐标求和与批次平均后，各样本怎样影响更新。"
related_posts:
  - "/posts/ai/last-action-tokenizer"
  - "/posts/robotics/dynamics/parameter-identification"
---

夹爪开度预测偏了 2 mm，残差就是 2 mm。夹爪朝向从同一根轴上的 $179^\circ$ 变到 $-179^\circ$，直接相减的幅值却是 $358^\circ$，实际只需再转 $2^\circ$。如果把 358 当成误差，换再多种损失函数也无法纠正这个几何错误。

计算训练损失时，可以顺着三个问题走：**什么算作同一个目标？偏差多大时应当减弱它的影响？最后按坐标、按帧还是按轨迹平均？** SO(3) 给出三维旋转的比较方法。下文用 $H_\delta$ 表示 Huber 函数，误差小时取半平方，超过阈值 $\delta$ 后按直线增长。两者可以接在一起，也可以各自使用。

## 什么时候需要 SO(3)

夹爪若只能绕已知轴转动，先求目标角减去预测角的弧度差 $d$。把它记成单位圆上的点，横坐标 $c=\cos d$，纵坐标 $s=\sin d$。再取 $\operatorname{atan2}(s,c)$，就能读出开头那个跨过边界的有符号短角。

自由转动的腕部有三个旋转自由度，沿不同轴转动的次序会改变结果，这时应比较两个完整姿态。如果任务只关心吸盘法线，绕法线自转也能完成抓取，对两条单位法线计算夹角就足够；完整姿态距离还会惩罚任务允许的自转。

两条单位法线的夹角也可以用 atan2 算：纵坐标取叉积长度，横坐标取点积。例如法线从正 z 变为负 z，点积为 −1、叉积为零，有向法线相差 180°。若标签只描述一根无首尾的轴，点积要先取绝对值，同一对观测的轴线夹角为 0°。吸盘的工作面有朝向时，应保留这个符号。

### 自由旋转的最短角

设 $R,\hat R\in SO(3)$ 都把工具坐标变到世界坐标。先算 $E=\hat R^\top R$，即从预测姿态看目标还差的旋转。若坐标系整体左乘同一个世界旋转，相对矩阵保持不变。由于三维旋转矩阵的迹为 $1+2\cos\theta$，最短旋转角满足

$$
\theta=\arccos\!\left(\frac{\operatorname{tr}(E)-1}{2}\right),
\qquad 0\le\theta\le\pi .
$$

实现时应检查输入为正交且行列式为 +1 的旋转；浮点舍入造成的轻微越界可以裁到 $[-1,1]$。直接对这条 acos 公式反传，在两端会遇到很大的导数甚至非有限值。用它做评估和把它接入训练图是两个不同的数值问题。[SciPy 的旋转角约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.magnitude.html)

单位四元数同样可以计算这个角。先按同一分量顺序、乘法约定构造相对四元数 $q_e=\hat q^{-1}\otimes q=(w,\mathbf v)$。最短旋转半角的正弦是 $s=\|\mathbf v\|$，余弦是 $c=|w|$，所以 $\theta=2\operatorname{atan2}(s,c)$。取绝对值使 $q_e$ 和 $-q_e$ 给出相同结果；直接对四元数四个分量求 MSE 会把这两个完全相同的姿态判成有误差。若网络输出四元数，归一化前还要处理零范数输出。本文的 PyTorch 算例按 $(w,x,y,z)$ 写常量，SciPy 的 as_quat 默认按 $(x,y,z,w)$ 返回。跨库传递前应显式对齐顺序。[SciPy 四元数约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_quat.html)

以下代码用度输入、弧度算 loss，复现开头的夹爪例子：

```python
from math import degrees, isclose, radians
from scipy.spatial.transform import Rotation

pred = Rotation.from_euler("z", 179, degrees=True)
target = Rotation.from_euler("z", -179, degrees=True)
theta = (pred.inv() * target).magnitude()
delta = radians(1)
loss = theta**2 / 2 if theta <= delta else delta * (theta - delta / 2)
assert isclose(degrees(theta), 2)
assert isclose(loss, 1.5 * radians(1)**2)
```

### 网络输出六个数，是否就该逐元素算 MSE？

旋转的 6D 表示可以用两根三维向量构造正交坐标架。这里约定把轴放在矩阵的**列**里：先把第一根向量归一化，再从第二根向量中减去它在第一根上的投影并归一化，第三根由前两根叉乘得到。第一根长度为零或两根共线时，这个构造缺少确定坐标轴所需的信息。使用库函数时还要对齐行列约定，例如 PyTorch3D 的编码接口保留矩阵的前两行。[Zhou 等人的 6D 旋转表示](https://zhouyisjtu.github.io/project_rotation/rotation.html) · [PyTorch3D 的旋转转换接口](https://pytorch3d.readthedocs.io/en/latest/modules/transforms.html#pytorch3d.transforms.matrix_to_rotation_6d)

目标的两列取 $(1,0,0)$ 和 $(0,1,0)$，网络输出 $(2,0,0)$ 和 $(1,3,0)$。第一根归一化后指向正 x，第二根去掉 x 分量后指向正 y，所以两组数解码出的姿态都是单位旋转。原始六个分量的平方误差之和却是 6，MSE 为 1。若要报告工具转偏了几度，应先解码；若同时监督原始六个分量，这一项还会约束网络输出接近标签给定的长度和正交关系。

### 测地、弦长和逐轴损失

- **测地半平方**取 $\theta^2/2$。对主值旋转向量，它等于向量的半平方范数。在 $\theta=\pi$ 时，两条相反方向的最短路径都成立，梯度方向有歧义。
- **角度 Huber** 取 $H_\delta(\theta)$。例如设 $\delta=5^\circ$ 并换成弧度，$30^\circ$ 样本仍给出校正信号，沿角度方向的斜率已封顶。它适合整条姿态标签偶尔出错的情形。
- **矩阵弦长**可取 $\|R-\hat R\|_F^2/4=1-\cos\theta$。系数来自展开平方和并代入相对旋转的迹。它在小角度也近似 $\theta^2/2$，但角度导数是 $\sin\theta$，接近半圈时很弱。报告平均角误差仍应逐样本换算成角度。
- **逐轴 Huber** 先算旋转向量 $\boldsymbol\phi=\log(E)^\vee$，其长度为 $\theta$，再求 $\sum_j H_\delta(\phi_j)$。它适用于各轴测量条件有明确意义的情形。取阈值 1 rad，向量 $(2,0,0)$ 得 1.5；把同样长的向量换成 $(\sqrt2,\sqrt2,0)$ 得 $2\sqrt2-1$。整块计算 $H_1(\|\boldsymbol\phi\|)$ 时，两者才都得 1.5。

### 同样偏了 179°，哪一种会拉得更用力？

固定转轴，让预测沿这根轴偏离目标 $\theta$。此处的 $179^\circ$ 是**相对姿态已经差了近半圈**；开头两个标签的绝对读数虽接近半圈，相对姿态却只差 $2^\circ$。设 Huber 的阈值为 $5^\circ$，换成弧度约为 0.0873。表中给出损失对弧度角的导数。测地半平方、角度 Huber 和矩阵弦长损失的导数分别为 $\theta$、$\min(\theta,\delta)$ 和 $\sin\theta$。三者在零点附近有相同的二阶近似。

| 相对角 | 测地半平方 | 角度 Huber | 矩阵弦长 |
|---|---:|---:|---:|
| 2° | 0.0349 | 0.0349 | 0.0349 |
| 30° | 0.5236 | 0.0873 | 0.5000 |
| 179° | 3.1241 | 0.0873 | 0.0175 |

<figure class="article-figure" id="fig-rotation-slopes">
  {{< post-image src="assets/rotation-slopes.webp" alt="测地半平方的斜率随角度增加，弦长损失在九十度达到峰值后回落，Huber 在五度以后保持水平" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">横轴用度方便读数，斜率按弧度计算。在 180° 处，空心圆表示从小于半圈的一侧趋近时的斜率；弦长损失的斜率到达零。</span></figcaption>
</figure>

在这个固定转轴的例子里，弦长损失对 $179^\circ$ 错误给出的校正信号，甚至小于对 $2^\circ$ 错误给出的信号。如果接近半圈的样本是**可信的初始姿态偏差**，而训练目标又要求迅速纠正它，测地半平方会保留更强的信号。如果这样的样本来自**偶发的标注翻转**，角度 Huber 可以限制它对这次更新的影响。表中是角度导数；要算网络参数的更新，还要乘角度对网络输出及参数的导数。

还有一种情况值得先查：转过半圈后的抓取是否同样有效？假设工具绕自身 $z$ 轴转半圈后，两根夹指正好互换，而且任务允许互换。令 $S$ 表示这个半圈旋转，则目标标签 $R$ 和 $RS$ 都有效。用上文的最短角距离 $d$，可以取

$$
e_{\rm grasp}=\min\bigl(d(\hat R,R),\; d(\hat R,RS)\bigr).
$$

例如 $R=I$，预测绕 $z$ 轴转了 $179^\circ$，它到两个有效目标分别差 $179^\circ$ 和 $1^\circ$，送入 Huber 的应是 $1^\circ$。若夹指装有不同传感器，任务要求某一侧接触物体，这个对称性就不成立。决定是否合并两个标签的是抓取要求。

{{< grasp-angle >}}

### 真正旋转工具时，该沿哪一根轴更新？

上表只给出了斜率的大小。要确定三维空间里的方向，继续用 $E=\hat R^\top R$，把它写成绕单位轴 $\mathbf u$ 旋转 $\theta$。在预测工具的局部坐标中选一个单位方向 $\mathbf h$，让预测额外转过很小的角 $\varepsilon$，即右乘一个微小旋转。若 $0<\theta<\pi$，最短角对这一步的导数为 $-\mathbf u^\top\mathbf h$：沿误差轴朝目标转，角误差以相同速率减小；垂直于误差轴转，角误差的一阶变化为零。

因此角度 Huber 对这三个局部旋转自由度的梯度为

$$
\mathbf g_{\rm tool}
= -\min(\theta,\delta)\,\mathbf u.
$$

这条式子的负号对应“转动预测、固定目标”。可以用迹公式验证：将预测右乘微小旋转后，新的相对旋转为 $\exp(-\varepsilon[\mathbf h]_\times)E$。这里 $[\mathbf h]_\times\mathbf x=\mathbf h\times\mathbf x$。对相对旋转的迹求导，再代入相对矩阵迹与角度的余弦关系，就得到上述方向导数。在已经对齐处，角度 Huber 的梯度为零。[Solà 对局部与全局旋转扰动的推导](https://arxiv.org/abs/1711.02508)

例如，预测工具已经绕**世界 z 轴**转了 90°，目标还要求它绕**自身 x 轴**再转 30°。此时工具 x 轴指向世界 y 轴。取 $\delta=5^\circ$（计算时转弧度），局部梯度为 $(-0.0873,0,0)$；若更新约定是在世界系左乘微小旋转，对应的世界梯度为 $\hat R\mathbf g_{\rm tool}=(0,-0.0873,0)$。两种写法的损失和下降方向在物理上相同。四元数网络的四个输出分量还经过归一化和参数化的链式求导，直接取其中三个分量会改变梯度的含义。[跳到 PyTorch 批量实现](#pytorch-实作一批四元数怎样反传)

## 从单个误差到一次反向传播

令 $r=y-\hat y$。MSE 对每个元素计算 $r^2$ 后取均值，MAE 则对 $|r|$ 取均值。前者的逐元素导数为 $2r$，后者在非零处为 $\operatorname{sign}(r)$，在零处可取次梯度零。Huber 选用半平方作内段，让内外两段在阈值 $\delta>0$ 处既同高又同斜率。[SciPy 的 Huber 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html)

$$
H_\delta(r)=
\begin{cases}
r^2/2, & |r|\le\delta,\\
\delta(|r|-\delta/2), & |r|>\delta.
\end{cases}
$$

对残差求导得到 $\psi(r)=\operatorname{clip}(r,-\delta,\delta)$。两段在 $r=\delta$ 的值都是 $\delta^2/2$，斜率都是 $\delta$；二阶导数从 1 跳到 0。训练时还要经过预测值这一步，$\partial L/\partial\hat y=-\psi(r)$。因此预测偏低时梯度为负，梯度下降会把预测往上推。[Huber 的原始位置估计论文](https://doi.org/10.1214/aoms/1177703732)

取 $\delta=2$，三个样本使用相同单位和权重：

| 残差 $r$ | 平方 | 绝对值 | Huber | Huber 对预测的导数（取均值前） |
|---:|---:|---:|---:|---:|
| −1 | 1 | 1 | 0.5 | +1 |
| 2 | 4 | 2 | 2 | −2 |
| 10 | 100 | 10 | 18 | −2 |

MSE 为 35，MAE 为 $13/3$，Huber 均值为 $20.5/3$。最后一个误差从 10 增到 100 时，Huber 值仍会从 18 增到 198，但它对预测的梯度保持为 $-2/3$。这个上限针对预测值。以 $\hat y=wx$ 为例，若 $w=0$、$y=10$，输入 $x=1$ 和 $x=100$ 给出相同残差，却会给权重 $w$ 分别贡献 −2 和 −200 的梯度（取均值前）。

```python
import torch
from torch.nn import functional as F

pred = torch.zeros(3, requires_grad=True)
target = torch.tensor([-1., 2., 10.])
terms = F.huber_loss(pred, target, delta=2., reduction="none")
terms.mean().backward()
torch.testing.assert_close(terms, torch.tensor([0.5, 2., 18.]))
torch.testing.assert_close(pred.grad, torch.tensor([1., -2., -2.]) / 3)
```

**先检查预测和标签是否逐项配对。** 假设两个预测为 0 和 10，标签也恰好是 0 和 10，但预测形状为 `(2, 1)`，标签形状为 `(2,)`。广播做减法时，每个预测都会与两个标签比较，四个绝对误差变成 0、10、10、0。阈值取 2，均值便从应有的 0 变成了 9。单输出回归可以给标签加最后一维，再检查 `pred.shape == target.shape`。批量大小为 1 时也应保留样本轴。

对形状为 $(B,T,D)$ 的张量，默认均值的分母是 $BTD$。如果序列有补齐位置，先挑出有效元素再求均值；整批都无效时跳过该次更新。若每条轨迹应占相同权重，就先在每条有效轨迹内部求均值，再平均轨迹。例如短轨迹只有一帧，损失为 4；长轨迹的三帧损失都是 0。按帧平均是 1，按轨迹平均是 2。训练日志应记录使用的分母。[PyTorch HuberLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html)

## 阈值随单位一起走

假设夹爪开度残差为 3 mm，取 $\delta=2$ mm，Huber 值为 4 平方毫米。改用米后，残差为 0.003，阈值也要改成 0.002，结果为 0.000004 平方米。一般地，对 $a>0$ 有 $H_{a\delta}(ar)=a^2H_\delta(r)$。单项的最优点保持一致，与其他任务相加时则必须考虑这项权重的变化。

可以在训练集上用基线残差估计典型尺度 $s$。先求训练残差的中位数 $m$，再求 $|r_i-m|$ 的中位数 MAD。对近似高斯的标量噪声，$s=1.4826\,\mathrm{MAD}$ 是一个尺度估计。例如残差为 −2、−1、0、1、25 mm 时，$m=0$、MAD 为 1 mm，取无量纲阈值 2 相当于在约 2.97 mm 转入线性区。[SciPy 对 MAD 的定义与正态缩放](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)

如果大量残差相同而得到零，改用已知测量精度等正尺度。随后对无量纲残差 $r/s$ 试几个阈值，用同一验证集比较原单位的中位误差、尾部误差及超阈值比例。直接比较不同阈值各自的训练 loss 会偏爱小阈值，因为缩小阈值本身就会降低大残差的损失值。

PyTorch 的 Smooth L1 在 $\beta=\delta>0$ 时等于 $H_\delta/\delta$。取 $r=10$、$\beta=\delta=2$，Huber 为 18，Smooth L1 为 9，外段斜率分别为 2 和 1。只有阈值为 1 时两者数值完全一致。scikit-learn 的 HuberRegressor 还同时拟合回归系数、截距和尺度，其 epsilon 作用于按尺度归一化的残差，模型也带有系数正则项。[SmoothL1Loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.SmoothL1Loss.html) · [HuberRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html)

## 用导数选择鲁棒损失

看一个坏样本会把拟合往哪边拉，读 $\psi=dL/dr$ 比读损失值更直接。下表设 $c>0$、$u=r/c$。各行中的尺度决定从中心区过渡到尾部的速度。Tukey 的内段取 $|u|<1$，边界处两段的值与一阶导数相同。

| 损失 | 单元素计算 | 残差导数 |
|---|---|---|
| Pseudo-Huber | $c^2(\sqrt{1+u^2}-1)$ | $r/\sqrt{1+u^2}$ |
| Log-Cosh | $c^2\log\cosh(u)$ | $c\tanh(u)$ |
| Cauchy | $(c^2/2)\log(1+u^2)$ | $r/(1+u^2)$ |
| Welsch | $(c^2/2)(1-e^{-u^2})$ | $r e^{-u^2}$ |
| Tukey 双权 | 内段 $c^2[1-(1-u^2)^3]/6$，其余 $c^2/6$ | $\lvert u\rvert<1$ 时为 $r(1-u^2)^2$，其余为零 |

<figure class="article-figure" id="fig-robust-slopes">
  {{< post-image src="assets/robust-slopes.webp" alt="单位尺度下，Huber 梯度在正残差达到一后保持为一，Cauchy 梯度回落但仍为正，Tukey 梯度回到零" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text">三种损失在小误差处都有近似相同的斜率变化。到残差 3 时，Huber、Cauchy 和 Tukey 的导数分别是 1、0.3 和 0。负残差一侧的导数符号相反。</span></figcaption>
</figure>

两幅图由同一份公式脚本生成。在安装 Matplotlib、Pillow 和中文字体的环境中运行 `python plot_loss_curves.py --output figures` 即可重画。[下载绘图脚本](plot_loss_curves.py)

Pseudo-Huber 和 Log-Cosh 都是凸函数，在原点附近约为半平方，在远处的斜率幅值趋近 $c$。需要连续二阶导数时，两者可以代替分段的 Huber。这里的凸性针对残差这一变量。凸函数可以有一段同样低的区间；残差由神经网络产生时，关于网络权重的目标也可能非凸。Charbonnier 常采用与 Pseudo-Huber 只差尺度或常数的约定，比较代码时应先对齐小误差曲率。[Barron 对常见鲁棒罚函数的统一推导](https://openaccess.thecvf.com/content_CVPR_2019/papers/Barron_A_General_and_Adaptive_Robust_Loss_Function_CVPR_2019_paper.pdf)

Cauchy、Welsch 和 Tukey 的尾部导数都会回落。Cauchy 的损失仍会随误差对数增长，Welsch 渐近饱和，Tukey 则在有限距离就完全饱和。如果初始姿态很差，Tukey 可能让所有对应点同时落入零梯度区。此时可观察有多少样本仍提供梯度，再决定是否需要更好的初值或更宽的阈值。[Ceres 鲁棒损失与残差块](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#lossfunction)

**分位数损失解决的是方向成本。** 对 $0<\tau<1$，取 $L_\tau(r)=\max(\tau r,(\tau-1)r)$。沿用本文残差方向，$\tau=0.9$ 时低估 10 的代价为 9，高估 10 的代价为 1。它在两侧都是直线，$\tau=0.5$ 时逐项等于半个绝对误差。用它拟合条件分位数，适合低估和高估后果不同的任务。

### 同一组开度读数，四种损失各会预测多少？

把夹爪固定在一个位置，传感器连续五次报告相对于标称开度的偏差：0、0、0、2、18 mm。现在只拟合一个常数 $a$，每次观测的残差为 $y_i-a$，五次观测等权。没有网络结构或学习率的干扰，可以直接看损失函数怎样改变最优预测。

| 希望最小化的样本平均损失 | 最优预测 | 手算依据 |
|---|---:|---|
| MSE | 4 mm | 残差之和为零，均值为 $(2+18)/5=4$。 |
| MAE | 0 mm | 五个数排序后第三个是 0，移动到正数会同时离三个零更远。 |
| Huber，$\delta=2$ mm | 1 mm | 在 $a=1$ 处，截断后的五个残差为 $(-1,-1,-1,1,2)$，恰好相抵。 |
| 分位数损失，$\tau=0.9$ | 18 mm | 在 2 和 18 之间每提高预测 1 mm，四个低读数合计增加 0.4 的损失，最高读数减少 0.9；越过 18 后五项损失都上升。 |

Huber 的 1 mm 也可以直接解出来。在 $0\le a\le2$ 内，三个零各贡献 $-a$，读数 2 贡献 $2-a$，读数 18 的贡献封顶为 2。令总和 $-3a+(2-a)+2=0$ 即得 $a=1$。因为目标关于 $a$ 凸，这个平衡点就是全局最小点。

现在只把最后的 18 改为 180。MSE 的最优预测从 4 跳到 36.4 mm，Huber 仍取 1 mm，MAE 仍取 0 mm，90% 分位数则跟到 180 mm。该相信哪一个结果，取决于这次大读数的含义：若它是偶发跳点，中心位置估计应少受它牵动；若它是一次真实的大开度，且任务关心上尾，就应保留这个观测。五个样本算出的经验分位数也会随单次观测大幅变化。

### Huber 怎样给异常观测降权？

刚才用截断后的残差求出了最优位置。同一过程还能写成迭代重加权最小二乘（IRLS）。在**当前**预测处，对每个非零残差取 $w_i=\psi(r_i)/r_i$。Huber 的内段权重为 1（包括零残差），外段权重为 $\delta/|r_i|$。固定这组权重解一次加权最小二乘，再用新的残差重新计算权重。[statsmodels 的 Huber 权重定义](https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.weights.html)

仍用 0、0、0、2、18 mm，从 $a=0$ 起步，第一次权重是 1、1、1、1、1/9。加权均值为 $4/(4+1/9)=36/37$ mm，一步便接近上一节算出的 1 mm。最后一个读数仍然参与计算，但它的权重会随误差增大而减小。

这也能查出一种自动求导错误。取 $r=10,\delta=2$，当前权重 $w=0.2$。固定 $w$ 时，对 $wr^2/2$ 求导得到 $wr=2$，与 Huber 梯度相同。若把 $w=2/|r|$ 也放进同一次反传，乘积在正半轴外段化成 $r$，导数就只剩 1。用神经网络直接训练时，可以调用 Huber 原函数；实现 IRLS 子问题时，应把这一轮的权重固定下来。两种写法能在当前点给出同样的一阶导数，各自记录的目标函数值可以不同。

### 用哪一组数据选阈值？

仍在原来的五个读数上拟合，分别取 1、2、4 mm 为 Huber 阈值。另给一组固定的验证读数 0、0、0、2、6 mm，只用它们评估已经拟合好的位置。下面所有列都用毫米，最后两列分别对五个验证误差取平均绝对值和最大绝对值。

| 阈值 | 训练得到的位置 | 验证 MAE | 验证最大误差 |
|---:|---:|---:|---:|
| 1 | 0.667 | 1.733 | 5.333 |
| 2 | 1.000 | 1.800 | 5.000 |
| 4 | 1.500 | 1.900 | 4.500 |

如果预先约定按这组验证数据的 MAE 选，三个候选中应取 1 mm；如果验收要求是五个误差都不超过 4.8 mm，则只有 4 mm 通过。这五个构造读数用于手算选择过程。采集真实轨迹时，可以按采集轮次划分训练、验证与最终测试，避免相邻帧落到不同集合；确定阈值后，再用保留的测试轮次报告结果。

## 把位置和姿态合成一次训练更新

给定位置误差 $d=\|\hat p-p\|_2$ 和角误差 $\theta$，可以用有物理意义的正尺度 $s_p,s_R$ 消除单位，再给两个任务分配相对权重 $\lambda$：

$$
L_{\rm pose}=H_1(d/s_p)+\lambda H_1(\theta/s_R).
$$

例如把 1 cm 和 $5^\circ$ 分别当作两项进入线性区的阈值。一次预测偏了 2 cm、转偏 $2^\circ$，两项输入分别为 2 和 0.4；当 $\lambda=1$ 时总损失为 $1.5+0.08=1.58$。若姿态来自精度各向异性的传感器，可在协方差所属坐标系中对白化后的旋转向量取范数，再施加鲁棒损失。位置尺度用米或毫米均可，但分子与分母须一致；角度尺度和角误差也要保持一致。

### 一个位置跳点，会不会削弱朝向的梯度？

令 $u=d/s_p$、$v=\theta/s_R$，继续取 $\lambda=1$。有两种看似接近的实现：分别对位置、姿态算 Huber 后相加，或先求联合长度 $h=\sqrt{u^2+v^2}$，再对 $h$ 算一次 Huber。只要 $h\le1$，两种写法都给出 $(u^2+v^2)/2$，因此只用小误差样本做测试很难发现区别。

现在保持朝向误差为 $2^\circ$，让位置测量跳到 10 cm，得到 $u=10$、$v=0.4$。表中最后一列是损失对归一化朝向误差 $v$ 的导数。

| 残差分组 | 本帧损失 | 朝向梯度 |
|---|---:|---:|
| 位置、姿态各一块 | 9.58 | 0.400 |
| 整帧一块 | 9.508 | 0.040 |

分别计算时，位置贡献 9.5，姿态贡献 0.08，朝向梯度仍是 $v=0.4$。联合计算时，总长度为 $h=\sqrt{100.16}$，损失为 $h-0.5$，朝向梯度为 $v/h$。

两个损失值都在 9.5 左右，朝向收到的校正力度却相差约十倍。原因是联合长度进入线性区后，梯度沿 $(u,v)/h$ 分配，位置跳点把朝向分量也一起缩小了。如果位置由深度传感器给出、朝向由另一套可靠标记给出，分别计算可以保留朝向监督。如果一次错误匹配会让整帧位姿标签一起失效，按整帧限制梯度更符合这种误差来源。

在 PyTorch 里，若残差张量形状为 $(B,2)$，每行存放归一化后的 $(u,v)$，分别计算应当先对两列求逐元素 Huber，再按行求和、按批取均值。直接调用默认的 mean 会再除以 2。联合计算则先沿列求二范数，得到 $B$ 个长度，再对这些长度求 Huber 均值。两种实现都应让不同样本保留各自的残差长度。

实际记录至少保留位置误差（毫米）、角误差（度）以及各项进入线性区的比例。这样一次总损失下降时，还能分辨究竟是夹爪更接近目标，还是朝向变准了。

### 同一个 Huber 残差块，怎样在 PyTorch 和 Ceres 中对齐？

用一个二维重投影误差来检查接口。设预测像素减去观测像素得到 $f=(3,4)$，残差长度是 5 像素，阈值 $\delta=2$ 像素。我们希望一个观测点整体贡献一次 Huber。PyTorch 中先沿坐标维取范数，再计算 $H_2(5)=2(5-1)=8$。若分别对两个坐标计算 Huber 后求和，则得到 $4+6=10$。两种建模方式即使阈值相同也会给出不同结果。

在 Ceres 中，CostFunction 输出原始分量 3 和 4。求解器先计算整个块的平方范数 $s=25$，再调用 HuberLoss 的 Evaluate，最后把 $\rho(s)/2$ 计入目标。构造 HuberLoss 时传入的尺度仍是 2 像素。写成与上文相同的记号，就是 $\rho(s)=s$（当 $s\le\delta^2$），外段则为 $\rho(s)=2\delta\sqrt{s}-\delta^2$。代入本例，Evaluate 的首项是 16，求解器记录的代价是 8。[Ceres 的 LossFunction 接口与尺度约定](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#lossfunction)

还能用梯度检查两个实现。按链式法则，对残差向量的梯度为 $\rho'(s)f$；本例 $\rho'(25)=2/5$，所以梯度为 $(1.2,1.6)$。下面直接对 PyTorch 的块代价反传，两项都应该吻合。

```python
import torch
from torch.nn import functional as F

pixels = torch.tensor([[3., 4.]], requires_grad=True)
lengths = torch.linalg.vector_norm(pixels, dim=1)
cost = F.huber_loss(lengths, torch.zeros_like(lengths),
                    delta=2., reduction="sum")
cost.backward()
torch.testing.assert_close(cost, torch.tensor(8.))
torch.testing.assert_close(pixels.grad, torch.tensor([[1.2, 1.6]]))
```

若想直接查看 Ceres 的记录，可在装有 NumPy 和 pyceres 2.6 的独立环境中运行[两种残差块的完整算例](check_ceres_blocks.py)。它把求解步数设成零，直接读取同一初始点的 initial_cost。

这里按观测点求和，与 Ceres 累加各残差块的约定一致。若训练代码按有效观测点取均值，比较日志之前也要把 Ceres 总代价除以同样的点数。

## PyTorch 实作：一批四元数怎样反传

设网络输出形状为 $(B,4)$，预测和标签使用相同的四元数分量顺序与坐标约定。对每一行先归一化，再选取与预测点积非负的标签符号。此时两个单位四元数在三维单位球面 $S^3$（嵌入四维空间）上的夹角为 $\theta/2$。它们的差向量长度是 $2\sin(\theta/4)$，和向量长度是 $2\cos(\theta/4)$，因此可以用这两个长度和 atan2 算出旋转角。这个写法也避免了小角度时从接近 1 的点积反求 acos。

```python
import math
import torch
from torch.nn import functional as F


def unit_quaternions(q):
    if q.ndim != 2 or q.shape[1] != 4:
        raise ValueError("expected a batch of quaternions with shape (B, 4)")
    if not q.is_floating_point():
        raise TypeError("expected real floating-point coordinates")
    if q.dtype in (torch.float16, torch.bfloat16):
        q = q.float()
    norm = torch.linalg.vector_norm(q, dim=1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm < 1e-8).any():
        raise ValueError("expected a finite quaternion norm of at least 1e-8")
    return q / norm


def rotation_angles(pred, target):
    if pred.shape != target.shape:
        raise ValueError("pair each prediction with exactly one target")
    p, t = unit_quaternions(pred), unit_quaternions(target)
    dot = (p * t).sum(dim=1, keepdim=True)
    t = torch.where(dot < 0, -t, t)
    diff = torch.linalg.vector_norm(p - t, dim=1)
    total = torch.linalg.vector_norm(p + t, dim=1)
    return 4 * torch.atan2(diff, total)


# 本例按 (w, x, y, z) 排列，预测和标签都绕 z 轴。
half = math.radians(30) / 2
pred = torch.tensor([[1., 0., 0., 0.],
                     [math.cos(half), 0., 0., math.sin(half)]],
                    dtype=torch.float64, requires_grad=True)
target = torch.tensor([[1., 0., 0., 0.],
                       [-1., 0., 0., 0.]], dtype=pred.dtype)
angles = rotation_angles(pred, target)
torch.testing.assert_close(angles.rad2deg(), pred.new_tensor([0., 30.]))
torch.testing.assert_close(rotation_angles(pred, -target), angles)
terms = F.huber_loss(angles, torch.zeros_like(angles),
                     delta=math.radians(5), reduction="none")
terms.mean().backward()
torch.testing.assert_close(pred.grad[0], torch.zeros_like(pred[0]))
assert torch.isfinite(pred.grad).all() and pred.grad[1, 3] > 0
```

第一行已经对齐，梯度为零；第二行的预测绕 $z$ 轴多转了 $30^\circ$。最后一个断言检查梯度下降会减小这一行的正 $z$ 分量。

半精度输出先升到 float32，以免接近零的阈值在 float16 中舍入成零。本例拒绝模长低于 $10^{-8}$ 的输入。若遮挡帧用零四元数或 NaN 补齐，应在调用 rotation_angles **之前**按有效帧索引选出预测和标签，再对有效帧的损失取均值。

对恰好相差半圈的输入，两个四元数符号分支距离相同；代码在点积等于零时保留标签的原符号，得到的单侧更新方向取决于这个选择。

## 同一帧图像还可以监督哪些量

一帧抓取图像可以有几种标签：开度是多少、开度测量有多可靠、物体属于哪一类、物体框在哪里。同一次前向传播可以输出这几项，每个输出所需的信息不同。

**带不确定性的开度**。若模型同时输出均值 $\mu$ 和方差 $v>0$，高斯负对数似然去掉常数后为 $(\log v+(y-\mu)^2/v)/2$。固定残差为 2，预测方差为 1 时损失为 2；改为 4 时损失约为 1.193。继续增大方差，$\log v$ 项会逐渐抬高代价。这个例子说明遮挡样本可以有较宽的预测分布；判断方差是否可信，还要在留出数据上检查预测区间的覆盖率。[PyTorch GaussianNLLLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.GaussianNLLLoss.html)

**物体类别**。互斥类别用交叉熵时，单个硬标签的损失为 $-\log p_t$，其中 $p_t$ 是模型赋给真实类别的概率。PyTorch 的 CrossEntropyLoss 接收原始 logits，内部完成归一化。若密集检测中已经分对的背景框占多数，Focal Loss 再乘 $(1-p_t)^\gamma$。省略类别权重、取 $\gamma=2$，当 $p_t=0.9$ 时，交叉熵约 0.105，调制后约 0.00105；当 $p_t=0.1$ 时，对应值约 2.303 和 1.865。困难样本保留了较多权重，错误标签也可能因此持续影响训练。[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [Lin 等人的 Focal Loss 论文](https://arxiv.org/abs/1708.02002)

**物体框的位置**。两个单位正方形纵向对齐，横向边缘相距 1。此时交集为零，预测框向目标移动半个单位后仍无交集，两次 IoU 损失都是 1。GIoU 还计算最小轴对齐外接框中未被两框覆盖的面积占比：移动前为 $1/3$，移动后为 $0.5/2.5$。因此 $1-\mathrm{GIoU}$ 从 $4/3$ 降至 1.2，能区分这两次定位。这个选择与姿态一样，先取决于任务中怎样的变化算作改善。[GIoU 作者的几何演示](https://giou.stanford.edu/)

同样是检测头，训练目标也有版本差别。Fast R-CNN 对前景候选框的四个参数分别计算 Smooth L1。本站分析的 Ultralytics 8.4.202 中，YOLO11 的检测框同时使用 CIoU 与边距分布回归。读训练日志时，先确认模型版本和监督的是哪种坐标。[Fast R-CNN 论文第 2.3 节](https://arxiv.org/pdf/1504.08083) · [YOLO 框损失的源码与算例](../ultralytics/#loss)

## 阅读自测与验收

**同轴读数从 179° 到 −179°，最短角是多少？** 绕过角度分支边界只需 2°。先形成相对旋转，再把弧度角送入损失。

**预测与标签的四元数恰好互为相反数，角误差是多少？** 两者对应同一个旋转，角误差为零。交换夹指是否等效，还需要任务本身具有相应的对称性。

**只把第五次开度读数从 18 mm 改到 180 mm，哪种预测保持在 1 mm？** 阈值为 2 mm 的 Huber 拟合保持在 1 mm，两次计算中最后一个残差的导数都已封顶。

**同一个像素点的横纵偏差为 3 和 4，阈值为 2，日志里的 8 与 10 怎样核对？** 对整点的长度 5 算 Huber 得 8，对两个坐标分别算再相加得 10。随后还要确认批次使用求和还是均值。
