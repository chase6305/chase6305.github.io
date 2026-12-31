---
title: "姿态与回归损失怎么算：SO(3) 角误差、Huber 与梯度"
date: 2026-12-11
lastmod: 2026-12-15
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
eagerOriginalImages: ["assets/angle-wrap.webp", "assets/gripper-readings.webp", "assets/rotation-slopes.webp", "assets/robust-slopes.webp"]
images: ["assets/rotation-slopes.webp"]
reading_prerequisites: "向量范数、矩阵乘法与一阶导数。姿态示例用 SciPy 或 PyTorch。"
reading_focus: "同步换算残差和 Huber 阈值，检查单位、归约方式和旋转误差。"
related_posts:
  - "/posts/ai/last-action-tokenizer"
  - "/posts/robotics/dynamics/parameter-identification"
---

假设你要教机械臂把夹爪转到指定方向。屏幕显示当前角度是 **179°**，目标是 **−179°**。你会让它转几乎一整圈，还是轻轻挪一下？

<!-- reading-guide -->

<figure class="article-figure" id="fig-angle-wrap">
  {{< post-image src="assets/angle-wrap.webp" alt="表盘左侧，两根指针分处水平虚线上下。沿左边红弧只需转一小段，沿灰弧则要绕过整个右侧。" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">虚线处，+180° 和 −180° 指向同一方向。红弧表示两根指针之间的短路程。为便于观察，图中放大了指针间距。</span></figcaption>
</figure>

从青色指针走到虚线，只差 1°。越过虚线，再走 1° 就到了橙色指针。两次读数直接相减得到的 358°，恰好是沿灰弧绕远的那条路。

**误差算对了，接下来才是算损失。** 误差回答“还差多少”，损失给这个偏差打一个分，分数越小越好。训练时还有一个问题，预测稍微改一点，分数能降多少？这就要看斜率了。

先用同一个例子走完前两步。假设夹爪可自由绕这根轴转动，只有一个目标朝向。我们算出最短角是 2°，再选一个简单的计分规则，把误差平方后除以二。用度数手算，当前损失是 2 × 2 ÷ 2 = 2。再向目标转 1°，损失就降到 1 × 1 ÷ 2 = 0.5。**角度减半，损失降到原来的四分之一。** 后面的旋转代码统一用弧度计算。

当你怀疑某些大误差来自传感器跳数时，可以换一种计分规则。下文用 $H_\delta$ 表示 Huber 损失。误差幅度在阈值 $\delta$ 以内时，仍按平方除以二计分。超过阈值后，每多错一个单位，增加的分数就固定了。

如果你想先弄懂 Huber，可以直接看[夹爪的五次读数](#fig-gripper-readings)，试着判断最后一次读数应该占多大分量。想弄懂三维姿态误差，就从下面这个问题开始。

## 什么时候需要 SO(3)

SO(3) 是所有三维旋转组成的集合。可以想象在夹爪上画三根互相垂直的箭头，分别指向前、左、上。夹爪转动时，三根箭头一起转。比较两个完整姿态，就是找出让这组三根箭头同时对齐目标所需的最小转角。

**只有一个转轴时**，表盘就够用了。夹爪若只能绕已知轴转动，先求目标角减去预测角的弧度差 $d$。把它记成单位圆上的点，横坐标 $c=\cos d$，纵坐标 $s=\sin d$。再取 $\operatorname{atan2}(s,c)$，就能读出开头那个跨过边界的有符号短角。

**手腕能向任意方向转时**，它有三个旋转自由度，沿不同轴转动的次序会改变结果，这时应比较两个完整姿态。

**只关心吸盘朝哪边时**，可以只比较垂直于吸盘工作面的那根箭头，也叫法线。若绕法线自转也能完成抓取，对两条单位法线计算夹角就足够；完整姿态距离还会惩罚任务允许的自转。

两条单位法线的夹角也可以用 atan2 算：纵坐标取叉积长度，横坐标取点积。例如法线从正 z 变为负 z，点积为 −1、叉积为零，有向法线相差 180°。若标签只描述一根无首尾的轴，点积要先取绝对值，同一对观测的轴线夹角为 0°。吸盘的工作面有朝向时，应保留这个符号。

### 自由旋转的最短角

先把预测姿态当作起点。想象你跟着夹爪一起转，站在这个起点看目标。此时还需要做的那次转动，叫作**相对旋转**。下面的矩阵 $E$ 记录这次转动，角度 $\theta$ 表示它有多大。

设 $R,\hat R\in SO(3)$ 都把工具坐标变到世界坐标。先算 $E=\hat R^\top R$，即从预测姿态看目标还差的旋转。若坐标系整体左乘同一个世界旋转，相对矩阵保持不变。由于三维旋转矩阵的迹为 $1+2\cos\theta$，最短旋转角满足

$$
\theta=\arccos\!\left(\frac{\operatorname{tr}(E)-1}{2}\right),
\qquad 0\le\theta\le\pi .
$$

实现时应检查输入为正交且行列式为 +1 的旋转；浮点舍入造成的轻微越界可以裁到 $[-1,1]$。直接对这条 acos 公式反传，在两端会遇到很大的导数甚至非有限值。用它做评估和把它接入训练图是两个不同的数值问题。[SciPy 的旋转角约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.magnitude.html)

单位四元数同样可以计算这个角。先按同一分量顺序、乘法约定构造相对四元数 $q_e=\hat q^{-1}\otimes q=(w,\mathbf v)$。最短旋转半角的正弦是 $s=\|\mathbf v\|$，余弦是 $c=|w|$，所以 $\theta=2\operatorname{atan2}(s,c)$。

取绝对值使 $q_e$ 和 $-q_e$ 给出相同结果；直接对四元数四个分量求 MSE 会把这两个完全相同的姿态判成有误差。若网络输出四元数，归一化前还要处理零范数输出。本文的 PyTorch 算例按 $(w,x,y,z)$ 写常量，SciPy 的 as_quat 默认按 $(x,y,z,w)$ 返回。跨库传递前应显式对齐顺序。[SciPy 四元数约定](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.as_quat.html)

**同样是 2°，换成 Huber 后会得多少分？** 开头用半平方算出了 2。现在把阈值设在 1°，分两段手算。

1. 从 0° 到 1°，按半平方计分，得到 1 × 1 ÷ 2 = 0.5。
2. 从 1° 到 2°，按阈值处的斜率继续累加，再加 1 × 1 = 1。

合起来是 1.5 平方度。下面的代码把角度和阈值一起换成弧度，所以最后一行要把 1.5 乘以“1° 对应的弧度数”的平方。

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

先分清三个容易混淆的角度。下面都绕同一根轴旋转，角度可以跨过 ±180° 的分界。

| 当前读数 | 哪些朝向能完成任务 | 最少还需转多少 |
| --- | --- | --- |
| 179° | 只有 −179° | 向前转 2°，跨过表盘分界 |
| 179° | 只有 0° | 往回转 179° |
| 179° | 0° 和 180° 都可以 | 向前转 1°，到达 180° |

第一行是开头的表盘。第三行可以想象成夹住一块方糖，左右夹指互换也能夹稳。如果一侧装有必须接触指定表面的探头，就得按第二行算。**先选出能完成任务的朝向，再给剩余的误差打分。**

下面先看第二行。假如能把误差减小一点，哪种损失降得最快？看表格最后一行，同样差 179°，测地半平方的斜率最大，矩阵弦长的斜率最小。[图 2](#fig-rotation-slopes) 画出了从对齐到半圈之间的整个变化过程。

表中角度用度数标记，求导时换算为弧度。Huber 阈值取 $5^\circ$，约为 0.0873 弧度。三列斜率依次为 $\theta$、$\min(\theta,\delta)$ 和 $\sin\theta$。

| 相对角 | 测地半平方 | 角度 Huber | 矩阵弦长 |
|---|---:|---:|---:|
| 2° | 0.0349 | 0.0349 | 0.0349 |
| 30° | 0.5236 | 0.0873 | 0.5000 |
| 179° | 3.1241 | 0.0873 | 0.0175 |

<figure class="article-figure" id="fig-rotation-slopes">
  {{< post-image src="assets/rotation-slopes.webp" alt="测地半平方的斜率随角度增加，弦长损失在九十度达到峰值后回落，Huber 在五度以后保持水平" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text">横轴用度方便读数，斜率按弧度计算。在 180° 处，空心圆表示从小于半圈的一侧趋近时的斜率；弦长损失的斜率到达零。</span></figcaption>
</figure>

在这个固定转轴的例子里，弦长损失对 $179^\circ$ 错误给出的校正信号，甚至小于对 $2^\circ$ 错误给出的信号。如果接近半圈的样本是**可信的初始姿态偏差**，而训练目标又要求迅速纠正它，测地半平方会保留更强的信号。如果这样的样本来自**偶发的标注翻转**，角度 Huber 可以限制它对这次更新的影响。表中是角度导数；要算网络参数的更新，还要乘角度对网络输出及参数的导数。

再看第三行。如果工具绕自身 $z$ 轴转半圈，两根夹指正好互换。用 $S$ 表示这个半圈旋转，原目标是 $R$，交换夹指后的目标就是 $RS$。当任务允许互换时，分别算到两个目标的距离，选更小的那个。写成公式就是

$$
e_{\rm grasp}=\min\bigl(d(\hat R,R),\; d(\hat R,RS)\bigr).
$$

<div class="blog-experiment" id="try-grasp" tabindex="-1">

{{< grasp-angle >}}

</div>

**为什么勾选后，连调整方向都反了？** 保持预测 179°、阈值 5°。只允许 0° 时，预测要往小调，导数是正的。允许互换后，最近的目标变成 180°，预测反而要往大调，导数变成负的。梯度下降总是沿着导数的反方向走。

还可以单独试一次阈值的作用。取消互换，把阈值从 5° 改到 1°。最短角仍是 179°，导数从约 +0.0873 降到 +0.0175。**允许互换改变了目标，调小阈值只减弱了这次纠正的力度。**

### 真正旋转工具时，该沿哪一根轴更新？

上表只给出了斜率的大小。要确定三维空间里的方向，继续用 $E=\hat R^\top R$，把它写成绕单位轴 $\mathbf u$ 旋转 $\theta$。

在预测工具的局部坐标中选一个单位方向 $\mathbf h$，让预测额外转过很小的角 $\varepsilon$，即右乘一个微小旋转。若 $0<\theta<\pi$，最短角对这一步的导数为 $-\mathbf u^\top\mathbf h$：沿误差轴朝目标转，角误差以相同速率减小；垂直于误差轴转，角误差的一阶变化为零。

因此角度 Huber 对这三个局部旋转自由度的梯度为

$$
\mathbf g_{\rm tool}
= -\min(\theta,\delta)\,\mathbf u.
$$

这条式子的负号对应“转动预测、固定目标”。可以用迹公式验证：将预测右乘微小旋转后，新的相对旋转为 $\exp(-\varepsilon[\mathbf h]_\times)E$。

这里 $[\mathbf h]_\times\mathbf x=\mathbf h\times\mathbf x$。对相对旋转的迹求导，再代入相对矩阵迹与角度的余弦关系，就得到上述方向导数。在已经对齐处，角度 Huber 的梯度为零。[Solà 对局部与全局旋转扰动的推导](https://arxiv.org/abs/1711.02508)

例如，预测工具已经绕**世界 z 轴**转了 90°，目标还要求它绕**自身 x 轴**再转 30°。此时工具 x 轴指向世界 y 轴。取 $\delta=5^\circ$（计算时转弧度），局部梯度为 $(-0.0873,0,0)$；若更新约定是在世界系左乘微小旋转，对应的世界梯度为 $\hat R\mathbf g_{\rm tool}=(0,-0.0873,0)$。

两种写法的损失和下降方向在物理上相同。四元数网络的四个输出分量还经过归一化和参数化的链式求导，直接取其中三个分量会改变梯度的含义。[跳到 PyTorch 批量实现](#pytorch-实作一批四元数怎样反传)

## 从单个误差到一次反向传播

先看一个读数。夹爪实际开度是 30 mm，模型预测 20 mm，少报了 10 mm。假设传感器偶尔会跳数，我们希望大误差仍然扣分，但不希望一次跳数主导整批训练。

**不用背公式，先算这 10 mm 怎样扣分。** 取阈值 2 mm。前 2 mm 按半平方计分，得到 2 × 2 ÷ 2 = 2。剩下 8 mm，每毫米加 2 分，得到 8 × 2 = 16。两段相加就是 18。

| 误差幅度 | 前 2 mm 以内 | 超出部分 | Huber 总分 |
| --- | ---: | ---: | ---: |
| 1 mm | 1 × 1 ÷ 2 | 0 | 0.5 |
| 2 mm | 2 × 2 ÷ 2 | 0 | 2 |
| 3 mm | 2 × 2 ÷ 2 | 1 × 2 | 4 |
| 10 mm | 2 × 2 ÷ 2 | 8 × 2 | 18 |
| 11 mm | 2 × 2 ÷ 2 | 9 × 2 | 20 |

从 2 到 3，损失多了 2。从 10 到 11，损失也只多了 2。想象沿着一段坡度固定的直坡上山，走得越远，海拔越高，坡度却始终相同。**损失值对应海拔，导数对应坡度。** 换成平方损失，同样两步会分别多扣 5 分和 21 分。

**把手算写成通用公式。** 用 $y$ 表示实际读数，$\hat y$ 表示预测值，残差 $r=y-\hat y$ 保留方向，$|r|$ 表示偏差有多大。把表里的 2 mm 换成任意正阈值 $\delta$。

- 没超过阈值时，直接取半平方。
- 超过阈值时，先记下走到阈值的 $\delta^2/2$，再加上超出部分的 $\delta(|r|-\delta)$。合并这两项，就得到下面的第二行。

$$
H_\delta(r)=
\begin{cases}
r^2/2, & |r|\le\delta,\\
\delta(|r|-\delta/2), & |r|>\delta.
\end{cases}
$$

**同一个例子，导数为什么有时是 +2，有时是 −2？** 先看你在改变哪个数。

- 让残差从 10 增到 11，损失从 18 增到 20。对残差求导，得到 +2。
- 保持读数 30 不动，让预测从 20 增到 21。残差从 10 降到 9，损失从 18 降到 16。对预测求导，得到 −2。

一般地，对残差的导数是 $\psi(r)=\operatorname{clip}(r,-\delta,\delta)$。这里的 clip 表示把超出范围的数收回到最近的边界。

由于残差等于读数减预测，对预测的导数要翻转符号，即 $\partial L/\partial\hat y=-\psi(r)$。在阈值处，两段的高度和斜率都接得上，二阶导数从 1 跳到 0。[SciPy 的 Huber 定义](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html) · [Huber 的原始论文](https://doi.org/10.1214/aoms/1177703732)

**把三个样本放进同一批。** 仍取 $\delta=2$。分别对下表的平方、绝对值、Huber 三列取平均，就得到 MSE、MAE 和平均 Huber 损失。平方项对残差的导数为 $2r$，绝对值项在非零处为 $\operatorname{sign}(r)$，在零处可取次梯度零。

| 残差 $r$ | 平方 | 绝对值 | Huber | Huber 对预测的导数（取均值前） |
|---:|---:|---:|---:|---:|
| −1 | 1 | 1 | 0.5 | +1 |
| 2 | 4 | 2 | 2 | −2 |
| 10 | 100 | 10 | 18 | −2 |

MSE 为 35，MAE 为 $13/3$，三项 Huber 损失之和为 0.5 + 2 + 18 = 20.5，均值为 $20.5/3$。取平均时，最后一列也要逐项除以 3。按表中顺序，三个预测值的梯度分别为 $1/3$、$-2/3$ 和 $-2/3$。

最后一个误差从 10 增到 100 时，Huber 值仍会从 18 增到 198，但它对预测的梯度保持为 $-2/3$。

**网络权重的梯度也会封顶吗？** 还要看权重怎样影响预测。以 $\hat y=wx$ 为例，若 $w=0$、$y=10$，输入 $x=1$ 和 $x=100$ 给出相同残差，却会给权重 $w$ 分别贡献 −2 和 −200 的梯度（取均值前）。

```python
import torch
from torch.nn import functional as F

pred = torch.zeros(3, requires_grad=True)
target = torch.tensor([-1., 2., 10.])
terms = F.huber_loss(pred, target, delta=2., reduction="none")
torch.testing.assert_close(terms, torch.tensor([0.5, 2., 18.]))
loss = terms.mean()
torch.testing.assert_close(loss, pred.new_tensor(20.5 / 3))
loss.backward()
torch.testing.assert_close(pred.grad, torch.tensor([1., -2., -2.]) / 3)
```

**先检查预测和标签是否逐项配对。** 假设两个预测为 0 和 10，标签也恰好是 0 和 10，但预测形状为 `(2, 1)`，标签形状为 `(2,)`。广播做减法时，每个预测都会与两个标签比较，四个绝对误差变成 0、10、10、0。

阈值取 2，均值便从应有的 0 变成了 9。单输出回归可以给标签加最后一维，再检查 `pred.shape == target.shape`。批量大小为 1 时也应保留样本轴。

对形状为 $(B,T,D)$ 的张量，默认均值的分母是 $BTD$。如果序列有补齐位置，先挑出有效元素再求均值；整批都无效时跳过该次更新。若每条轨迹应占相同权重，就先在每条有效轨迹内部求均值，再平均轨迹。例如短轨迹只有一帧，损失为 4；长轨迹的三帧损失都是 0。按帧平均是 1，按轨迹平均是 2。训练日志应记录使用的分母。[PyTorch HuberLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.HuberLoss.html)

## 阈值随单位一起走

**把毫米改成米，训练曲线突然下降了，模型变准了吗？** 假设夹爪仍然偏了 3 mm，Huber 阈值仍是 2 mm。只改记录单位，看看同一次预测会得到什么分数。

| 记录单位 | 残差 | 阈值 | Huber 损失 |
| --- | ---: | ---: | ---: |
| 毫米 | 3 | 2 | 4 mm² |
| 米 | 0.003 | 0.002 | 0.000004 m² |

误差和阈值的数值都缩小了 1,000 倍，损失的数值就缩小了 100 万倍。夹爪还停在原处。一般地，对 $a>0$ 有 $H_{a\delta}(ar)=a^2H_\delta(r)$。单独优化这一项时，最优位置不变。如果还要加上朝向损失，直接相加就会让位置这项在总分里轻了 100 万倍。

一个方便的办法是先问**误差是阈值的几倍**。按毫米算，3 ÷ 2 = 1.5。按米算，0.003 ÷ 0.002 也等于 1.5。把这个倍数送进阈值为 1 的 Huber，两次都得到 1.0。后面合并位置和姿态时还会用到这个办法。

**手头没有现成阈值怎么办？** 可以先在训练集上跑一个基线模型，看看平常会偏多少。假设五个残差是 −2、−1、0、1、25 mm，其中最后一个特别大。

1. 找中心。排在中间的数是 0，这就是残差的中位数 $m$。
2. 看每个数离中心多远。距离依次为 2、1、0、1、25 mm，排序后是 0、1、1、2、25 mm。中间的 1 mm 就是绝对偏差的中位数（MAD）。
3. 估计噪声尺度。若普通测量噪声近似服从高斯分布，可用 $s=1.4826\,\mathrm{MAD}$ 估计标准差，这里约为 1.48 mm。
4. 试一个候选阈值。若希望在两倍噪声尺度处转入线性区，就取 $2s\approx2.97$ mm。这等价于先把残差除以 $s$，再用阈值 2 来确定分段位置。[SciPy 对 MAD 的定义与正态缩放](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)

即使最后的 25 变成 250，中间的距离仍是 1 mm。如果大量读数重复，MAD 也可能等于零。这时先改用设备测量精度等已知的正尺度，避免除以零。

**怎样比较候选阈值？** 同一个 10 mm 误差，阈值为 2 mm 时损失是 18，改为 1 mm 就变成 9.5。仅看训练损失会误以为第二个模型更好。应让各个模型在同一批验证样本上预测，再用毫米比较典型误差和最差情况。[下文用五次读数演算这个选择过程。](#用哪一组数据选阈值)

PyTorch 的 Smooth L1 在 $\beta=\delta>0$ 时等于 $H_\delta/\delta$。取 $r=10$、$\beta=\delta=2$，Huber 为 18，Smooth L1 为 9，外段斜率分别为 2 和 1。只有阈值为 1 时两者数值完全一致。

scikit-learn 的 HuberRegressor 还同时拟合回归系数、截距和尺度，其 epsilon 作用于按尺度归一化的残差，模型也带有系数正则项。[SmoothL1Loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.SmoothL1Loss.html) · [HuberRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.HuberRegressor.html)

## 用导数选择鲁棒损失

假设夹爪开度预测为 **20 mm**，传感器却报了 **23 mm**。你怀疑传感器偶尔会跳数，又担心这次确实是模型猜错了。应该让这条读数把预测往上拉多少？

先做一次很小的实验。只调整预测值这一个数，暂时不经过神经网络。把残差 3 mm 除以参考尺度 1 mm，得到 3。下面各个函数都用单位尺度，沿用 $r=y-\hat y$ 的方向。把残差导数记作 $\psi$，它告诉我们预测该往哪边调。正值往上调，负值往下调。

**先读图。** 在横轴找到 3，向上看三条曲线。纵轴越高，这条偏大的读数越能把预测往上拉。曲线落到零，说明这条读数在当前位置不再推动预测变化。

<figure class="article-figure" id="fig-robust-slopes">
  {{< post-image src="assets/robust-slopes.webp" alt="单位尺度下，Huber 梯度在正残差达到一后保持为一，Cauchy 梯度回落但仍为正，Tukey 梯度回到零" >}}
  <figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text">三种损失在小误差处都有近似相同的斜率变化。到残差 3 时，Huber、Cauchy 和 Tukey 的导数分别是 1、0.3 和 0。负残差一侧的导数符号相反。</span></figcaption>
</figure>

**再试着更新一次。** 假设每次都把预测往上调 $0.1\times\psi$ 毫米。这个步长只是为了演算。第一行用半平方作参照，方便比较各函数在小误差附近的表现。

| 损失 | 残差为 3 时的导数 | 从 20 mm 出发，走一步到哪里 |
| --- | ---: | ---: |
| 半平方 | 3 | 20.300 mm |
| Huber | 1 | 20.100 mm |
| Pseudo-Huber | 约 0.949 | 约 20.095 mm |
| Log-Cosh | 约 0.995 | 约 20.0995 mm |
| Cauchy | 0.3 | 20.030 mm |
| Welsch | 约 0.00037 | 约 20.000037 mm |
| Tukey 双权 | 0 | 20.000 mm |

<div class="blog-experiment" id="try-penalty" tabindex="-1">

{{< loss-step >}}

</div>

拿 Cauchy 验算。它在单位尺度下的导数是 $r/(1+r^2)$。代入 3，得到 3 ÷ (1 + 9) = 0.3。于是预测增加 0.1 × 0.3 = 0.03 mm。若读数继续跳到 30 mm，残差变成 10，导数反而降到 10 ÷ 101 ≈ 0.099，预测只增加约 0.01 mm。

**如果 23 mm 恰好是真值呢？** 此时 Tukey 在 20 mm 处给出零梯度。只靠这一条读数，重复同样的更新也到不了 23 mm。实际训练中，若大批样本一开始就没有梯度，可以先检查初始预测和尺度，看看有多少样本还在提供校正信号。

看完这一步，再根据数据来源选择候选函数。

- **大误差仍可能是真的。** Huber 会保留有上限的校正力度。若还需要连续的二阶导数，可以试 Pseudo-Huber 或 Log-Cosh。
- **读数偏得越远，越可能是传感器故障。** Cauchy 和 Welsch 会逐渐减弱它的影响。Welsch 在上表中仍有微小的梯度，Tukey 超过阈值后则精确为零。
- **低估和高估的代价不同。** 例如开度估小可能让夹爪碰到物体，估大一点仍有余量。此时应单独考虑误差方向，下文用分位数损失演算。

**复算用的公式。** 下表中 $c>0$ 是尺度，$u=r/c$ 表示误差有多少个尺度。复算上面的例子时取 $c=1$、$r=3$。Tukey 在 $|u|<1$ 时使用内段。

| 损失 | 单元素计算 | 残差导数 |
|---|---|---|
| Pseudo-Huber | $c^2(\sqrt{1+u^2}-1)$ | $r/\sqrt{1+u^2}$ |
| Log-Cosh | $c^2\log\cosh(u)$ | $c\tanh(u)$ |
| Cauchy | $(c^2/2)\log(1+u^2)$ | $r/(1+u^2)$ |
| Welsch | $(c^2/2)(1-e^{-u^2})$ | $r e^{-u^2}$ |
| Tukey 双权 | 内段 $c^2[1-(1-u^2)^3]/6$，其余 $c^2/6$ | $\lvert u\rvert<1$ 时为 $r(1-u^2)^2$，其余为零 |
{.table-readable}

Pseudo-Huber 和 Log-Cosh 在原点附近都近似半平方，远处的斜率幅值趋近 $c$。两者对残差是凸函数，但这不能保证神经网络的训练目标也对权重凸。Charbonnier 的常见写法与 Pseudo-Huber 可能相差尺度或常数，比较实现时先核对小误差附近的曲率。[Barron 对常见鲁棒罚函数的统一推导](https://openaccess.thecvf.com/content_CVPR_2019/papers/Barron_A_General_and_Adaptive_Robust_Loss_Function_CVPR_2019_paper.pdf)

还可以对照表格的后两列。Cauchy 的导数越来越接近零，损失却仍按对数增长。Welsch 的损失逐渐接近上限，Tukey 的损失在有限距离就达到上限。[Ceres 鲁棒损失与残差块](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#lossfunction)

[图 2](#fig-rotation-slopes) 和[图 3](#fig-robust-slopes) 是按公式绘制的曲线。在安装 Matplotlib、Pillow 和中文字体的环境中运行 `python plot_loss_curves.py --output figures` 即可重画。[下载绘图脚本](plot_loss_curves.py)

**分位数损失怎样区分低估和高估？** 假设真实开度是 23 mm。预测 20 mm 和预测 26 mm 都差 3 mm。若取 $\tau=0.9$，低估时每毫米扣 0.9 分，高估时每毫米只扣 0.1 分。所以前者扣 2.7 分，后者扣 0.3 分。

把这两种情况写在一起，就是 $L_\tau(r)=\max(\tau r,(\tau-1)r)$，其中 $0<\tau<1$。取 $\tau=0.5$ 时，两边每毫米都扣 0.5 分，损失恰好是绝对误差的一半。接下来看看改变这个比例，为什么会让同一组读数得到不同的预测。

### 同一组开度读数，四种损失各会预测多少？ {data-short-id="opening-outlier"}

夹爪固定不动，传感器读了五次。如果只能报一个数，报多少才能让五次损失之和最小？

<figure class="article-figure" id="fig-gripper-readings">
  {{< post-image src="assets/gripper-readings.webp" alt="夹爪保持夹住方块，五次开度偏差依次为 0、0、0、2、18 毫米，最后一次明显偏大。" >}}
  <figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text">夹爪保持不动。屏幕显示的是开度相对标称值的偏差，单位为毫米。读数 0 表示和标称值一致，夹爪仍然张开。</span></figcaption>
</figure>

五个数直接平均得到 (0 + 0 + 0 + 2 + 18) ÷ 5 = 4 mm，但五次读数里有四次都没超过 2 mm。最后那个 18 把平均值拉高了。

试试报 **1 mm**。把每次读数想成一次投票，读数比预测高就往上拉，比预测低就往下拉。这里把 Huber 的阈值设为 2 mm，每票的力度最多为 2。

- 三个 0 各往下拉 1，合计往下拉 3。
- 读数 2 往上拉 1。
- 读数 18 虽然比预测高 17，也只能往上拉 2。

向上和向下的力度都是 3，正好抵消。这就解释了为什么 Huber 会选 1 mm。这里的“拉力”表示让损失下降的方向和力度，和对预测值求出的导数符号相反。

把刚才试报的数记为常数 $a$，每次观测的残差为 $y_i-a$，五次观测等权。没有网络结构或学习率的干扰，可以直接看损失函数怎样改变最优预测。

| 希望最小化的样本平均损失 | 最优预测 | 手算依据 |
|---|---:|---|
| MSE | 4 mm | 残差之和为零，均值为 $(2+18)/5=4$。 |
| MAE | 0 mm | 五个数排序后第三个是 0，移动到正数会同时离三个零更远。 |
| Huber，$\delta=2$ mm | 1 mm | 在 $a=1$ 处，截断后的五个残差为 $(-1,-1,-1,1,2)$，恰好相抵。 |
| 分位数损失，$\tau=0.9$ | 18 mm | 在 2 和 18 之间每提高预测 1 mm，四个低读数合计增加 0.4 的损失，最高读数减少 0.9；越过 18 后五项损失都上升。 |
{.table-compact}

Huber 的 1 mm 也可以直接解出来。在 $0\le a\le2$ 内，三个零各贡献 $-a$，读数 2 贡献 $2-a$，读数 18 的贡献封顶为 2。令总和 $-3a+(2-a)+2=0$ 即得 $a=1$。因为目标关于 $a$ 凸，这个平衡点就是全局最小点。

现在只把最后的 18 改为 180。MSE 的最优预测从 4 跳到 36.4 mm，Huber 仍取 1 mm，MAE 仍取 0 mm，90% 分位数则跟到 180 mm。该相信哪一个结果，取决于这次大读数的含义：若它是偶发跳点，中心位置估计应少受它牵动；若它是一次真实的大开度，且任务关心上尾，就应保留这个观测。五个样本算出的经验分位数也会随单次观测大幅变化。

### Huber 怎样给异常观测降权？

刚才用截断后的残差求出了最优位置。同一过程还能写成迭代重加权最小二乘（IRLS）。在**当前**预测处，对每个非零残差取 $w_i=\psi(r_i)/r_i$。Huber 的内段权重为 1（包括零残差），外段权重为 $\delta/|r_i|$。固定这组权重解一次加权最小二乘，再用新的残差重新计算权重。[statsmodels 的 Huber 权重定义](https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.weights.html)

仍用 0、0、0、2、18 mm，从 $a=0$ 起步，第一次权重是 1、1、1、1、1/9。加权均值为 $4/(4+1/9)=36/37$ mm，一步便接近上一节算出的 1 mm。最后一个读数仍然参与计算，但它的权重会随误差增大而减小。

这也能查出一种自动求导错误。取 $r=10,\delta=2$，当前权重 $w=0.2$。固定 $w$ 时，对 $wr^2/2$ 求导得到 $wr=2$，与 Huber 梯度相同。若把 $w=2/|r|$ 也放进同一次反传，乘积在正半轴外段化成 $r$，导数就只剩 1。

用神经网络直接训练时，可以调用 Huber 原函数；实现 IRLS 子问题时，应把这一轮的权重固定下来。两种写法能在当前点给出同样的一阶导数，各自记录的目标函数值可以不同。

### 用哪一组数据选阈值？

仍在原来的五个读数上拟合，分别取 1、2、4 mm 为 Huber 阈值。另给一组固定的验证读数 0、0、0、2、6 mm，只用它们评估已经拟合好的位置。下面所有列都用毫米，最后两列分别对五个验证误差取平均绝对值和最大绝对值。

| 阈值 | 训练得到的位置 | 验证 MAE | 验证最大误差 |
|---:|---:|---:|---:|
| 1 | 0.667 | 1.733 | 5.333 |
| 2 | 1.000 | 1.800 | 5.000 |
| 4 | 1.500 | 1.900 | 4.500 |

拿中间一行验算。训练得到的位置是 1 mm，和验证读数 0、0、0、2、6 逐个相减，取绝对值得到 1、1、1、1、5 mm。平均值为 (1 + 1 + 1 + 1 + 5) ÷ 5 = 1.8 mm，最大值为 5 mm。

现在假设你要验收这台夹爪。**选哪一行，取决于事先定好的验收条件。**

- 要求平均绝对误差尽量小，就看第三列。阈值 1 mm 的结果最好，平均偏差约 1.73 mm。
- 要求这五次都不能偏过 4.8 mm，就看最后一列。只有阈值 4 mm 通过，最大偏差为 4.5 mm。这里的 4.8 mm 是验收上限，4 mm 是训练时改变损失斜率的位置。

这五个构造读数用于手算选择过程。采集真实轨迹时，可以按采集轮次划分训练、验证与最终测试，避免相邻帧落到不同集合；确定阈值后，再用保留的测试轮次报告结果。

## 把位置和姿态合成一次训练更新

假设夹爪离目标还有 **2 cm**，朝向还差 **2°**。两个数都是 2，训练时应该同样重视吗？

先给每项选一把尺子。假设位置偏到 1 cm、角度偏到 5° 时，我们就希望各自的损失开始线性增长。把实际误差除以这两个阈值，就能看出哪一项已经超出自己的阈值。

| 项目 | 实际误差 ÷ 阈值 | 用阈值为 1 的 Huber 计分 |
| --- | --- | --- |
| 位置 | 2 cm ÷ 1 cm = 2 | 超过阈值，0.5 + (2 − 1) = 1.5 |
| 朝向 | 2° ÷ 5° = 0.4 | 还在平方段，0.4 × 0.4 ÷ 2 = 0.08 |

两项等权相加，这一帧的损失就是 **1.5 + 0.08 = 1.58**。如果希望同样的朝向偏差在总分中占两倍的分量，就只把朝向那项乘以 2，总分变成 1.5 + 2 × 0.08 = 1.66。两项进入线性区的位置都没有改变。

把表格写成公式。$d=\|\hat p-p\|_2$ 是夹爪到目标点的直线距离，$\theta$ 是到有效目标朝向的最短角。两把尺子记作 $s_p$ 和 $s_R$，朝向的额外权重记作 $\lambda$。

$$
L_{\rm pose}=H_1(d/s_p)+\lambda H_1(\theta/s_R).
$$

**调尺度和调权重有什么区别？** 把角度尺度从 5° 缩到 2.5°，原来的 2° 就从 0.4 倍变成 0.8 倍，朝向损失变成 0.32，足足翻了两番。如果只把权重加倍，朝向贡献则是 0.16。调尺度还会改变哪些样本落在线性区。

上例默认各个旋转方向共用一把尺子。如果传感器绕某一根轴的测量特别不准，可在协方差所属坐标系中先对白化后的旋转向量取范数，再施加鲁棒损失。这样各方向的误差会按各自的不确定性参与计算。

### 一个位置跳点，会不会削弱朝向的梯度？

令 $u=d/s_p$、$v=\theta/s_R$，继续取 $\lambda=1$。有两种看似接近的实现：分别对位置、姿态算 Huber 后相加，或先求联合长度 $h=\sqrt{u^2+v^2}$，再对 $h$ 算一次 Huber。只要 $h\le1$，两种写法都给出 $(u^2+v^2)/2$，因此只用小误差样本做测试很难发现区别。

现在保持朝向误差为 $2^\circ$，让位置测量跳到 10 cm，得到 $u=10$、$v=0.4$。表中最后一列是损失对归一化朝向误差 $v$ 的导数。

| 残差分组 | 本帧损失 | 朝向梯度 |
|---|---:|---:|
| 位置、姿态各一块 | 9.58 | 0.400 |
| 整帧一块 | 9.508 | 0.040 |

先把表里的两个梯度算出来。

- **分开算**时，位置贡献 9.5，姿态贡献 0.08。朝向还在平方段，对 $v$ 求导就是 $v=0.4$。位置读数再大也不出现在这一步里。
- **合起来算**时，联合长度 $h=\sqrt{100.16}\approx10.008$，损失为 $h-0.5$。对 $v$ 求导得到 $v/h$，代入就是 0.4 ÷ 10.008 ≈ 0.040。位置读数出现在分母里。

两个损失值都在 9.5 左右，朝向收到的校正力度却相差约十倍。原因是联合长度进入线性区后，梯度沿 $(u,v)/h$ 分配，位置跳点把朝向分量也一起缩小了。如果位置由深度传感器给出、朝向由另一套可靠标记给出，分别计算可以保留朝向监督。如果一次错误匹配会让整帧位姿标签一起失效，按整帧限制梯度更符合这种误差来源。

在 PyTorch 里，若残差张量形状为 $(B,2)$，每行存放归一化后的 $(u,v)$，分别计算应当先对两列求逐元素 Huber，再按行求和、按批取均值。直接调用默认的 mean 会再除以 2。联合计算则先沿列求二范数，得到 $B$ 个长度，再对这些长度求 Huber 均值。两种实现都应让不同样本保留各自的残差长度。

实际记录至少保留位置误差（毫米）、角误差（度）以及各项进入线性区的比例。这样一次总损失下降时，还能分辨究竟是夹爪更接近目标，还是朝向变准了。

### 同一个 Huber 残差块，怎样在 PyTorch 和 Ceres 中对齐？ {data-short-id="residual-groups"}

假设图像上有一个标记点，预测位置向右偏了 3 个像素，向下偏了 4 个像素。你在 PyTorch 里看到损失是 10，同事在 Ceres 里看到 8，调试时又打印出一个 16。**先别改阈值，这三个数都有出处。**

把横、纵两个偏差写成 $f=(3,4)$，阈值统一取 2 像素。把这两个坐标交给同一次鲁棒损失计算，就叫把它们放进同一个残差块。

| 看到的数 | 算到了哪一步 | 代入本例 |
| --- | --- | --- |
| 10 | 横、纵坐标各算一次 Huber，再相加 | $H_2(3)+H_2(4)=4+6$ |
| 8 | 先算直线距离，再对整个点算一次 Huber | $\sqrt{3^2+4^2}=5$，所以 $H_2(5)=8$ |
| 16 | Ceres 的 `Evaluate` 返回的第一项，求解器还要乘 ½ | $2\times2\times5-2^2=16$ |
{.table-readable .table-compact}

**怎样让两边都得到 8？** 在 PyTorch 里，先用 `vector_norm` 把一行的两个坐标变成一个长度 5。在 Ceres 里，让同一个 `CostFunction` 输出原始分量 3 和 4，给这个块挂一个尺度为 2 的 `HuberLoss`。

Ceres 内部会先算平方距离 $s=25$。当 $s\le\delta^2$ 时，$\rho(s)=s$。超过这个范围后，$\rho(s)=2\delta\sqrt{s}-\delta^2$。求解器把 $\rho(s)/2$ 计入目标，所以这里记录的是 16 ÷ 2 = 8。[Ceres 的 LossFunction 接口与尺度约定](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#lossfunction)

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

先把一个批次缩小到两帧。两帧都要求夹爪回到零度，第一帧已经对齐，第二帧绕 $z$ 轴多转了 30°。这次要求夹指方向一致，Huber 阈值取 5°。运行代码前，可以先猜两件事。哪一帧应该提供梯度？把标签的四个数全部变号，结果会变吗？

**先从角度算出预期的损失。** 第一帧误差为零，损失也为零。第二帧已经超过阈值，代入 Huber 的线性段，得到 5 × (30 − 5 ÷ 2) = 137.5 平方度。代码使用弧度，所以还要乘 $(\pi/180)^2$，得到约 0.041885 rad²。两帧取平均，最终应看到约 **0.020942 rad²**。

| 代码中的变量 | 本例形状 | 里面装的是什么 |
| --- | --- | --- |
| `pred`、`target` | `(2, 4)` | 两帧，每帧一个四元数，分量顺序为 w、x、y、z |
| `angles` | `(2,)` | 每帧一个角误差，约为 0 和 0.523599 弧度 |
| `terms` | `(2,)` | 每帧一项损失，约为 0 和 0.041885 |
| `loss` | `()` | 一个标量，两项损失的平均值 |
| `pred.grad` | `(2, 4)` | 每帧四个输入分量各自的梯度 |

**第二帧的目标为什么写成 −1 开头？** 单位四元数 $(1,0,0,0)$ 和 $(-1,0,0,0)$ 都表示零旋转。这里特意换个符号，检验代码能不能认出同一个朝向。把预测和标签按行归一化后，若点积为负，`torch.where` 就把这一行标签整体变号。这个操作对任何刚体都成立，不要求夹爪左右对称。

**为什么最后要乘 4？** 可以把单位四元数想成四维空间里两个等长的向量。选好符号后，它们之间的夹角只有实际旋转角 $\theta$ 的一半。两个向量的和指向夹角的中线，又把这个夹角平分了一次。

因此差向量的长度 `diff` 是 $2\sin(\theta/4)$，和向量的长度 `total` 是 $2\cos(\theta/4)$。用 `atan2(diff, total)` 读出的是四分之一角。第二帧在这一步得到 7.5°，乘 4 就还原成 30°。这种算法也避免了在小角度时对接近 1 的点积求 acos。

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
# 先检查每帧的分数，再求平均，最后才反传。
expected = 137.5 * (math.pi / 180) ** 2
torch.testing.assert_close(terms, pred.new_tensor([0., expected]))
loss = terms.mean()
torch.testing.assert_close(loss, pred.new_tensor(expected / 2))
loss.backward()
torch.testing.assert_close(pred.grad[0], torch.zeros_like(pred[0]))
assert torch.isfinite(pred.grad).all() and pred.grad[1, 3] > 0
torch.testing.assert_close(
    pred.grad[1], pred.new_tensor([-0.022586, 0., 0., 0.084293]),
    rtol=0, atol=5e-7,
)
```

**怎样读反传结果？** 第一行已经对齐，四个梯度都是零。第二行的梯度约为 `[-0.022586, 0, 0, 0.084293]`。梯度下降会减去梯度，所以第一项 w 增大，最后一项 z 减小。对这个绕 z 轴正向旋转的例子，两处变化都会让预测角向 0° 靠近。

如果算出的损失是 0.041885，先检查有没有把两帧相加后忘了除以 2。如果算出 68.75，检查是否直接用度数算了平均损失。如果只把标签整体变号就改变了结果，回头检查四元数的符号选择。

半精度输出先升到 float32，以免接近零的阈值在 float16 中舍入成零。本例拒绝模长低于 $10^{-8}$ 的输入。若遮挡帧用零四元数或 NaN 补齐，应在调用 rotation_angles **之前**按有效帧索引选出预测和标签，再对有效帧的损失取均值。

对恰好相差半圈的输入，两个四元数符号分支距离相同；代码在点积等于零时保留标签的原符号，得到的单侧更新方向取决于这个选择。

## 同一帧图像还可以监督哪些量

一帧抓取图像可以有几种标签：开度是多少、开度测量有多可靠、物体属于哪一类、物体框在哪里。同一次前向传播可以输出这几项，每个输出所需的信息不同。

**带不确定性的开度**。若模型同时输出均值 $\mu$ 和方差 $v>0$，高斯负对数似然去掉常数后为 $(\log v+(y-\mu)^2/v)/2$。固定残差为 2，预测方差为 1 时损失为 2；改为 4 时损失约为 1.193。继续增大方差，$\log v$ 项会逐渐抬高代价。

这个例子说明遮挡样本可以有较宽的预测分布；判断方差是否可信，还要在留出数据上检查预测区间的覆盖率。[PyTorch GaussianNLLLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.GaussianNLLLoss.html)

**物体类别**。互斥类别用交叉熵时，单个硬标签的损失为 $-\log p_t$，其中 $p_t$ 是模型赋给真实类别的概率。PyTorch 的 CrossEntropyLoss 接收原始 logits，内部完成归一化。若密集检测中已经分对的背景框占多数，Focal Loss 再乘 $(1-p_t)^\gamma$。

省略类别权重、取 $\gamma=2$，当 $p_t=0.9$ 时，交叉熵约 0.105，调制后约 0.00105；当 $p_t=0.1$ 时，对应值约 2.303 和 1.865。困难样本保留了较多权重，错误标签也可能因此持续影响训练。[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [Lin 等人的 Focal Loss 论文](https://arxiv.org/abs/1708.02002)

**物体框的位置**。两个单位正方形纵向对齐，横向边缘相距 1。此时交集为零，预测框向目标移动半个单位后仍无交集，两次 IoU 损失都是 1。GIoU 还计算最小轴对齐外接框中未被两框覆盖的面积占比：移动前为 $1/3$，移动后为 $0.5/2.5$。

因此 $1-\mathrm{GIoU}$ 从 $4/3$ 降至 1.2，能区分这两次定位。这个选择与姿态一样，先取决于任务中怎样的变化算作改善。[GIoU 作者的几何演示](https://giou.stanford.edu/)

同样是检测头，训练目标也有版本差别。Fast R-CNN 对前景候选框的四个参数分别计算 Smooth L1。本站分析的 Ultralytics 8.4.202 中，YOLO11 的检测框同时使用 CIoU 与边距分布回归。读训练日志时，先确认模型版本和监督的是哪种坐标。[Fast R-CNN 论文第 2.3 节](https://arxiv.org/pdf/1504.08083) · [YOLO 框损失的源码与算例](../ultralytics/#loss)

## 同一组读数从米改成毫米，Huber 阈值也要改吗？ {#worked-case}

设残差为 0.02 m，Huber 阈值为 0.01 m，样本落在线性段。改用毫米后，残差为 20 mm，等价阈值应为 10 mm。若沿用数值 0.01，转折点就被缩到了原物理尺度的千分之一。

按二次段取半平方的标准 Huber 定义，前一种写法损失为 0.00015 m²，换算后是 150 mm²。两者对应同一误差。若还要与角度损失相加，记得同步调整权重，否则长度项在总目标里的比重会改变。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 同轴读数从 179° 到 −179°，最短角是多少？</summary>

两个方向各距 180° 的分支边界 1°，最短角是 2°。换成弧度约为 0.03491。先求相对旋转，再把角度与损失阈值换到同一单位。

[回看相对旋转和最短角](#自由旋转的最短角)

</details>

<details class="blog-question">
<summary>2. 预测与标签的四元数恰好互为相反数，角误差是多少？</summary>

单位四元数 q 与 −q 表示同一旋转，角误差为零。交换两根夹指通常还包含一次真实旋转，只有在任务也承认这种对称性时才能视作等效。

[回看相对旋转和最短角](#自由旋转的最短角)

</details>

<details class="blog-question">
<summary>3. 只把第五次开度读数从 18 mm 改到 180 mm，哪种预测保持在 1 mm？</summary>

阈值为 2 mm 的 Huber 拟合保持在 1 mm。在这个预测点，第五个残差的绝对值从 17 mm 增到 179 mm，两次都超过阈值且符号相同。它对梯度的贡献因此相同，损失值仍会增加。

[回看改变一个离群读数](#opening-outlier)

</details>

<details class="blog-question">
<summary>4. 同一个像素点的横纵偏差为 3 和 4，阈值为 2，日志里的 8 与 10 怎样核对？</summary>

把两轴作为一个向量时，长度为 5，Huber 损失是 `2 × (5 − 1) = 8`。逐轴处理则得到 `2 × (3 − 1) + 2 × (4 − 1) = 10`。接下来再核对整批样本是求和还是取均值。

[回看二维残差的分组](#residual-groups)

</details>

**动手验收** 在交互示例里改变角度、对称性与阈值，记录最短角、损失和导数。用同一个二维像素残差复算整点与逐轴损失，再从训练日志核对单位、分组和归约方式。
