---
title: "Muon 优化器详解：原理、实现与关键细节"
date: 2026-11-03
lastmod: 2026-12-15
draft: false
tags: ["Muon", "Machine Learning", "Deep Learning", "Regularization", "Paper Notes"]
categories: ["人工智能"]
authors: ["chase"]
summary: "从谱范数约束推导 Muon 的矩阵更新，手算一步 Newton–Schulz 迭代，再用 PyTorch 示例检查参数分组、梯度累积和断点恢复。"
description: "从谱范数约束推导 Muon 的矩阵更新，手算一步 Newton–Schulz 迭代，再用 PyTorch 示例检查参数分组、梯度累积和断点恢复。"
contentLanguage: "zh-CN"
math: true
toc: true
imageZoom: true
images: ["assets/muon-update-flow.png"]
reading_prerequisites: "梯度下降与奇异值分解。矩阵示例用 NumPy，训练用 PyTorch。"
reading_focus: "固定梯度矩阵，逐步核对动量、极分解方向和实际参数变化量。"
related_posts:
  - "/posts/ai/muon-learning-rate-batch-size"
  - "/posts/ai/transformer-attention"
  - "/posts/ai/foundations-modern-ai"
---

**Muon 正交化的是更新方向，权重本身仍是自由矩阵。** 要看清这一区别，可以跟踪三个量。梯度先进入动量，谱变换再改变更新矩阵的奇异值，最后由步长和权重衰减共同决定权重怎样变化。

<!-- reading-guide -->

为什么要保留矩阵的形状？同一个输入方向可能同时影响多个输出。谱变换利用了这种行列之间的联系，逐个查看参数的缩放倍数很难看出它的作用。

本文围绕 Keller Jordan 的[原始博客][jordan]、苏剑林的[上手指南][guide]与[Muon 续集][su-moonlight]、[Moonlight 技术报告][moonlight]及 [QK-Clip 文章][qk-blog]展开。重点是推导、数值实现和超参数含义；学习率与 Batch Size 的关系另见[第二篇](../muon-learning-rate-batch-size/)。

| 想弄清的问题 | 阅读入口 |
| --- | --- |
| 为什么不是直接沿负梯度更新 | [谱范数下的最速下降](#geometry) |
| SVD 与实际代码有什么区别 | [Newton–Schulz 迭代](#newton-schulz) |
| 同名 Muon 为什么需要不同学习率 | [四种缩放约定](#scaling) |
| 0.2 与 Weight Decay 从哪里来 | [Moonlight 的改动](#moonlight) |
| 怎么分配参数和检查一次更新 | [参数分组与运行示例](#implementation) |
| 想直接运行一个完整小模型 | [Muon 与 AdamW 联合训练](#toy-training)、[完整下载包](#examples) |
| 想记录梯度并估计噪声尺度 | [固定参数位置的采集例子](../muon-learning-rate-batch-size/#noise-capture) |
| QK-Clip 究竟裁剪什么 | [注意力分数与权重缩放](#qk-clip) |
{.table-readable}

初读时，先用第 1～3 节回答“同一个动量矩阵如何变成更新方向”，再用第 4～5 节把方向换成实际步幅，最后读第 6 节的状态与训练例子。第 7 节的 QK-Clip 是注意力训练中的额外反馈机制，理解 Muon 核心更新时可以稍后再读。这样能把方向、尺度和训练接线分别核对。

<figure class="article-figure" id="fig-muon-update-flow">
  {{< post-image src="assets/muon-update-flow.png" alt="Muon 更新流程：正确聚合梯度后形成动量，归一化并做 Newton–Schulz 变换，再按尺寸约定缩放和施加学习率；旧权重经过独立衰减，与更新量合成新权重，其他参数使用独立 AdamW 分组" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text"><strong>方向、幅度与衰减分别处理。</strong>图示省略具体动量约定和尺寸系数；聚合发生在非线性矩阵变换之前，权重衰减不经过正交化。</span></figcaption>
</figure>

## 1. 从普通梯度下降走向矩阵更新 {#update}

设线性映射为 $y=Wx$，权重按 PyTorch Linear 的方式存储；下文也用 $m=d_{\rm out}$、$n=d_{\rm in}$ 简写矩阵形状：

$$
W\in\mathbb R^{d_{\rm out}\times d_{\rm in}},
\qquad G_t=\nabla_W L_t.
$$

用一种常见的非归一化动量记法，Muon 可以写成：

$$
\begin{aligned}
M_t&=\beta M_{t-1}+G_t,\\
H_t&=M_t\quad\text{或}\quad G_t+\beta M_t,\\
O_t&\approx\operatorname{polar}(H_t),\\
W_t&=(1-\eta_t\lambda)W_{t-1}-\eta_t s(W)O_t.
\end{aligned}
$$

沿着这四行读：$G_t$ 是当前梯度，$M_t$ 是保留历史的缓冲，$H_t$ 才是真正送入谱变换的矩阵，$O_t$ 是变换后的方向。$\beta$ 控制动量记忆，$\eta_t$ 是学习率，$\lambda$ 是衰减系数，$s(W)$ 是后文讨论的尺寸缩放。

第二行分别对应普通动量与一种 Nesterov 形式。最后一行把两种变化相加：旧权重先独立收缩，再减去梯度更新。不能先把 $\lambda W$ 加入梯度、一起送入极分解；非线性变换会同时改写这项惩罚。

有些实现改用指数移动平均（EMA）：$M_t=\beta M_{t-1}+(1-\beta)G_t$。从零状态开始、固定 $\beta$ 时，两种动量只差固定的正比例；若 Nesterov 也一致换算，理想极分解会消去这个比例。固定 $\varepsilon$、有限精度和动态变更动量时，仍应逐行核对实现，而不是仅对照变量名。

## 2. 为什么是谱范数下的最速下降 {#geometry}

### 2.1 先说清楚用什么约束变化

先固定当前权重和梯度 $G$，只研究一次小更新 $D$；暂不加入动量和权重衰减。损失的一阶变化是 Frobenius 内积：

$$
L(W+D)-L(W)\approx\langle G,D\rangle
=\operatorname{tr}(G^\top D).
$$

内积是对应元素乘积的总和；为负表示一阶下降。“最快”还需要指定更新预算。这里会用到三种矩阵范数：Frobenius 范数 $\|D\|_F$ 是所有元素平方和的平方根，也等于奇异值的平方和开方；谱范数 $\|D\|_2$ 是最大奇异值；核范数 $\|G\|_*$ 是奇异值之和。

若规定 $\|D\|_F\le\eta$，整个矩阵共用一份平方和预算，最优方向是归一化的负梯度。若规定 $\|D\|_2\le\eta$，约束的则是任意单位输入最多被这个更新放大多少：

$$
\|Dx\|_2\le\|D\|_2\|x\|_2.
$$

因此考虑：

$$
\min_{\|D\|_2\le\eta}\langle G,D\rangle.
$$

设 $G$ 的秩为 $r>0$，只保留正奇异值的紧致 SVD 为 $G=U_r\Sigma_rV_r^\top$：$U_r$ 有 $r$ 个单位正交列，形状为 $m\times r$；$V_r$ 形状为 $n\times r$。第 $i$ 对列向量 $u_i,v_i$ 表示一个输出／输入方向，$\sigma_i>0$ 是该方向的梯度强度。

将内积按这些方向拆开，就能直接看出下界：

$$
\begin{aligned}
\langle G,D\rangle
&=\sum_{i=1}^{r}\sigma_i u_i^\top Dv_i,\\
u_i^\top Dv_i&\ge-\|Dv_i\|_2\ge-\eta.
\end{aligned}
$$

因此，每个方向的贡献都不小于 $-\eta\sigma_i$。用谱范数与核范数的对偶关系，可以把同一结论简写为：

$$
\langle G,D\rangle\ge-\|G\|_*\|D\|_2
\ge-\eta\sum_{i=1}^r\sigma_i.
$$

选择 $D=-\eta U_rV_r^\top$ 时，$Dv_i=-\eta u_i$，所有正奇异方向同时达到下界；其最大奇异值又恰好为 $\eta$，所以没有超预算。这就是理想 Muon 使用的矩形极分解方向，也常写成 $\operatorname{msign}(G)$。[几何解释][su-moonlight]

这个最优性只针对当前损失的一阶近似。第 1 节用动量代替 $G$，还引入了历史平滑；真实损失的曲率则留给学习率处理。

可以用一个对角矩阵直观看出区别。若两个奇异方向的梯度强度是 10 和 1，则：

$$
\begin{aligned}
G&=\operatorname{diag}(10,1),\\
D_F&=-\frac{\eta}{\sqrt{101}}\operatorname{diag}(10,1),\\
D_2&=-\eta\operatorname{diag}(1,1).
\end{aligned}
$$

$D_F$ 满足 Frobenius 预算，保留了 10:1 的强弱比例；$D_2$ 满足谱范数预算，让两个非零奇异方向使用同样的幅度。两者使用的约束不同，不能只看同一个 $\eta$ 就比较谁的总位移更小。Muon 对弱方向的相对放大，也正是它可能同时放大噪声方向的原因。

### 2.2 零奇异值和矩形矩阵

极分解把每个**非零**奇异值改成 1，保留对应的左右奇异方向；它不等于逐元素取符号。

例如，下面的矩阵所有元素都为正，但它的两个奇异方向分别是坐标的和与差：

$$
\begin{aligned}
G&=\begin{pmatrix}5.5&4.5\\4.5&5.5\end{pmatrix},\\
\operatorname{sign}_{\rm element}(G)
&=\begin{pmatrix}1&1\\1&1\end{pmatrix},\\
\operatorname{polar}(G)&=I_2.
\end{aligned}
$$

先沿 $(1,1)$ 和 $(1,-1)$ 两个方向分别乘一次 $G$，就会得到 10 倍与 1 倍的结果；归一化这两个向量后，它们就是本例的奇异方向。极分解保留方向、把两个倍数都改成 1，因而得到 $I_2$。逐元素取符号却将两列改得完全相同，变成秩一；它丢掉了“两个坐标反向变化”这条方向。

若 $G$ 严格秩亏，零方向保持为零。直接对完整 SVD 的全部列相乘，可能把任意补出的零空间也变成更新，因而要使用紧致的非零部分，或正确解释广义逆。

当 $m\ge n$ 且矩阵满列秩时，极因子 $O$ 满足 $O^\top O=I_n$；满行秩时对应 $OO^\top=I_m$。一般矩形矩阵不能同时满足两式，也不能被称为方形正交矩阵。秩亏时得到的是部分等距映射，最优解在零空间上还可能不唯一。

### 2.3 与 SGD、AdamW、Shampoo 的关系

| 方法 | 更新如何处理梯度 | 理解时要保留的区别 |
| --- | --- | --- |
| SGD / Momentum | 直接使用梯度或动量 | 大小与坐标方向共同影响更新 |
| AdamW | 使用逐坐标一、二阶矩 | 自适应统计沿参数坐标建立 |
| Muon | 对矩阵动量做谱变换 | 同时利用行、列之间的结构 |
| Shampoo | 累积矩阵预条件统计 | 与瞬时矩阵归一化有联系，但状态、计算与历史依赖不同 |
{.table-readable}

在精确极分解下，旋转参数的行、列正交基会相应旋转更新方向；逐坐标缩放通常不具有这种不变性。这说明两类方法使用了不同几何结构，不构成“矩阵方法总是更好”的排序。[原始博客中的相关方法讨论][jordan]

<details>
<summary>Muon 与 Shampoo 的瞬时矩阵关系是什么？</summary>

先取满秩方阵 $G=U\Sigma V^\top$。若只用当前梯度构造左右矩阵，并暂时移除阻尼项，双侧四次方根预条件化满足：

$$
\begin{aligned}
P(G)&=(GG^\top)^{-1/4}\,G\,(G^\top G)^{-1/4}\\
&=U\Sigma^{-1/2}\Sigma\Sigma^{-1/2}V^\top\\
&=UV^\top.
\end{aligned}
$$

两个半次逆幂刚好抵消中间的奇异值，于是得到极因子。矩形或秩亏时，可以只在非零谱上取逆幂，零谱分量设为零；对应的是前文的规范部分等距映射。[Jordan 的推导][jordan]

这个恒等式解释了两类矩阵方法的联系。通常的 [Shampoo][shampoo] 保留跨步累积的左右预条件矩阵；加入历史和阻尼后，当前梯度的奇异值不会再按上式逐项抵消。Muon 则先形成动量，再计算有限步谱变换。比较两者时，要同时保留历史统计、动量位置与数值近似的定义。

例如，当前梯度为 $\operatorname{diag}(2,1)$，过去还出现过一次 $\operatorname{diag}(0,3)$。忽略阻尼，左右累积矩阵都为 $\operatorname{diag}(4,10)$，预条件化后的当前方向是 $\operatorname{diag}(1,1/\sqrt{10})$。过去第二方向的强梯度仍在影响本次幅度；当前梯度自己的极因子则为 $I_2$。

</details>

## 3. 实际计算的是有限步 Newton–Schulz {#newton-schulz}

### 3.1 从矩阵多项式变成标量谱映射

反复做 SVD 的代价较高。Muon 使用以矩阵乘法为主的 Newton–Schulz（NS）多项式迭代。先按 Frobenius 范数归一化，再做：

$$
\begin{aligned}
X_0&=H/(\|H\|_F+\varepsilon),\\
A_k&=X_kX_k^\top,\\
X_{k+1}&=aX_k+(bA_k+cA_k^2)X_k.
\end{aligned}
$$

$H$ 是第 1 节的动量或 Nesterov 混合输入，$k$ 只数本次更新内部的多项式轮次。因为 $\|H\|_2\le\|H\|_F$，初始奇异值均不超过 1。这里先取 $H\ne0$、$\varepsilon=0$ 理解代数；全零分支与数值分母在第 3.3 节处理。

写 $X_k=U\operatorname{diag}(x_{k,i})V^\top$。由于 $U^\top U=I$，先算 Gram 矩阵再乘回 $X_k$，只会增加奇异值的幂次：

$$
\begin{aligned}
A_kX_k&=U\operatorname{diag}(x_{k,i}^3)V^\top,\\
A_k^2X_k&=U\operatorname{diag}(x_{k,i}^5)V^\top.
\end{aligned}
$$

三项共享同一组 $U,V$，因而每个非负奇异值独立遵循：

$$
x_{k+1}=f(x_k),
\qquad f(x)=ax+bx^3+cx^5.
$$

原始博客采用的快速系数是：

$$
(a,b,c)=(3.4445,-4.7750,2.0315).
$$

固定输入以后，计算顺序就是：先用 $\|H\|_F$ 归一化一次，再将每个归一化奇异值依次代入 $f$ 五次，最后乘回原来的左右奇异向量。**不是每轮重新归一化，也不是把标量输出再归一化成 1。** 例如上一节的 $\operatorname{diag}(10,1)$，两个标量起点分别为 $10/\sqrt{101}$、$1/\sqrt{101}$。

这组系数追求较小奇异值快速增长，容忍输出在 1 附近摆动；$f(1)=0.701$ 就说明 1 不是它的固定点。[图 2](#fig-muon-spectral-response) 因此比较实际一步／五步响应与精确极分解，而非将二者视为同一计算。[系数设计与五步选择][jordan]

<figure class="article-figure" id="fig-muon-spectral-response">
  {{< post-image src="assets/spectral-response.png" alt="同一快速 Newton–Schulz 标量多项式的一步与五步响应，和精确极分解的单位奇异值响应比较；零输入保持零，有限步输出围绕一变化" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text"><strong>有限步迭代保留了幅度误差。</strong>横轴是归一化后的奇异值，曲线由给定系数直接计算；它们不是训练损失或硬件精度测量。</span></figcaption>
</figure>

### 3.2 为什么会先转置再转回来

$X$ 为 $m\times n$ 时，$XX^\top$ 是 $m\times m$。若 $m>n$，可临时转置，使迭代在较小的 Gram 矩阵上进行，最后转回原形状。

这个转置只改变计算方式，不应改变参数的输入、输出维度含义。尤其不能在临时转置后，直接拿工作数组的形状去计算非对称的学习率缩放。

### 3.3 正比例不变性有条件

理想极分解满足 $\operatorname{polar}(cH)=\operatorname{polar}(H)$，其中 $c>0$。若采用精确范数、$\varepsilon=0$ 且单独处理零矩阵，**归一化之后的有限步 NS 也具有正比例不变性**。有限步改变的是各奇异值的响应，不是这项尺度性质；固定 $\varepsilon$、BF16 舍入和下溢才会进一步破坏它。

消去整体幅度并不等于识别信号：很弱的非零方向仍可能被相对放大，是否有益要看它承载什么。

实际实现还存在两种常见的分母约定：

| 归一化分母 | 非零输入的初始 Frobenius 范数 | 接近零时的行为 |
| --- | --- | --- |
| $\|H\|_F+\varepsilon$ | 范数与“范数加 ε”的比值 | 始终小于 1 |
| $\max(\|H\|_F,\varepsilon)$ | 范数与截断分母的比值 | 范数达到 ε 后等于 1 |
{.table-readable}

本文前面的公式使用第一种写法；后文实际运行的 [PyTorch 2.14.1 源码][torch-muon-source]使用第二种。当输入范数恰好等于 $\varepsilon$ 时，两种初始范数分别为 0.5 和 1，五步输出也可能不同。比较实现前，应把归一化方式与系数、精度一起记录。

此外，裁剪当前梯度并不等于同时缩放全部历史动量，不能据此断言“梯度裁剪对 Muon 永远没有作用”。

### 3.4 快在哪里，额外成本又在哪里？ {#cost}

为估计算术量，把矩阵两边尺寸按大小记为 $p\ge q$。使用较小的 Gram 矩阵时，一步 NS 的主要矩阵乘法约需要：

$$
4pq^2+2q^3
$$

次浮点运算，$T$ 步就乘 $T$。固定五步时，它与常规稠密 SVD 同为 $O(pq^2)$；两边尺寸同比扩大时才表现为三次量级。实际优势来自固定数量的矩阵乘法、低精度执行和硬件上的高效内核，不能只用“复杂度更低”概括。[原博客的运行成本分析][jordan]

若该线性层在一次全局更新中处理了 $N_{\rm vec}$ 个输入向量，前向与反向的主要矩阵乘法约为 $6pqN_{\rm vec}$。因此 NS 相对于这部分计算的额外比例约为：

$$
\frac{T(4pq^2+2q^3)}{6pqN_{\rm vec}}
\le\frac{Tq}{N_{\rm vec}}.
$$

大 Batch 能摊薄这项与输入数量无关的更新成本，小 Batch 时它可能很明显。这里的输入向量数是算术计数；长序列中的 token 可以增加算术工作，却未必增加同样多的独立梯度信息。分布式通信、内核启动、矩阵分块与实际精度也会改变耗时，FLOPs 比例不能直接当作 wall-clock 比例。

长期优化器状态方面，普通 Muon 为所选矩阵保留一份动量；AdamW 通常保留一、二阶矩两份状态。但 NS 还要临时保存更新矩阵和 Gram 矩阵，峰值显存不由长期状态数量单独决定。判断吞吐与内存收益时，应记录整个训练步骤；[第二篇的预算例子](../muon-learning-rate-batch-size/#local-budget)进一步解释了固定开销与 Batch 的关系。

## 4. 四种缩放约定决定学习率的数值 {#scaling}

### 4.1 相同名字可以对应不同更新幅度 {data-short-id="section-4-1"}

沿用 $W\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$，把更新写成 $-\eta s(W)O$。苏剑林的指南整理了四种常见约定：[四种版本][guide]

| 约定 | 尺寸因子 $s(W)$ | 尺寸含义 |
| --- | --- | --- |
| 朴素版 | $1$ | 不做额外尺寸缩放 |
| Jordan 约定 | $\sqrt{\max(1,d_{\rm out}/d_{\rm in})}$ | 输出维度小于输入维度时不继续缩小 |
| 指南中的 μP 形式 | $\sqrt{d_{\rm out}/d_{\rm in}}$ | 保留输入、输出维度的非对称性 |
| Moonlight 约定 | $0.2\sqrt{\max(d_{\rm out},d_{\rm in})}$ | 以更新均方根（RMS）对齐为出发点 |
{.table-readable}

这里的“μP 形式”指表中的尺寸因子，不代表仅改变这一个系数，就自动完成了整套 maximal update parametrization；初始化、其他参数组及模型参数化仍需一起定义。

<details>
<summary>为什么会出现输出维度除以输入维度的平方根？</summary>

向量 RMS 是 Euclidean 范数除以元素数量的平方根。因此对固定输入和一次更新 $D$：

$$
\begin{aligned}
\|Dx\|_{\rm RMS}
&\le\sqrt{\frac{d_{\rm in}}{d_{\rm out}}}
\|D\|_2\|x\|_{\rm RMS}.
\end{aligned}
$$

若希望输入 RMS 不超过 1 时，线性层输出的变化不超过 $\eta$，可以约束右侧的算子范数。前面的最速下降方向于是变成：

$$
D=-\eta\sqrt{\frac{d_{\rm out}}{d_{\rm in}}}
\operatorname{polar}(G).
$$

这解释了表中非对称因子的来源：它与输入、输出的 RMS 单位有关；Moonlight 讨论的则是**更新矩阵元素**的 RMS。二者度量的对象不同。完整推导见 Jeremy Bernstein 的 [Deriving Muon][deriving-muon]。

</details>

### 4.2 形状不能脱离线性层的存储方式 {data-short-id="section-4-2"}

PyTorch Linear 执行 $xW^\top$，所以 `W.shape == (d_out, d_in)`；若手写 `x @ W`，则通常存储为 `(d_in, d_out)`。同一个 `shape[0] / shape[1]` 在两种写法中代表相反比例。

例如，输入 1024、输出 4096 时，Jordan 与表中 μP 因子都是 2，Moonlight 因子是 12.8。输入、输出反过来时，前两个分别为 1 和 0.5，Moonlight 仍为 12.8。方阵测试无法暴露把维度写反的问题。

12.8 是乘在整个极因子上的系数，不表示每个参数都移动 $12.8\eta$。极因子的元素 RMS 本身随矩阵形状和秩变化；第 5.2 节将这两部分合起来，才得到 Moonlight 希望对齐的更新 RMS。

<figure class="article-figure" id="fig-muon-shape-scaling">
  {{< post-image src="assets/shape-scaling.png" alt="四种尺寸约定在扩张矩阵、方阵和压缩矩阵上的缩放因子，以及精确满秩极因子的更新 RMS；Moonlight 的 RMS 为零点二，非对称约定随输入输出维度变化" >}}
  <figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text"><strong>先统一约定，再比较学习率。</strong>数值由矩阵尺寸与精确满秩极因子计算，尚未乘外层学习率；有限步 NS 的实际 RMS 可以偏离这些值。</span></figcaption>
</figure>

### 4.3 学习率和衰减要一起换算

如果两种实现使用同一个 $O$，希望它们有相同的更新与收缩，应满足：

$$
\eta_A s_A=\eta_B s_B,
\qquad \eta_A\lambda_A=\eta_B\lambda_B.
$$

所以：

$$
\eta_B=\eta_A\frac{s_A}{s_B},
\qquad
\lambda_B=\lambda_A\frac{s_B}{s_A}.
$$

从 Moonlight 约定换成方阵上的朴素约定，若 $d=4096$，学习率需乘 $0.2\sqrt{4096}=12.8$，衰减系数除以 12.8，才保持这两个乘积不变。指南中“约放大十倍”的经验应放在这个尺寸与版本背景下理解，不能成为所有 Muon 配置的固定规则。

当各层形状不同，$s_A/s_B$ 也可能不同。单个全局学习率只能近似换算；在数学上精确对应，需要按矩阵分组，或在更新内部应用尺寸因子。

## 5. Moonlight 的两个关键补充 {#moonlight}

### 5.1 为什么要有解耦权重衰减

令 $U_t=s(W)O_t$ 表示已经乘过尺寸因子、尚未乘学习率的更新。对 $W_t=(1-\eta_t\lambda)W_{t-1}-\eta_t U_t$，假设 $0\le\eta_t\lambda\le1$、$\lambda>0$，且每步 $\|U_t\|_2\le C$。先用三角不等式：

$$
\|W_t\|_2\le
(1-\eta_t\lambda)\|W_{t-1}\|_2+\eta_t C.
$$

右侧是 $\|W_{t-1}\|_2$ 与 $C/\lambda$ 的凸组合，所以：

$$
\|W_t\|_2\le
\max\left(\|W_{t-1}\|_2,\frac C\lambda\right).
$$

反复使用这一界，权重范数就不会超过初始范数与 $C/\lambda$ 中的较大者。理想无尺寸缩放极因子可取 $C=1$；尺寸因子和有限步响应改变 $C$，因此这个界不是每个注意力头的 logit 硬阈值。[权重衰减分析][su-moonlight]

### 5.2 为什么出现 0.2

若极因子秩为 $r$，则：

$$
\|O\|_F^2=r,
\qquad \operatorname{RMS}(O)
=\sqrt{\frac r{d_{\rm out}d_{\rm in}}}.
$$

乘尺寸因子时，RMS 也乘同一个正数。令 $m=d_{\rm out},n=d_{\rm in}$，Moonlight 因子与极因子的 RMS 相乘后为：

$$
0.2\sqrt{\max(m,n)}\sqrt{\frac r{mn}}
=0.2\sqrt{\frac r{\min(m,n)}}.
$$

满秩时 $r=\min(m,n)$，右侧才化成 0.2；再乘外层学习率，梯度项更新 RMS 就是 $0.2\eta$。Moonlight 据其 AdamW 更新统计选择这一迁移量级。[技术报告第 2.2 节与附录 A][moonlight]

同一式子也说明严格秩亏时 RMS 会变小。有限步 NS 的系数又不全为 1，需要用实际输出系数的平方和代替 $r$。因此，按形状乘因子与“每次测量实际 RMS、再强制归一化到 0.2”是两种不同操作；0.2 也不是所有 AdamW 训练的恒等式。

<details>
<summary>0.2 与 Adam 的动量降噪有什么联系？</summary>

把一维梯度写成均值为 $\mu$、方差为 $\sigma^2$ 的 iid 序列。Adam 的归一化更新为 $u=m/\sqrt v$。在稳态、忽略偏差修正与 $\varepsilon$，再用 $v$ 的均值近似随机分母时：

$$
\begin{aligned}
\mathbb E[u^2]
&\approx\frac{\mu^2+c\sigma^2}{\mu^2+\sigma^2},\\
c&=\frac{1-\beta_1}{1+\beta_1}.
\end{aligned}
$$

噪声占主导时，取 $\beta_1=0.9$ 得到约 0.2294 的 RMS 量级；信号占主导时，近似值可以趋于 1。这为常见的 0.2 量级提供了一种解释，而没有把它变成普遍常数。

式子没有出现 $\beta_2$，是因为把随机分母替换成了其均值，不能据此证明 $\beta_2$ 对真实 Adam 没有影响。跨步相关、均值漂移与不可忽略的 $\varepsilon$ 也会改变结果。推导与模拟见苏剑林的[Adam Update RMS 分析][adam-rms]。

</details>

### 5.3 报告证明了什么

Moonlight 技术报告把权重衰减与尺寸缩放结合，并实现分布式矩阵更新。在其 compute-optimal 对照中，报告用约 52% 的训练 FLOPs 达到对应性能；这描述的是该实验的计算效率，不是每个优化器步骤都快一倍。[Moonlight 技术报告][moonlight]

同一报告还比较了不同预训练和微调优化器的组合，显示切换优化器并不总带来优势。更新 RMS 对齐提供调参起点，不能消除初始化、谱结构、数据和任务目标的影响。

## 6. 从参数分组到完整训练 {#implementation}

### 6.1 不能只写 `p.ndim == 2`

原始博客主要把 Muon 分配给内部稠密线性层。Embedding、最终输出头、bias 与归一化参数保留在 AdamW 组中。卷积核可以在明确等效线性映射后展平，但展平方式也定义了被优化的矩阵结构。[参数分配建议][jordan]、[指南][guide]

因此，应按模块语义生成参数组，并核对每个参数恰好出现一次。共享或 tied 参数不能因为有两个名称就被更新两次；同一个矩阵怎样拆块，也属于优化器定义的一部分。

### 6.2 PyTorch 接口示例

下面使用 PyTorch 2.14 的接口，只检查合成二次损失的一次更新。`match_rms_adamw` 指对应的尺寸调整约定；不要把名称理解为对每次有限步输出强制测量并归一化 RMS。[版本化接口文档][torch-muon]

```python
import torch

matrix = torch.nn.Parameter(torch.full((4, 8), 0.1))
bias = torch.nn.Parameter(torch.zeros(4))

matrix_optimizer = torch.optim.Muon(
    [matrix], lr=2e-4, weight_decay=0.1,
    adjust_lr_fn="match_rms_adamw",
)
other_optimizer = torch.optim.AdamW(
    [bias], lr=2e-4, weight_decay=0.0,
)

matrix_optimizer.zero_grad(set_to_none=True)
other_optimizer.zero_grad(set_to_none=True)
loss = matrix.square().sum() + (bias - 1).square().sum()
loss.backward()
matrix_optimizer.step()
other_optimizer.step()
```

正式训练还需保存两个优化器的状态，并协调学习率调度、AMP、梯度累积和恢复位置。对丢失梯度与显式零梯度，也应确认实现的策略：`grad is None` 常表示跳过；零梯度仍可让已有动量与权重衰减继续作用。

### 6.3 聚合完成后才做非线性变换

梯度累积与数据并行首先形成同一次全局更新的平均梯度。随后再更新动量并执行 NS。一般来说：

$$
\begin{aligned}
\bar G&=(G_1+G_2)/2,\\
\operatorname{polar}(\bar G)
&\ne\frac{\operatorname{polar}(G_1)+\operatorname{polar}(G_2)}2.
\end{aligned}
$$

张量并行把一个矩阵分成几块后，各块独立正交化通常也不等于原矩阵的 Muon。可以分布式计算整个矩阵所需的运算，或明确定义新的块优化器，但不能仅因最终都调用了 all-reduce 就认为算法相同。

### 6.4 例一：沿状态跟踪矩阵更新 {#matrix-update-example}

[矩阵参考脚本](matrix_update.py)把 EMA、Nesterov、谱变换、尺寸因子和解耦衰减分别返回，便于逐项核对。它使用 NumPy 的 Float64 运算；`polar` 模式用 SVD，`ns` 模式用五步多项式，两者是两个不同的选项。

以对角矩阵为例，设旧权重为 2、3，旧 EMA 动量为 0.4、−0.2，当前梯度为 1、2。取动量系数 0.5、学习率 0.1、衰减系数 0.2：

1. EMA 按“旧缓冲乘 0.5，再加当前梯度乘 0.5”：得到 $0.5(0.4)+0.5(1)=0.7$、$0.5(-0.2)+0.5(2)=0.9$。
2. Nesterov 再混合一次当前梯度与**新**缓冲：得到 $0.5(1)+0.5(0.7)=0.85$、$0.5(2)+0.5(0.9)=1.45$。这两个数才进入谱变换。
3. 两个对角元素均为正，精确极分解输出 $I_2$；它没有改写权重，也没有让缓冲本身变成 $I_2$。
4. 形状为 $2\times2$，Moonlight 因子 $0.2\sqrt2\approx0.28284$；乘学习率 0.1 并取下降方向，每个对角更新约为 −0.02828。
5. 衰减因子为 $1-0.1(0.2)=0.98$。旧权重先收缩成 1.96、2.94，再加梯度更新，得到约 1.93172、2.91172。

先只核对这一次精确极分解更新，不引入完整训练中的其他变量。下面会打印缓冲、变换输入与新权重三个位置：

```python
import numpy as np
from matrix_update import step

trace = step(
    np.diag([2.0, 3.0]),
    np.diag([0.4, -0.2]),
    np.diag([1.0, 2.0]),
    lr=0.1, decay=0.2, beta=0.5, transform="polar",
)
print(np.diag(trace["buffer"]))
print(np.diag(trace["transform_input"]))
print(np.diag(trace["weight"]))
```

若缓冲就与手算不同，先核对 EMA 与动量系数；缓冲相同而变换输入不同，核对 Nesterov；方向相同而权重不同，再核对尺寸因子、学习率和衰减。按中间量定位，可以避免把所有差异归为“正交化误差”。

确认后只改为 `transform="ns"`：第三步不再保证每个奇异值等于 1，最终更新也会变化。脚本的默认演示还会依次输入非零梯度、零梯度与缺失梯度：零梯度可以保留历史动量并继续衰减；缺失梯度则按这里的策略跳过该矩阵，连衰减也跳过。

这里 SVD 的数值秩通过明确的相对阈值选择。严格的数学零方向，与浮点数中一个非常小的非零奇异值，是两个不同问题；脚本不会根据数值大小判断哪个方向是真信号。

### 6.5 例二：两套优化器的训练与恢复 {#toy-training}

[完整 CPU 例子](toy_training.py)使用自动生成的回归数据，不下载模型或数据集。模型包含输入投影、一个隐藏线性层与输出头；本例只把 `hidden.weight` 交给 Muon，其余权重与 bias 交给 AdamW，并检查每个参数恰好属于一个组。

<figure class="article-figure" id="fig-muon-toy-groups">
  {{< post-image src="assets/toy-optimizer-groups.png" alt="随文回归模型的前向依次经过输入线性层、Tanh、隐藏线性层、Tanh 与输出头；只有隐藏层权重交给 Muon，所有 bias 和输入输出权重交给 AdamW，两套优化器状态与模型、采样器及位置一起保存" >}}
  <figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text"><strong>按参数角色分组，再按训练状态恢复。</strong>颜色和文字共同标明本例的分配：隐藏层也含使用 AdamW 的 bias。图中的保存项对应这个没有 AMP、调度器与随机前向算子的模型。</span></figcaption>
</figure>

关键分组代码是：

```python
muon_parameters = [model.hidden.weight]
muon_ids = {id(p) for p in muon_parameters}
adamw_parameters = [
    p for p in model.parameters() if id(p) not in muon_ids
]
```

这段分组适用于随文模型的模块命名。迁移到自己的模型时，需要重新定义哪些模块是内部稠密映射、哪些是输入或输出接口，不能把这里的名称判断直接当作通用分类器。

一次全局更新使用 32 个样本，但 microbatch 为 13，实际分成 13、13、6。每一块的平均损失乘“该块样本数除以 32”后再反向，**三次反向结束才调用一次 Muon 与一次 AdamW**。固定输出维度下，这等于正确的全局平均损失梯度。

程序默认训练 160 次更新，并在中间位置保存模型、两套优化器、采样器状态与更新位置。恢复后继续使用同一采样顺序，检查最终参数是否与连续训练一致；另一个分支只丢掉 Muon 动量，展示“模型权重恢复了”与“训练状态恢复了”的差别。

也可以真的退出一次 Python，再从保存的位置继续。`--steps` 表示累计完成的更新次数，因此第二条命令是从第 80 次继续到第 160 次：

```bash
python -B toy_training.py --save-checkpoint run.pt --steps 80
python -B toy_training.py --resume run.pt --steps 160
```

保存命令拒绝覆盖已有文件；恢复命令保留原来的 Batch 与 microbatch 配置。恢复到第 160 步时输出的参数 SHA-256，应与默认命令连续训练到第 160 步的结果比较；第 80 步检查点的指纹当然不同。这个核对限于同一环境，不承诺不同硬件或 PyTorch 版本之间逐位一致。

这个模型没有 dropout、随机数据增强、AMP 或学习率调度器。若加入这些组件，还需要恢复相应随机数、scaler 与 scheduler 状态；仅保存采样器不能覆盖它们。

```bash
python -B toy_training.py
python -B toy_training.py --batch 32 --microbatch 7
```

输出会列出参数分组、训练与留出集 MSE、最后一步的更新 RMS，以及恢复前后的参数差异。这些数值只验证小例子的接线和状态管理，不用于宣称 Muon 比 AdamW 更好。本文使用的 CPU 环境与运行方法见[数值复算](#examples)。

到这里，两个例子承担不同任务：矩阵例子检查“一步怎么算”，小模型检查“哪些参数被谁更新、训练怎样继续”。若要研究 Batch，再把同一个模型固定在初始化位置，用于[采集原始梯度并估计噪声](../muon-learning-rate-batch-size/#noise-capture)；这个采集例子不执行训练更新。先固定参数研究采样，再放开参数研究训练，才能分清噪声与训练漂移。

## 7. QK-Clip 为什么直接作用于权重 {#qk-clip}

### 7.1 监控的是 softmax 前的注意力分数

对一个无 bias 的注意力头：

$$
\begin{aligned}
Q&=XW_q^\top,\\
K&=XW_k^\top,\\
S&=QK^\top/\sqrt{d_h}.
\end{aligned}
$$

QK-Clip 监控有效 token 对、样本及必要的并行分片上的最大分数 $S_{\max}$。若 $S_{\max}>\tau>0$，定义 $\gamma=\tau/S_{\max}$，对两侧投影各乘 $\sqrt\gamma$，则在**相同输入、相同权重快照**上，整个双线性分数乘 $\gamma$。

这属于优化器更新后的参数缩放，不是对梯度做 norm clipping，也不是在每次前向中加入 QK-Norm 或 softcap。[QK-Clip 原文][qk-blog]、[Kimi K2 报告第 2.1 节][kimi]

### 7.2 为什么要逐头处理

若两个头的最大分数是 200、50，目标阈值为 100，只应处理第一个头。对全层统一缩放会把第二个头也压到 25，产生额外干预。

多头潜在注意力（Multi-head Latent Attention，MLA）还需区分头独立与共享的部分。若分数由 content 项与 rotary 项相加组成，报告采用：

$$
\begin{aligned}
W_{qc}^{h}&\leftarrow\sqrt{\gamma_h}W_{qc}^{h},\\
W_{kc}^{h}&\leftarrow\sqrt{\gamma_h}W_{kc}^{h},\\
W_{qr}^{h}&\leftarrow\gamma_h W_{qr}^{h},
\end{aligned}
$$

共享的 $W_{kr}$ 保持不变。于是 content 项的两侧缩放乘积是 $\gamma_h$，rotary 项也因 query 一侧的完整缩放而乘 $\gamma_h$。若把 rotary query 也只乘平方根，却不缩放共享 key，两部分就不会同时得到目标比例。

<figure class="article-figure" id="fig-muon-qk-clip">
  {{< post-image src="assets/qk-clip-example.png" alt="构造例比较逐层与逐头 QK 裁剪，并分解 MLA 中内容项一百二十与旋转项八十；正确缩放后合计一百，只缩放旋转 query 平方根时仍超过一百" >}}
  <figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text"><strong>共享项决定缩放该放在哪里。</strong>图中采用构造的无 bias、固定输入双线性分数；数值用于复算缩放，不是报告中的训练轨迹。</span></figcaption>
</figure>

### 7.3 数学恒等式与真实反馈时序

若先记录分数，再更新权重，旧 $S_{\max}$ 与更新后权重产生的分数未必相同。报告算法使用前向期间收集的统计来控制后续权重；这是反馈机制，不能被解释成对任意新输入、每个中间状态都存在一个无条件的硬上界。

例如，旧统计为 200，优化器更新后同一输入的未裁剪最大分数变成 400，仍按旧统计取 $\gamma=1/2$，缩放后是 200 而非 100。精确的同比例结论必须保留“测量与缩放基于同一快照”的条件。

实现时还要确认是否包含 $1/\sqrt{d_h}$、是否排除 mask 位置、如何跨分片归约，以及共享 key 的分组关系。分组查询注意力（GQA）的共享 key 也不能被多个 query 头按不同比例重复缩放。对带 bias 或额外加性分数的结构，缩放权重是否仍让整个 logit 同比变化，需要重新推导。

报告中的 $\tau=100$ 是其训练配置，不是任意架构都应使用的常数；关于更易发生 logit 增长的谱解释，也应保留为作者提出的机制假设，而不是仅由 Muon 定义就能推出的定理。

## 8. 下载、运行与实现核对 {#examples}

[完整下载包](muon-examples.zip)同时包含两篇文章的 Python 例子、依赖文件、参考输出与独立检查；解压后先看 `README.txt`。代码不下载模型或数据集。

只复算标量谱多项式、尺寸因子和 QK-Clip 数字，可以直接下载[标准库脚本](muon_math.py)：

```bash
python3 -B muon_math.py
```

若使用完整下载包，在解压目录建立独立环境。下面以 Python 3.12 为例：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-numpy.txt
.venv/bin/python -B optimizer/matrix_update.py
.venv/bin/python -B checks/test_muon_articles.py --numpy
```

运行完整训练例子时，再安装官方 CPU 版本的 PyTorch：

```bash
.venv/bin/python -m pip install -r requirements-torch.txt
.venv/bin/python -B optimizer/toy_training.py
.venv/bin/python -B checks/test_muon_training.py
```

本文用 CPython 3.12、NumPy 2.2.6 与 PyTorch 2.14.1+cpu 检查了这些命令。在 Windows 下，将 `.venv/bin/python` 换成 `.venv\Scripts\python.exe`。

数学脚本本身不要求这套 PyTorch 环境；只用标准库时，可以先运行 `checks/test_muon_articles.py`，需要 NumPy 的组会明确跳过。

可选的[绘图脚本](make_figures.py)需要 NumPy 与 Matplotlib；完整包提供 `requirements-plots.txt`。原始图表以可复算的公式与构造数据生成，不能替代模型训练对照。

核对实现时，最有用的记录包括：参数分组及共享关系、原始矩阵布局、动量递推、NS 系数和步数、归一化与 $\varepsilon$、尺寸缩放约定、衰减应用位置、全局梯度聚合方式，以及 QK-Clip 的测量时刻。

## 更新方向相同，参数真的走了一样远吗？ {#worked-case}

设两个矩阵更新在展平后分别是 (3, 4) 和 (0.3, 0.4)，方向余弦为 1，范数却分别是 5 和 0.5。若学习率都为 0.02，且暂不考虑权重衰减，实际步长分别是 0.1 和 0.01。

再假设原参数范数都是 2，相对改变量就是 5% 和 0.5%。对照优化器时，先保存缩放前的方向，再测实际参数差。这样既能检查谱方向，也能识别尺寸缩放和学习率带来的幅度差别。

## 阅读自测与验收

### 矩阵方向和有限步近似 {#review-1}

<details class="blog-question">
<summary>1. Muon 正交化的是权重还是更新方向？</summary>

Muon 对准备施加的更新矩阵做谱变换。把这个方向乘学习率、再结合衰减去更新权重。检查实现时，分别保存更新前权重、变换方向与更新后权重，避免把三者混为一项。

[回看从原始梯度到更新方向](#update)

</details>

<details class="blog-question">
<summary>2. 谱范数约束与 Frobenius 范数约束为什么产生不同方向？</summary>

两个约束使用不同的单位球。谱预算让每个非零奇异方向都能达到同一幅度。

[回看两种范数的可行集合](#21-先说清楚用什么约束变化)

</details>

<details class="blog-question">
<summary>3. 严格零奇异值是否应被补成单位更新？</summary>

不应。本文采用零空间为零的规范极因子。完整 SVD 任意补出的方向可能造成额外更新。

[回看零奇异值和矩形矩阵](#22-零奇异值和矩形矩阵)

</details>

<details class="blog-question">
<summary>4. 矩形满列秩极因子满足哪一个正交关系？</summary>

设极因子 Q 有 m 行、n 列，m 不小于 n，且列满秩。此时 `QᵀQ = Iₙ`。若 m 大于 n，反过来的 `QQᵀ` 是投影到列空间的矩阵，不能要求它等于整个 m 维空间的单位阵。

[回看零奇异值和矩形矩阵](#22-零奇异值和矩形矩阵)

</details>

<details class="blog-question">
<summary>5. 为什么五步快速 NS 不等于精确极分解？</summary>

快速多项式改变奇异值，但五步后一般没有把它们精确变成 1。

[回看有限步标量响应](#31-从矩阵多项式变成标量谱映射)

</details>

<details class="blog-question">
<summary>6. 临时转置能否改变输入、输出维度的定义？</summary>

不能。临时转置只改变计算路径，尺寸因子仍对应原始权重布局。

[回看临时转置的目的](#32-为什么会先转置再转回来)

</details>

### 学习率、衰减与均方根 {#review-7}

<details class="blog-question">
<summary>7. 四种缩放约定为何对应不同学习率数值？</summary>

实际位移取决于 $\eta s(W)$。相同数字不保证相同更新。

[回看四种形状缩放](#section-4-1)

</details>

<details class="blog-question">
<summary>8. 从 Moonlight 约定换成朴素约定时，为什么衰减也要换算？</summary>

解耦衰减每步用到 `1 − 学习率 × 衰减系数`。若新约定需要把学习率放大两倍来保持同一更新方向的实际步幅，要保持每步收缩就应把衰减系数减半。对照前还需固定原始梯度和动量。

[回看学习率和衰减的配套换算](#43-学习率和衰减要一起换算)

</details>

<details class="blog-question">
<summary>9. 0.2 是 AdamW 更新 RMS 的普遍恒等式吗？</summary>

不是。它是特定统计与配置下的对齐尺度。有均值信号时，Adam 的更新 RMS 也会改变。

[回看系数 0.2 的来历](#52-为什么出现-02)

</details>

<details class="blog-question">
<summary>10. 严格秩亏与有限步 NS 怎样影响形状 RMS 对齐？</summary>

秩决定理想极因子的 Frobenius 范数，有限步响应还会改变非零奇异值的幅度。

[回看存储形状和更新幅度](#section-4-2)

</details>

### 参数分组、梯度聚合与注意力 {#review-11}

<details class="blog-question">
<summary>11. 为什么不能仅按二维形状选择全部 Muon 参数？</summary>

词嵌入、隐藏线性层和输出投影都可能是二维参数。按模块角色选择目标，额外检查输入与输出是否共享同一份权重，确保每个可训练参数只归入一个优化器。

[回看参数角色与权重共享](#61-不能只写-pndim--2)

</details>

<details class="blog-question">
<summary>12. 梯度先聚合再正交化，与先正交化再平均是否相同？</summary>

一般不同。一维非零矩阵的正交因子就是符号。取梯度 3 和 −1，先平均得到 1，正交因子为 1。先取两个符号再平均，结果为 0。

[回看全局聚合后的非线性变换](#63-聚合完成后才做非线性变换)

</details>

<details class="blog-question">
<summary>13. QK-Clip 与梯度裁剪、QK-Norm 分别作用在哪里？</summary>

QK-Clip 在更新后缩放权重。梯度裁剪改变优化器输入，QK-Norm 改变前向中的 Q/K。

[回看 QK-Clip 的作用位置](#qk-clip)

</details>

<details class="blog-question">
<summary>14. 为什么 MLA 的 rotary query 使用完整裁剪比例？</summary>

因为共享 rotary key 保持不变，完整比例必须由 query 一侧承担。

[回看逐头裁剪的比例](#72-为什么要逐头处理)

</details>

<details class="blog-question">
<summary>15. 用旧分数裁剪新权重，能否保证任何新输入都满足阈值？</summary>

假设旧最大分数为 200、阈值为 100，按旧分数算出的缩放比例是 0.5。若更新后最大分数已经变成 400，乘完仍有 200。同比例保证依赖相同的输入和权重快照。

[回看使用历史分数的反馈时序](#73-数学恒等式与真实反馈时序)

</details>

### 计算成本与训练恢复 {#review-16}

<details class="blog-question">
<summary>16. Moonlight 报告的约两倍计算效率能否写成每步快两倍？</summary>

计算效率描述达到目标表现花掉了多少计算量。即使每一步时间相同，所需训练步数减少也能提高这项效率。每步快多少要用固定硬件和相同工作量单独计时。

[回看 Moonlight 的计算预算](#53-报告证明了什么)

</details>

<details class="blog-question">
<summary>17. 范数恰好等于 ε 时，加 ε 与 clamp 两种归一化是否相同？</summary>

输入范数正好为 ε 时，加 ε 的分母等于 2ε，归一化后的范数是 1/2。将分母下限设为 ε 时，归一化后的范数为 1。后续有限步迭代接收到的输入已经不同。

[回看归一化的尺度条件](#33-正比例不变性有条件)

</details>

<details class="blog-question">
<summary>18. 固定五步 NS 是否改变了稠密矩阵相对于 SVD 的渐近计算阶数？</summary>

不改变固定步数下的稠密渐近阶数。实际优势来自矩阵乘法、精度与硬件执行等因素。

[回看矩阵乘法和额外代价](#cost)

</details>

<details class="blog-question">
<summary>19. 动量非零时，全零梯度与缺失梯度是否会产生相同的参数变化？</summary>

零梯度是一次有效调用，已有动量可以继续衰减并推动更新。缺失梯度常走跳过分支。用相同的非零初始动量做对照，同时记录参数、动量缓冲和权重衰减是否被应用。

[回看单矩阵的动量历史](#matrix-update-example)

</details>

<details class="blog-question">
<summary>20. 为什么训练恢复还需要另一套优化器状态与采样位置？</summary>

若只有模型权重，下一步仍缺 Muon 的矩阵动量以及 AdamW 的一阶和二阶状态。还要从同一采样位置恢复数据序列。用新进程加载后，把下一批样本和一次更新结果都与连续训练比较。

[回看两套优化器的断点恢复](#toy-training)

</details>

<details class="blog-question">
<summary>21. 双侧四次方根预条件化在什么条件下等于当前梯度的极因子？</summary>

只取当前梯度构造左右矩阵、移除阻尼，并在非零谱上取逆幂时，奇异值恰好抵消。跨步累积的 Shampoo 仍保留历史。

[回看双侧预条件化的对照](#23-与-sgdadamwshampoo-的关系)

</details>

**动手验收** 给一组实际参数按角色分组，检查无遗漏、无重复。用同一矩阵复算方向、归一化和衰减，恢复训练时对照下一批样本、两套优化器状态与更新后的权重。

## 资料与继续阅读

- Keller Jordan：[Muon 原始博客][jordan]，理解快速 NS、参数分配和竞争性实验依据。
- 苏剑林：[Muon 优化器指南][guide]、[Muon 续集][su-moonlight]，核对尺寸约定、RMS 对齐与衰减。
- [Moonlight 技术报告][moonlight]，保留实验设置、计算预算和优化器组合条件。
- 苏剑林：[QK-Clip][qk-blog]；[Kimi K2 技术报告][kimi]，核对逐头与共享投影的处理。
- [Muon 的学习率与 Batch Size](../muon-learning-rate-batch-size/)，继续分析噪声、曲率、动量与预算。

[jordan]: https://kellerjordan.github.io/posts/muon/
[guide]: https://kexue.fm/archives/11416
[su-moonlight]: https://kexue.fm/archives/10739
[moonlight]: https://arxiv.org/html/2502.16982v1
[qk-blog]: https://kexue.fm/archives/11126
[kimi]: https://arxiv.org/html/2507.20534v1#S2.SS1
[torch-muon]: https://docs.pytorch.org/docs/2.14/generated/torch.optim.Muon.html
[torch-muon-source]: https://github.com/pytorch/pytorch/blob/v2.14.1/torch/optim/_muon.py
[deriving-muon]: https://jeremybernste.in/writing/deriving-muon
[adam-rms]: https://kexue.fm/archives/11267
[shampoo]: https://proceedings.mlr.press/v80/gupta18a.html
