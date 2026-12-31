---
title: "Jev 与 OneJev 详解：类型化决策、多模态推理与机器人分层执行"
date: 2026-09-29
lastmod: 2026-12-27
draft: false
tags: ["Jev", "OneJev", "VLA", "Embodied AI", "VLM", "Evaluation", "机器人"]
categories: ["人工智能"]
authors: ["chase"]
summary: "模型给出的选项概率能当作执行把握吗？用 OneJev 的文本和截图示例检查候选排序、概率校准和机器人观测时效。"
description: "模型给出的选项概率能当作执行把握吗？用 OneJev 的文本和截图示例检查候选排序、概率校准和机器人观测时效。"
contentLanguage: "zh-CN"
math: true
toc: true
imageZoom: true
images: ["assets/jev-onejev-deployment.png"]
reading_prerequisites: "VLM、反馈控制和基础概率。离线复算只需 Python 标准库。"
reading_focus: "从截图追踪到候选编号，执行前核对编号仍指向哪个对象。"
related_posts:
  - "/posts/ai/vla-evolution"
  - "/posts/ai/real-time-chunking"
  - "/posts/robotics/control/robot-filters"
---

机器人说“杯子已经放好了”，程序该继续下一步，还是再检查一次？要把视觉判断接进程序，需要事先约定问题、允许的答案和每个答案对应的操作。

<!-- reading-guide -->

**Jev 与 OneJev 把当前状态和类型化问题转换成程序可用的判断，例如候选动作、完成概率与进度等级。** TypeSafe Jev 是托管服务，OneJev 提供可本地运行的多模态权重；机器人能看见什么、允许执行什么、怎样执行，仍由整个系统共同决定。

以关抽屉为例：上层给出局部目标，感知模块报告把手与接触状态，程序列出可用技能，Jev 返回其中一个 ID。执行器检查这个选择是否仍然有效，再调用相应技能；下一轮依据实际观测继续选择或交回上层。本文将沿着这条链路，逐项说明每个模块需要什么信息、承担什么判断。

TypeSafe 部分围绕 Jev 1.13 与 Jev-Mobile 实验展开；[OneJev 部分](#onejev)选用 1.6 权重与 Flide 0.1.7，说明概率读出、本地部署和训练接口。想先动手，可以直接从 [OneJev 本地示例](#onejev-quickstart)开始，再回来看分层架构。机械臂候选与门控代码用于说明机器人集成，设置界面示例用于展示本地请求格式。

| 想解决的问题 | 建议阅读 |
| --- | --- |
| Jev 到底输出什么 | [模型与接口](#interface) |
| OneJev 怎样从模型变成可调用服务 | [概率读出](#onejev-probability-readout)、[文字调用](#onejev-quickstart)、[响应解读](#onejev-response-example)、[截图调用](#onejev-image-example) |
| OneJev 能否在本地训练和校准 | [训练目标](#onejev-training)、[数据与复现范围](#onejev-data-and-evaluation) |
| 它应放在 VLA 的哪里 | [分层架构](#architecture)、[动作粒度](#action-granularity) |
| 79% 与成本下降意味着什么 | [Jev-Mobile](#jev-mobile)、[机械臂实验](#embodied-evidence) |
| 怎样避免错误动作被直接执行 | [观测与候选](#candidate-contract)、[置信度路由](#confidence-routing) |
| 如何动手验证 | [离线门控练习](#lab)、[消融与评测](#evaluation) |

## 1. Jev 是什么：把语义判断变成可调用的类型 {#interface}

TypeSafe 将 Jev 定义为 System One 模型：输入状态与类型化问题，输出程序可以消费的结构化判断。这里的 “System One” 是产品与架构定位，重点是供程序使用的有限选择、等级和二元判断。公开入口介绍了接口和使用方式；本文没有找到足以复现其完整网络、权重与训练配方的公开材料。[官方介绍](https://docs.typesafe.ai/introduction)

因此，“轻量”应先理解为**交互接口短、决策成本较低的设计目标**，不能擅自换算成几亿参数、本地 CPU 推理或开源小模型。本节讨论的是通过服务调用的 TypeSafe Jev；后面的 [OneJev 专题](#onejev)另讲公开权重与本地部署。

早期实验所核对的版本是 `jev-1.13.0`。官方模型页明确列出纯文本输入，支持字符串、JSON 对象或文本数组；图像、音频与视频需要先由上游转换。`jev-latest` 等别名会随发布改变，复现实验应同时固定请求版本并保存响应中的实际模型 ID。模型页还区分整次请求与“状态加最长问题”的上下文预算，不能仅检查单个 `state` 字段的长度。[模型版本与输入限制](https://docs.typesafe.ai/models)

### 1.1 三种输出并不等价

| 类型 | 输入定义 | 输出含义 | 机器人中的示例问题 |
| --- | --- | --- | --- |
| Choice | 一个有限选项集合 | 选择项、各项概率与 confidence | 下一步选择重新观察、接近把手还是重规划？ |
| Score | 按顺序排列的等级描述 | 等级分布、加权分数与 confidence | 当前进展属于无进展、部分推进还是目标达成？ |
| Noul | 一个二元语义命题 | 命题为真的概率估计，没有单独的 confidence 字段 | 当前描述是否支持“物体已经抓稳”？ |
{.table-readable}

接口细节分别见 [Choice](https://docs.typesafe.ai/primitives/choice)、[Score](https://docs.typesafe.ai/primitives/score) 与 [Noul](https://docs.typesafe.ai/primitives/noul)。这三类都没有直接定义末端位姿、关节扭矩或一段运动轨迹。

例如，把 Score 的三个等级设为“没有进展”“有进展但未完成”“目标完成”，若分布是 $(0.1,0.6,0.3)$，按等级下标计算的分数是：

$$
0\times0.1+1\times0.6+2\times0.3=1.2.
$$

这个数是**等级下标的期望**，没有米或完成百分比的含义。分数相同也不表示分布相同：$(0,1,0)$ 与 $(0.5,0,0.5)$ 都得到 1，前者集中于中间等级，后者在两个端点之间不确定。

### 1.2 “结构正确”与“判断正确”是两件事

有限候选给程序提供明确的 ID 白名单，可以据此拒绝不存在的技能名，却不能保证选中的技能适合当前世界。设候选只有“向左”和“向右”，模型可以非常确信地选左；但真正需要的可能是“松开后重新抓取”。输出仍然符合类型，任务仍然失败。

还要区分**不返回自由文本解释**与**没有任何返回数据或输出 token 统计**。API 仍返回 JSON 与用量信息；不能仅因接口不返回一段文字理由，就断言网络传输、用量记录或序列化开销为零。

### 1.3 TypeSafe 的 RLCD 公开了什么 {#rlcd}

TypeSafe 把其训练方向称为 **Reinforcement Learning for Calibrated Decisions，RLCD**：希望输出既能用于决策，也能表达可用的不确定性。其公开说明强调概率校准；目前这里核对的材料没有给出足以复现训练的完整数据、奖励公式、优化器和权重。[官方训练定位](https://docs.typesafe.ai/introduction/machine-learning-primer)

读到 RLCD 时，可以确认“训练目标重视类型化判断与概率”，却不能自行补成某个 PPO／GRPO 配方，也不能把后文的 Brier score 推导当作 Jev 已公开采用的损失函数。接口表现、模型内部结构、训练目标与特定 benchmark 的结果，是四种不同层次的证据。

按当前模型页，服务不提供使用客户数据进行微调或 LoRA 适配；领域规则主要通过状态、问题要求和选项描述传入。因此，接入一个新技能库时，需要验证的是状态表达、候选语义与路由阈值，而不是假设上传若干机器人轨迹就能得到专属 Jev 权重。[领域适配方式](https://docs.typesafe.ai/models)

| 路线 | 决策规则从哪里来 | 适合检查的问题 |
| --- | --- | --- |
| 确定性规则 | 程序员明确编写条件 | 条件已能精确计算时，是否还有调用模型的必要？ |
| 固定类别分类器 | 带标签数据与分类训练 | 类别、数据分布和标签成本是否稳定？ |
| 生成模型的结构化输出 | 语言模型加受约束的输出接口 | 在同一候选与预算下，准确率、延迟和校准如何？ |
| Jev 类型化判断 | 通用决策服务，输入包含问题与选项语义 | 动态候选是否被理解，概率能否支撑本项目的路由？ |
{.table-readable}

这张表按接口与验证任务分类，不是模型优劣排名。尤其当程序已经算出“目标在左侧、右侧有障碍”，而唯一规则就是向左时，换成模型并不会自动增加系统能力。更值得测试的是需要结合语言目标、状态语义与多个可行技能的选择。

## 2. OneJev：从公开权重到本地决策服务 {#onejev}

如果希望直接查看模型、处理图像，或把推理放到自己的机器上，应该进一步看 [OmniJev/OneJev][onejev-repo]。它保留了“状态＋类型化问题 → 选项概率”的接口，同时公开了多模态模型权重和一套训练代码。理解它时，先把模型、协议和推理引擎分开。

### 2.1 OneJev、Jev、Flide 分别是什么 {#onejev-model-and-engine}

先沿[图 1](#fig-jev-onejev-deployment) 看两条输入到输出的路径，再对照下表区分名称。

<figure class="article-figure" id="fig-jev-onejev-deployment">
  {{< post-image src="assets/jev-onejev-deployment.png" alt="托管 Jev 读取文字或结构化状态，本地 OneJev 由 Flide 引擎加载并读取文字与媒体；两路返回 Noul、Choice、Score 类型化答案，再由独立程序检查与执行技能" >}}
  <figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text"><strong>两种部署，共用类型化接口。</strong>托管 Jev 与本地 OneJev 使用不同模型，Flide 负责加载 OneJev 权重；答案由程序检查后交给技能执行。</span></figcaption>
</figure>

| 名称 | 在系统中扮演什么角色 | 应怎样理解它与其他项的关系 |
| --- | --- | --- |
| TypeSafe Jev | TypeSafe 托管的决策模型与服务 | 本文早期实验固定为 Jev 1.13；<time>2026-11-02</time> 的官方模型页另列出文本模型 Jev 1.14 |
| OneJev | OmniJev 发布的开源多模态决策模型 | 基于 Qwen 微调，提供自己的权重；使用兼容的接口，不代表拥有 TypeSafe Jev 的权重或训练配方 |
| System One API | 请求与返回值的协议 | 定义 `state`、`questions`、`answers` 等字段；OneJev 还通过 `media` 传图像和视频帧 |
| Flide | 支持 OneJev 等模型的推理引擎 | 负责加载权重、共享状态计算和提供 HTTP 服务；换引擎不等于重新训练一个模型 |
| qev | OneJev 仓库中的 Python 包和命令 | 包含提示构造、答案组装与 llama.cpp 接入；包名、模型名和 API 模型别名属于不同层次 |
{.table-readable}

这些入口可以分别对照 [TypeSafe 模型页](https://docs.typesafe.ai/models)、[OneJev 仓库][onejev-repo]与 [Flide 项目][flide-repo]核对。

OneJev 1.6 提供 0.8B、4B、9B、27B 四种规模，其中前三种基于相应的 Qwen3.5，27B 基于 Qwen3.8。文字、图像和视频输入是否可用，还取决于所用检查点与后端：当前推荐的 Flide 路线支持这三类输入，仓库的 llama.cpp 路线支持文字和图像。[OneJev 仓库说明][onejev-repo]

下面的代码说明固定到 OneJev 仓库提交 [`d18d822`][onejev-repo]，部署示例选择 **OneJev1.6-0.8B** 和 **Flide 0.1.7**。[项目展示页](https://omnijev.github.io/OneJev/)仍有 OneJev 1.0 的说明，因此运行时应记录完整模型名、权重 revision 和引擎版本；只写“OneJev”或 `jev-latest`，不能确定实际用了哪一套权重。[0.8B 模型卡][onejev-model]

### 2.2 模型怎样把一个问题变成概率 {#onejev-probability-readout}

以“下一步启用通知、停止，还是重新观察”为例，程序先提供三个候选及各自语义，提示模板再把它们排列成 A、B、C。模型处理状态和这个问题，在答案读出位置计算这些候选标签 token 的分数，也就是 logits。这里复用语言模型输出头中对应标签的行，再对当前候选做归一化。[提示模板][onejev-prompt]、[Flide 的 OneJev 读出实现][onejev-format]

这次模板可以把 `enable` 映射为 A、`stop` 映射为 B、`reobserve` 映射为 C。A、B、C 是**题内槽位**，候选 ID 才是客户端使用的名称；下次请求可以重新分配映射。于是模型复用标签 token 的输出行，服务再把分数归一化、映射回 ID 并组装 JSON，无须为每项新技能训练一个固定类别头。[读出与答案组装][onejev-format]

JSON 只展示最终字段，生成式模型也能返回同样的结构；上述直接读出过程仍以模型与引擎实现为准。

设第 $j$ 个候选的 logit 是 $\ell_j$，候选数为 $K$，温度为 $T>0$：

$$
p_j=\frac{\exp(\ell_j/T)}
{\sum_{k=1}^{K}\exp(\ell_k/T)}.
$$

这个 softmax 的分母只覆盖本题的候选标签，并非整个词表。若构造分数为 $(\log 8,0,0)$，在 $T=1$ 时，三项概率就是 $(0.8,0.1,0.1)$。选择结果通过模板中的映射还原成技能 ID，不需要让调用者解析一段文字解释。

这个 0.8 是**在本题候选集合内**归一化的结果。即使都不合适，也仍有最大项，所以重新观察与交接应作为明确候选进入协议。

OneJev 的 Choice 答案还组装一个 `confidence`。所核对实现把最大概率相对于均匀分布的位置缩放到 0–1；当 $K>1$ 时：[答案组装代码][onejev-answers]

$$
c_{\mathrm{choice}}
=\frac{\max_j p_j-1/K}{1-1/K}.
$$

分子量出最大概率高于均匀基线 $1/K$ 多少，分母是从均匀基线到确定选择的全部区间。因此均匀分布映射为 0，最高概率为 1 时映射为 1；三选一的 $(0.8,0.1,0.1)$ 得到 **0.7**。$K=1$ 时公式无定义，代码另行返回 1，不能将它解释成执行成功保证。

<figure class="article-figure" id="fig-onejev-probability-readout">
  {{< post-image src="assets/onejev-probability-readout.png" alt="三选一构造例：槽位分数为自然对数八、零、零，温度一的 softmax 得到零点八、零点一、零点一；槽位 A 映射为 enable，Choice confidence 单独计算为零点七" >}}
  <figcaption><span class="article-figure__number">图 2</span><span class="article-figure__text"><strong>最高概率与 confidence 分开读。</strong>K = 3、T = 1 的构造例得到概率 (0.8, 0.1, 0.1)，Choice confidence 为 0.7；这些值不表示机器人执行成功率。</span></figcaption>
</figure>

[图 2](#fig-onejev-probability-readout) 使用三选一；后面的完整客户端会增加 `handoff`，变为四选一，均匀基线也随之改变。需要重画时，将[绘图脚本](make_onejev_readout_figure.py)与[复算脚本](onejev_examples.py)放在同一目录；绘图另需 Matplotlib。

Noul 用两个标签表示肯定与否定，返回肯定项的概率。Score 则先得到各有序等级的概率，再计算等级下标的期望。沿用前文 $(0.1,0.6,0.3)$，分数是 1.2；所核对代码还根据概率相对众数等级的平均距离计算 Score confidence，结果为 0.4。Choice 与 Score 的 confidence 也不能互换阈值。

### 2.3 多个问题怎样共享一次状态计算 {#onejev-state-forking}

同一张截图可以同时回答“是否完成”“下一步选什么”“当前是哪一级进度”。这些问题共享视觉输入和状态前缀，每道题仍有自己的问题文本、候选和答案读出位置。

<figure class="article-figure" id="fig-onejev-state-forking">
  {{< post-image src="assets/onejev-state-forking.png" alt="同一请求中的状态与媒体形成共享前缀，分别进入完成判断、下一步选择和进度等级三个问题分支；各分支独立进行槽位读出与 softmax，返回 Noul、Choice、Score，彼此没有答案传递箭头" >}}
  <figcaption><span class="article-figure__number">图 3</span><span class="article-figure__text"><strong>共享前缀，各题分别读出。</strong>在共享前缀路径中，各分支复用状态与模型权重，仅读取共同状态和自身问题；新观测进入下一轮请求。</span></figcaption>
</figure>

沿[图 3](#fig-onejev-state-forking) 可以按四步理解推理过程：

1. 把图像或视频帧编码为视觉特征，与文字状态一起形成共同输入。
2. 计算共同状态的前缀，保留后续问题需要的注意力缓存和递归状态。
3. 从这个共同状态展开各问题的独立分支；每个分支读取共同状态和自身问题。
4. 分别读出候选标签的 logits，组装为 Noul、Choice 或 Score 答案。

分支之间不传递问题文本或答案。Qwen3.5 同时含有线性注意力与完整注意力层，所以需要保留的状态不只有常见的 KV cache；图像之后的问题还必须保持正确的位置编码。[Flide 的 OneJev 格式][onejev-format]、[Flide 项目][flide-repo]

这里共享的是**同一请求的状态前缀**，各题自身的计算仍随题数增加。下一轮须提交新观测；跨请求缓存另由引擎配置。项目所说的“一次前向”描述直接读出与计算复用，实际仍可经过预填充、分支批处理、CUDA graph 或回退路径。分支没有互读答案，也不表示答案在统计上独立；组合约束见第 8.2 节。

### 2.4 第一个例子：启动服务并判断文字状态 {#onejev-quickstart}

先用最小规模把链路跑通，再决定是否需要更大模型。Flide 路线需要 NVIDIA GPU；在独立目录建立环境，下面采用项目推荐的 Python 3.12：

<div style="break-inside: avoid">

```bash
uv venv --python 3.12 .venv-onejev
source .venv-onejev/bin/activate
uv pip install "flide==0.1.7" torchvision
flide serve \
  --model OmniJev/OneJev1.6-0.8B \
  --host 127.0.0.1 --port 8000
```

</div>

第一次启动包含权重下载与加载。若要固定本文核对的权重，可以先下载指定 revision，再从本地目录启动：

<details id="onejev-fixed-revision">
<summary>固定权重版本运行</summary>

<div style="break-inside: avoid">

```bash
hf download OmniJev/OneJev1.6-0.8B \
  --revision c89933c277629b707895bff752c61d2b0664c85e \
  --local-dir models/OneJev1.6-0.8B
flide serve --model models/OneJev1.6-0.8B \
  --host 127.0.0.1 --port 8000
```

</div>

</details>

等待服务就绪后，再在另一个终端查看实际服务名：

<div style="break-inside: avoid">

```bash
curl http://127.0.0.1:8000/v1/models
```

</div>

然后发送一个文字状态。任务是启用桌面通知，当前观察到设置页中的开关仍关闭：

```json
{
  "model": "OneJev1.6-0.8B",
  "state": {
    "task": "Enable desktop notifications.",
    "observation": {
      "page": "Settings",
      "notifications_enabled": false,
      "toggle_visible": true
    }
  },
  "questions": {
    "done": {"type": "noul", "instructions": "Notifications are enabled."},
    "next": {
      "type": "choice",
      "instructions": "What should the agent do next to complete the task?",
      "criteria": {
        "enable": "Click the Notifications toggle if notifications are disabled.",
        "stop": "Stop because notifications are already enabled.",
        "reobserve": "Capture a new screen because the current state is unreadable.",
        "handoff": "Ask the planner for help because the setting is unavailable."
      }
    },
    "progress": {
      "type": "score",
      "instructions": "Which level describes the current notification setting?",
      "criteria": [
        "Notifications toggle is not available on the screen.",
        "Notifications toggle is available but notifications are disabled.",
        "Notifications are enabled."
      ]
    }
  }
}
```

保存为 `request.json` 后调用：

<div style="break-inside: avoid">

```bash
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

</div>

本次请求有三题：`done` 判断是否开启，`next` 选择下一步，`progress` 判断等级。`next` 是问题 ID，决定答案放在 `answers.next`；`enable` 是候选 ID，决定程序随后查找哪个操作。它们与模型内部的 A、B、C 槽位又是不同层次。

可以下载 [OneJev 调用示例包](onejev-examples.zip)，解压后进入 `onejev-examples/` 目录；也可单独下载 [onejev_examples.py](onejev_examples.py)。脚本只需 Python 标准库，使用同样的三个问题。进度 Score 的等级依次为“找不到开关”“找到但仍关闭”“已经开启”，对应下标 0、1、2；返回分数是这些下标的期望。`request` 打印请求，`ask` 才调用服务：

<div style="break-inside: avoid">

```bash
python3 -B onejev_examples.py request
python3 -B onejev_examples.py ask
```

</div>

如果 `/v1/models` 返回其他服务名，使用 `--model` 指定。`model` 字段选择本地服务已经加载的模型，不能让服务器临时下载任意另一个模型；本地的 `jev-latest` 别名也不意味着请求被发到了 TypeSafe 云端。

#### 把返回值读完整：先看一份离线响应 {#onejev-response-example}

还没有模型服务时，可以先下载[响应节选](assets/onejev-response-example.json)，或使用示例包内的同名文件。**这份 JSON 由构造概率经答案组装代码生成，模型名明确标为构造示例，省略 `usage`；它用于练习字段读取，不是模型运行结果。**

```bash
python3 -B onejev_examples.py read-response onejev-response-example.json
```

输出中的核心数值是：

```json
{
  "model": "constructed-example-not-model-inference",
  "next_choice": "enable",
  "next_choice_probability": 0.8,
  "next_confidence": 0.733333,
  "done_probability": 0.05,
  "progress_score": 1.0,
  "progress_confidence": 0.85
}
```

这几项分别怎样得到？

| 字段 | 响应中的原始位置 | 本例的解释 |
| --- | --- | --- |
| `next_choice` | `answers.next.choice` | `enable` 是候选 ID，程序据此找到本轮的点击操作 |
| `next_choice_probability` | `answers.next.probabilities.enable` | 四个候选的构造分布是 0.8、0.1、0.05、0.05 |
| `next_confidence` | `answers.next.confidence` | 按四选一的均匀基线计算，约为 0.733333 |
| `done_probability` | `answers.done.noul` | 对“通知已经开启”这个命题的概率估计为 0.05 |
| `progress_score` | `answers.progress.score` | 三级分布 0.05、0.9、0.05 的等级期望为 1.0 |
| `progress_confidence` | `answers.progress.confidence` | Score 按等级距离计算的 confidence 为 0.85 |
{.table-readable}

加入第四项后，Choice 的均匀基线从 $1/3$ 变成 $1/4$，所以同样的最高概率 0.8 得到 $(0.8-0.25)/(1-0.25)\approx0.733333$，高于[图 2](#fig-onejev-probability-readout) 的 0.7。差别来自归一化规则，不能据此比较两次判断的可靠性。[答案组装实现][onejev-answers]

Score confidence 的 0.85 也能手算：众数为等级 1，两个边缘等级各有 0.05 概率，平均等级距离为 0.1；三级均匀分布的距离基线为 2/3，用 1 减去这两个数的比值，得到 0.85。它与 Choice confidence 使用的统计量不同。

有了服务后，把真实返回保存下来，再用同一命令读取：

<div style="break-inside: avoid">

```bash
python3 -B onejev_examples.py ask > response.json
python3 -B onejev_examples.py read-response response.json
```

</div>

`ask` 输出完整响应，`read-response` 只读取这三题，进度范围固定为 0–2；两者都不执行点击。字段读通以后，还要按[离线门控练习](#lab)检查候选、分布、观测版本与前条件，才进入动作提交。

### 2.5 第二个例子：让模型直接读取截图 {#onejev-image-example}

现在让任务保持不变，用一张设置截图替换文字观察。可以下载[随文的设置界面](assets/onejev-settings-screen.png)：画面中的 Notifications 开关已经开启。这个输入是构造的界面，用来检查多模态请求，不是 GUI benchmark 的测试轨迹。

<div style="break-inside: avoid">

```bash
python3 -B onejev_examples.py ask --image onejev-settings-screen.png
```

</div>

脚本把文件编码为 data URI，并把请求改为以下结构；问题部分保持原样：

```json
{
  "state": {"task": "Enable desktop notifications.", "screen": "<image:1>"},
  "media": [{"type": "image", "data": "data:image/png;base64,..."}]
}
```

这里的省略号只展示字段位置，不能当成真实图像数据发送；脚本会写入完整编码。图像请求没有再附加 `notifications_enabled` 文字字段，因而模型需要依据画面回答。合理的预期是：开启通知的命题偏向肯定，下一步倾向 `stop`，进度分数接近等级 2；具体概率应以本机返回为准。文字例观察到“关闭”，截图例看到“开启”，这是两种状态，不是要求相同输入得到相同动作。

把两段接成真实闭环时，顺序是：读取关闭状态 → 选择 `enable` → 程序提交点击并确认完成 → 采集新截图 → 再询问是否停止。执行器返回“点击已完成”只是操作反馈，新截图才提供开关状态的下一份证据；不要用模型上次的选择替代重新观测。

若第二轮仍选 `enable`，先确认新截图是否已随正确的媒体引用提交；截图仍显示关闭时，则回查点击定位与执行。两种失败发生在不同环节，调置信阈值不能代替定位问题。

`<image:1>` 关联 `media` 的第一项。多张图像或视频混合时，编号按媒体列表的位置计算，每项应在状态中按顺序引用一次；不要在某道问题里再重复放入同一媒体占位符。默认发送 data URI 或 URL；客户端的文件路径不会自动成为服务器可读的路径，路径模式需要启动时配置媒体根目录。[媒体表示实现][onejev-media]

视频请求传入的是预先抽取的帧列表和对应的 `fps`。这个 fps 用于建立模型看到的帧时间戳，并不表示服务承诺以同一频率完成推理，也不自动证明模型能判断机器人真实接触或高速运动。截图、时序观测和本体传感器各能提供什么证据，仍应按任务拆开。

### 2.6 没有 NVIDIA GPU 时怎样选后端 {#onejev-backends}

OneJev 仓库还提供 llama.cpp 接入，适合从 GGUF 路线尝试文字和图像。在独立 Python 环境中，先按 [llama.cpp 的构建说明](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)安装可用的 `llama-server`，再安装这里固定的 qev 版本：

<div style="break-inside: avoid">

```bash
uv pip install "qev @ git+https://github.com/OmniJev/OneJev.git@d18d82243d82062af9c6c1bed999eaec5f39cbe0"
qev serve \
  --gguf mradermacher/OneJev1.6-0.8B-GGUF:Q8_0 \
  --name OneJev1.6-0.8B \
  --host 127.0.0.1 --port 8000
```

</div>

上述命令自动寻找模型及视觉投影文件；如果使用本地 GGUF，图像支持还需要相应的 `mmproj`，必要时显式传入 `--mmproj`。服务就绪后，前两节的 HTTP 客户端仍可使用。模型服务名相同只方便复用请求；GGUF 的量化、推理后端和权重 revision 仍要另行记录。[llama.cpp 接入实现][onejev-gguf]

两条路线的取舍是：Flide 支持当前项目的文字、图像和视频帧输入，并优化多问题共享计算；GGUF 路线可利用 llama.cpp 支持的设备，但不能把 Flide 的视频支持和吞吐数字直接套过去。CPU、Apple GPU 与 NVIDIA GPU 的实际速度也需要分别测量。

#### 排查启动与调用问题 {#onejev-startup-troubleshooting}

<details>
<summary>服务启动或请求失败时，按什么顺序排查？</summary>

先区分安装、模型加载、HTTP 请求和字段读取，避免把所有问题都当作模型判断错误。

| 现象 | 优先检查什么 |
| --- | --- |
| 第一次启动很久没有响应 | 查看权重下载、显存分配和引擎日志；权重加载完成前不计入稳态推理延迟 |
| 客户端提示连接失败 | 确认服务进程仍在运行，`--host`、端口和客户端 `--url` 对应；先查询 `/v1/models` |
| 收到 HTTP 错误 | 阅读 `ask` 输出的状态码和错误正文，核对服务名、`questions` 字段及媒体占位符 |
| 文字可用，图像不可用 | Flide 路线检查模型是否含视觉模块；GGUF 路线检查配套 `mmproj`，并核对媒体编码 |
| `read-response` 提示字段不完整 | 确认保存的是成功响应，且请求包含随文的 `done`、`next`、`progress` 三题 |
{.table-readable}

HTTP 成功返回只说明调用链路有了结果。模型是否正确识别开关、概率是否校准、执行后目标是否达成，需要用各自的观测和评测回答。

</details>

### 2.7 训练、温度校准和 RLCD 怎样区分 {#onejev-training}

公开的 `train/sft.py` 在同一答案读出位置训练。令 $j$ 为候选下标，$p_j$ 是第 2.2 节读出的概率，$y_j$ 是标注目标的概率质量，$\lambda$ 为 Brier 项权重，则一题的损失为：[训练实现][onejev-training-code]

$$
\begin{aligned}
\mathcal L_{\mathrm{CE}}&=-\sum_j y_j\log p_j,\\
\mathcal L_{\mathrm{Brier}}&=\sum_j(p_j-y_j)^2,\\
\mathcal L&=\mathcal L_{\mathrm{CE}}+\lambda\mathcal L_{\mathrm{Brier}}.
\end{aligned}
$$

先用[图 2](#fig-onejev-probability-readout) 的三选一算例：标注第一项正确，故 $y=(1,0,0)$。交叉熵只剩 $-\log0.8\approx0.223144$；Brier 累加三项平方差，得到 $0.06$。公开配置取 $\lambda=1$，总损失约 **0.283144**。候选维先求和，再对批内问题平均。

这两项用标注更新模型参数；`confidence` 则只是从一次预测分布读出的统计量。损失下降是否带来校准，要在独立记录上比较概率与事件发生频率，见[第 8.6 节](#calibration-and-cost)。

温度校准则固定模型已有分数，用独立验证集调整 $T$。对前面的 $(\log 8,0,0)$，把 $T$ 从 1 调到 2，会把三项概率从 0.8、0.1、0.1 变为约 0.585786、0.207107、0.207107。它减弱了尖锐程度，没有改变排序，也无法补出候选集合中缺失的正确动作。温度应在验证集上拟合，然后固定到测试集；不能看完测试标签再选。

<div style="break-inside: avoid">

```bash
python3 -B onejev_examples.py math
```

</div>

该命令复算上面的概率、两种 confidence 和损失，数值来自构造输入，可对照[完整数值记录](assets/onejev-math-results.json)。Flide 的 OneJev 实现可读取模型旁的 `calibration.json` 或显式指定的温度表，没有配置时回退到 $T=1$；本节不假定每个发布模型都附带了额外的温度文件。[校准实现][onejev-calibration]

<details id="onejev-temperature-file">
<summary>怎样把验证集拟合的温度接入服务</summary>

先固定权重、提示模板与选项顺序，保存验证问题的标签和原始 logits，再按问题类型与候选数拟合温度。Flide 可以用请求参数 `debug=1` 返回 OneJev 的读出诊断；默认单次选项排列下，每题的诊断中包含原始槽位 logits。[读出诊断实现][onejev-format]

温度表的键可以写成“问题类型:候选数”。例如，随文客户端的 `next` 有四个选项，文件格式可以是：

```json
{"temperatures": {"choice:4": 2.0}}
```

这里的 2.0 只演示文件格式，应替换成验证集拟合值。保存为 `temperature.json` 后，重新启动同一检查点：

<div style="break-inside: avoid">

```bash
flide serve --model OmniJev/OneJev1.6-0.8B \
  --calibration temperature.json \
  --host 127.0.0.1 --port 8000
```

</div>

这张表只覆盖四选一 Choice；未指定的类型与候选数按配置的回退规则处理。之后用独立测试集比较 NLL、Brier、覆盖率与接受部分的错误率，不能把加载温度文件本身当成校准成功。

</details>

TypeSafe 的 **Reinforcement Learning for Calibrated Decisions** 是其服务的训练定位；公开 OneJev 这条训练路径是带概率目标的监督微调。两者不能因 API 兼容就视为同一训练算法。此外，本站[后训练文章](../rlhf-rlvr-rlcd/)中的 **Reinforcement Learning from Contrast Distillation** 也缩写为 RLCD，含义与 TypeSafe 这个名称不同。

### 2.8 从公开数据走通微调流程 {#onejev-data-and-evaluation}

希望理解数据格式时，先取公开训练集的 100 条样本，不必一开始下载全部图像与视频。下列命令在 OneJev 仓库根目录执行：

<div style="break-inside: avoid">

```bash
git clone https://github.com/OmniJev/OneJev.git
cd OneJev
git checkout d18d82243d82062af9c6c1bed999eaec5f39cbe0
uv pip install -e ".[train]"
hf download OmniJev/OneJev-Data sample/sample-100.parquet \
  --repo-type dataset \
  --revision 1028292856b8bc3029e4e423df78d0637c735dc0 \
  --local-dir data/onejev
python -m train.unpack data/onejev --sample
```

</div>

解包后得到 `data/onejev/train.jsonl` 和媒体文件。随文核对的 100 行中，Choice、Score、Noul 分别有 49、20、31 条；共 634 个媒体文件，一道视频问题可以关联多帧，因此问题数与图像数不同。可以对照[数据格式复核记录](assets/onejev-data-check.json)。

一条记录把 `state`、`question`、`target` 与 `media` 对应起来，训练脚本依据候选标签构造目标分布；改变选项排列时，目标也必须跟着排列。原始 GUI 任务及其相邻帧应整组划分，防止同一任务的近似状态同时进入训练和测试。

以文字通知例为例：如果标注者确认正确动作为 `enable`，目标可以写成 `{"enable": 1.0}`，其余候选按 0 处理。训练记录把请求中的 `questions.next` 放入单数的 `question` 字段，目标使用候选 ID；A、B、C 槽位由渲染器生成。

这样重排候选时，目标也能按 ID 跟随，而不会仍然把第一个槽位当作正确答案。模型自己选中的动作不能自动当作标注真值。[目标映射实现][onejev-training-common]

在已经安装训练依赖、解包样本的环境中，可以先做一次不加载完整模型权重的规划检查：

<div style="break-inside: avoid">

```bash
python -m train.sft \
  --config train/configs/onejev_08b_full.yaml \
  --plan-only --limit 100
```

</div>

这一步仍在仓库根目录执行，配置默认读取 Qwen3.5-0.8B 的 tokenizer 与 processor；也可用 `--model` 指向已有的本地检查点目录。输出会列出样本长度、超过 `max_len` 的行数和批次计划，成功完成时显示 `PLAN_OK`。

它检查格式与长度，不执行优化器步骤，也不测训练峰值显存；计划中的多卡数量不表示已经启动了多卡训练。[规划检查实现][onejev-training-code]

公开的 4B 配置随后可以这样启动正式训练：

<div style="break-inside: avoid">

```bash
torchrun --nproc-per-node 4 -m train.sft \
  --config train/configs/onejev_4b_full.yaml
```

</div>

这个配置的学习率为 $5\times10^{-6}$、一个 epoch、最长 16,384 token，并冻结视觉塔。`--nproc-per-node` 是参与训练的 GPU 数，修改它不代表显存需求同比消失。100 条样本用于检查数据与训练链路，不是独立评测集，也不足以复现发布模型的能力。[公开配置][onejev-train-config]

还要注意一个版本差异：公开 OneJev-Data 包含 **94,707** 条可再分发的早期训练问题，其完整媒体包约 17.7 GB；OneJev 1.6 模型卡描述的训练量则是 **390,000–440,000** 条，并对三次完整微调得到的权重做平均。

因此，上述公开配方与样本只能帮助走通训练流程，不能据此声称已经完整复现 1.6。这里的 0.8B 模型卡标注 Apache-2.0，数据则保留逐来源许可。[数据卡][onejev-data]、[1.6 模型卡][onejev-model]

### 2.9 实验分数与延迟应该怎样读 {#onejev-results}

模型卡报告 0.8B 的 Decision Index 0.3 **公开部分**为 48.82，对比 1.5 的 42.71。这一比较需保留 benchmark 版本、公开子集和计分规则；它不能直接替代机器人任务成功率。[模型卡评测条件][onejev-model]

延迟展示则使用一张 1280×720 截图和 H200，区分单问题请求与十问题请求：0.8B 的单题请求为 31 ms，十题合并请求为 51 ms，摊到每题 5.1 ms。**5.1 ms 是吞吐摊销值，客户端仍需等待整次请求返回。** 迁移到自己的设备后，应重新测量图像处理、请求总延迟、p50/p95 与多问题吞吐。[项目延迟图][onejev-speed]

以上是模型评测与单请求成本；下面将一次判断放回机器人闭环，继续追踪候选怎样构造、何时有效、怎样执行。


## 3. 放进机器人系统：规划、选择与控制各做什么 {#architecture}

一种合理的集成方式，是让上层把“整理桌面”拆成局部目标，让中间层在当前允许的技能里选择，让底层完成轨迹跟踪。Jev 可承担中间的语义选择，但**它并不要求所有 VLA 都必须改成这一架构**。

<figure class="article-figure" id="fig-jev-architecture">
  {{< post-image src="assets/jev-decision-loop-v2.webp" alt="Jev 接收局部目标、结构化状态和候选动作；执行门控检查后调用技能控制器，环境反馈重新进入感知与候选构造" >}}
  <figcaption><span class="article-figure__number">图 4</span><span class="article-figure__text"><strong>决策层连接目标与可执行技能。</strong>图中沿用 TypeSafe Jev 文字状态入口的机器人集成设计；图像由上游处理，选择器接收结构化输入。OneJev 可直接接入媒体，但仍需观测与执行协议。执行反馈必须重新进入观测链路，拒绝分支可以触发补充观测或重新规划。 <a href="assets/jev-decision-loop-v2.webp">查看原图</a></span></figcaption>
</figure>

| 层次 | 典型输入与输出 | 主要责任 |
| --- | --- | --- |
| 感知与状态估计 | 图像、深度、本体反馈 → 对象、关系、状态与不确定性 | 让决策依据对应真实观测 |
| 高层规划 | 总任务、当前状态、历史 → 局部目标 | 分解任务、处理新情况与失败恢复 |
| 候选构造与选择 | 局部目标、当前状态 → 有界技能 ID | 程序定义选项，Jev 或其他选择器做语义判断 |
| 技能与运动控制 | 技能参数 → 轨迹与控制量 | 接触、跟踪、约束和执行反馈 |
| 独立运行保护 | 传感器、控制状态 → 限制、停止或许可 | 不以模型自报置信度代替实际约束检查 |
{.table-readable}

这里的“独立运行保护”是机器人集成所需的职责划分，不是声称本文的几行 Python 已实现安全控制器。真实系统仍需自己的限位、速度与力约束、急停及故障响应。

### 3.1 不能把全部 VLA 描述成“每个伺服周期都调用大模型” {#21-不能把全部-vla-描述成每个伺服周期都调用大模型}

动作块模型已经可以一次预测多个未来控制点，然后逐步执行。π0 的流匹配采样迭代、动作块更新与机器人执行频率是三个不同概念；详见 [VLA 演进中的 Flow Matching](../vla-evolution/#flow)。因此，Jev 的比较对象应是**具体调用方式下的逐步生成式决策器**，而不是抽象地宣称所有 VLA 都必须逐周期生成文字。

### 3.2 “2–14 Hz”只是特定延迟的倒数 {#22-214-hz只是特定延迟的倒数}

TypeSafe 发布文章报告的端到端服务延迟范围是约 **70–500 ms**，并带有测试地点等条件。这属于提供方报告，不是机器人控制周期保证；[后文的社区记录](#community-accounting)也展示了不同运行条件下更长的网络调用延迟。[发布文章](https://typesafe.ai/blog/introducing-system-one-models-and-jev)

仅把它取倒数，可得：

$$
\frac{1}{0.5}=2,\qquad \frac{1}{0.07}\approx14.3.
$$

但串行闭环每轮还要经历：

$$
\begin{aligned}
T_{\mathrm{loop}}&=T_{\mathrm{observe}}+T_{\mathrm{build}}
+T_{\mathrm{request}}\\
&\quad+T_{\mathrm{gate}}+T_{\mathrm{execute}}.
\end{aligned}
$$

各 $T$ 都是本轮相应阶段经历的时间；request 已含服务与网络等待，不能再加一次相同网络耗时。取观测与构造 40 ms、请求 150 ms、门控 2 ms、执行与稳定等待 300 ms，合计 492 ms，约 2.03 Hz。并发可提高吞吐，但尚未观察前一动作结果的请求，不是这个因果闭环的下一步。

### 3.3 感知成本不会因为换了选择器而消失 {#23-感知成本不会因为换了选择器而消失}

下面先按 TypeSafe Jev 的文字入口分析。使用 OneJev 直接处理媒体时，视觉计算转入本地多模态模型；目标构造、几何换算与本体状态准备仍有各自成本。

如果每一帧仍需调用一个 VLM，才能把图像转写成 Jev 可用的状态，那么系统虽然减少了“生成动作文字”的工作，仍承担逐步视觉理解的费用和等待。相反，若对象跟踪、深度几何与本体反馈已能稳定给出所需字段，低频 VLM 才更容易集中于目标解释和异常恢复。

Jev-Mobile 从现成无障碍树构造文字候选，机械臂则通常还需估计对象与接触。两者输入成本不同，GUI 的费用降幅不能直接移用到机器人。

## 4. 一条动作究竟是什么 {#action-granularity}

“打开抽屉”在不同系统里可能完全不同：对任务规划器是一个子任务；对技能库是一次带参数调用；对接触控制器则包含接近、抓取、拉动和释放。设计 Jev 接口前，应先写清粒度。

| 候选形式 | 选择器实际承担什么 | 仍由其他模块承担什么 |
| --- | --- | --- |
| GUI 的点击、滚动、输入 | 在屏幕关联的选项中做选择 | 定位元素、输入文本与设备执行 |
| “抓取把手”这样的技能 | 选技能与目标对象 | 抓取位姿、轨迹、接触与终止条件 |
| XYZ 方向与夹爪离散选项 | 在量化动作空间中选局部方向 | 步长、坐标系、碰撞与动力学 |
| VLA 生成的多个动作块 | 对已有候选进行选择或排序 | 产生候选、预测后果与跟踪执行 |
{.table-readable}

最后一种是可研究的设计，不是本文已经找到的 Jev 官方功能。它还引入额外问题：若原始动作块都不合适，重排序没有办法凭空生成好动作；若用单帧描述给未来动作块评分，也未必具有足够的时序信息。

从连续空间离散化为候选，还会产生分辨率取舍。步长大，调用次数少但接触更粗糙；步长小，选择更精细但反馈链路更长。把一个轴拆成多个 Choice 也不能免除组合约束：分别允许的 X、Y、Z 增量，合成后可能超出速度上限或进入障碍物。

例如，程序规定一次平移增量的总幅值不超过 10 mm，X、Y 两个通道各选 8 mm，合成幅值却是 $\sqrt{8^2+8^2}\approx11.3$ mm。两个单轴值分别通过检查，不能证明组合通过。坐标系也应留在候选参数中：相机画面的“左”与机器人基坐标的负 X 不一定相同，变换与单位换算应由程序完成。

## 5. Jev-Mobile：从论文里逐步还原闭环 {#jev-mobile}

[Jev-Mobile 预印本](https://arxiv.org/html/2609.30186v1)研究 Android GUI 操作，作者是 Linghua Zhang，2026 年 9 月发布。它是理解“VLM 规划 + 类型化执行”的直接材料，但其结果不能直接当作机械臂 benchmark。

### 5.1 上层看什么，下层看什么 {#41-上层看什么下层看什么}

VLM 读取任务、当前截图、无障碍树及程序记录的真实操作历史，输出局部目标与必要的精确输入文本。程序根据**当前原始无障碍树**枚举动作。Jev 读取树的文字表示、局部目标、本轮委派历史和候选描述，选一个 ID，或返回 `DONE` / `BLOCKED`。

该版本保留原始树的文字表示，没有先训练一个语义图压缩器；长树与噪声也会进入决策输入。交接时，上层使用当前截图、当前树以及按局部目标分组的动作记录，系统不再追加一轮生成式“执行总结”。历史超过字符预算时，程序按约定压缩旧组并记录省略情况；这也意味着接口预算会影响上层能回看多少执行细节。

每执行一个原子动作，系统重新观测、重建候选，再继续选择。这里的“局部执行”指决策范围；论文中的 Jev 是远程服务，不能把 local executor 翻译成“手机端本地推理”。论文也没有把评估器隐藏的任务答案交给选择器。

该方法没有为这套 AndroidWorld 实验增加新的模型训练，也没有训练一个交接路由器；局部目标、候选构造和动作历史共同形成执行协议。理解这项工作时，应先还原协议如何减少逐步规划调用，再讨论换用其他选择模型的结果。[方法与实现边界](https://arxiv.org/html/2609.30186v1#S3.SS4)

一次委派可能是：

1. VLM 指定“找到通知开关并关闭”，而不是预写所有屏幕坐标。
2. 当前树提供“设置列表”“向下滚动”等候选，Jev 选择滚动。
3. 新页面出现“通知”元素；程序重新分配本轮有效 ID，Jev 再选择进入。
4. 观察到开关状态满足局部目标，Jev 返回 `DONE`。
5. 上层根据真实执行历史判断整个任务是否结束，或继续下一局部目标。

这是用于说明协议的例子，不是引用论文中的某一条原始轨迹。关键是第 3 步：旧页面的 ID 和坐标不能直接沿用到新页面。

### 5.2 DONE 与 BLOCKED 为什么必须存在 {#42-done-与-blocked-为什么必须存在}

控制器把 `DONE`、`BLOCKED` 与当前动作 ID 一起写入 Choice 的 `criteria`，并说明各自含义。它们是这套协议定义的交接选项；后文离线脚本用小写 `done`、`blocked` 作为自己的候选 ID。[论文的类型化决策定义](https://arxiv.org/html/2609.30186v1#S3.SS3)

`DONE` 表示局部委派应该结束，不等于 AndroidWorld 判定整个任务成功。`BLOCKED` 表示当前选项或信息不足，需要把控制权交回上层。两者避免选择器在所有候选都不合适时，仍被迫选一个动作。

论文第一版直接使用原始树构造候选，没有依靠额外视觉坐标补全来修复树中缺失的目标；精确输入值由规划器提供，输入还受可打印 ASCII 等实现限制。这些限制会影响候选覆盖，不能全部归因于 Jev “不够聪明”。方法细节与约束见[论文第 3 节](https://arxiv.org/html/2609.30186v1#S3)。

### 5.3 79%、32.7% 与 73.4% 的分母 {#43-79327-与-734-的分母}

以下保留论文表 1 的系统级比较。共享的通用 VLM 为 Qwen3.8-Max；SeeAct-V 对照使用 UI-TARS-1.5-7B 作为 grounding 组件，是该实验中的适配版本。

| 指标 | 逐步 VLM | SeeAct-V | Jev-Mobile |
| --- | ---: | ---: | ---: |
| 全任务成功率 | 84% | 78% | 79% |
| 成功轨迹平均总耗时 / 秒 | 197.21 | 162.63 | 132.67 |
| 成功轨迹平均执行器耗时 / 秒 | 94.30 | 12.37 | 5.16 |
| 每条成功轨迹平均全部模型 API 费用 / 美元 | 0.273694 | 0.193207 | 0.072744 |
{.table-readable}

来源：[论文结果与表 1](https://arxiv.org/html/2609.30186v1#S6)，统计定义见[第 5.2 节](https://arxiv.org/html/2609.30186v1#S5.SS2)。相对于逐步 VLM：

$$
\begin{aligned}
1-\frac{132.67}{197.21}&\approx32.7\%,\\
1-\frac{0.072744}{0.273694}&\approx73.4\%.
\end{aligned}
$$

同时成功率从 84% 变成 79%，下降 **5 个百分点**。这组结果支持“在该实验中，Jev-Mobile 成功轨迹更省时间与费用”，不能简写成“更便宜且全面更强”。各系统成功的任务集合也可能不同，因此条件平均数并非严格的相同成功任务配对比较。

论文另有一行**成功轨迹执行器费用之和**，Jev-Mobile 为 0.013091 美元。它既不是每任务总费用，也不包含同一口径下的全部规划开销，不能替换上表的 0.072744。

这些实验比较的是完整系统，架构、候选与执行方式共同变化。若要隔离“换成 Jev 本身”的收益，还需要保持同一委派协议、候选集合和执行器，只替换选择模型；现有表格不能替代这项消融。

## 6. 机械臂与导航：证据应读到哪一步 {#embodied-evidence}

### 6.1 embodied-jev：抽屉成功对照与微波炉失败都要看 {#51-embodied-jev抽屉成功对照与微波炉失败都要看}

社区项目 [embodied-jev](https://github.com/FBddcz/embodied-jev)提供分层机器人仿真实验。本文固定到提交 `f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e`，避免后续 README 改动混淆协议。项目使用模拟环境相机观测；“真实观测”在这里不能理解成已完成物理机器人验证。

| 同初态开发任务 | 纯 GPT-6 | GPT-6 + Jev |
| --- | --- | --- |
| 关抽屉 | 成功，609.8 秒，约 \$2.15002 | 成功，319.7 秒，约 \$0.39400 |
| 关微波炉 | 成功，839.7 秒，约 \$2.33003 | 1200 秒预算内失败，已知费用至少 \$1.73337 |
{.table-readable}

抽屉两局费用差约 **81.7%**。但四局开发记录合计是纯模型 **2/2**、混合组 **1/2**；展示记录还含重测，不能当首次尝试成功率或完整 LIBERO 结果。模型名称与费用估算沿用项目报告，不表示本文调用了这些服务。[固定版本结果与费用说明](https://github.com/FBddcz/embodied-jev/blob/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e/docs/results/libero-vision/RESULTS.md)

其失败分析指出：局部方向符合航点要求，机械臂却可能持续移动而没有推动门。由此可以提出一个更一般的集成问题：**“控制器执行了指令”与“物体状态向任务目标推进”应有不同的反馈字段。** 例如，末端位移、门角变化、抓取保持和目标条件分别记录，才能知道应继续执行、重新接触，还是重新规划。

同一固定提交中已经有新版候选监督器，包含物体进展、接触与遮挡等评估字段。不过，上表来自旧协议的四局开发记录；“新版代码已写入仓库”与“新版在完整配对实验中解决了失败”应分别判断。[新版候选监督器源码](https://github.com/FBddcz/embodied-jev/blob/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e/src/embodied_jev/libero_supervisor.py)

项目所列 Piper 真机工作仍是部署方案阶段。[项目状态说明](https://github.com/FBddcz/embodied-jev/blob/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e/README.md)

#### 把抽屉混合局再拆成两层账本 {#community-accounting}

该项目的固定费用记录还能回答“省下的钱发生在哪里”。下面只展开那一局已展示的混合抽屉轨迹，不与另外的失败、重试记录混合。p50、p95 分别是请求耗时的中位数与第 95 百分位，均来自该次记录：

| 层次 | 请求次数 | 估算费用 / 美元 | 请求 p50 / 秒 | 请求 p95 / 秒 |
| --- | ---: | ---: | ---: | ---: |
| 上层 GPT-6 | 12 | 0.387810 | 10.36 | 19.92 |
| Jev | 63 | 0.006193 | 1.07 | 10.60 |
{.table-readable}

两层相加是 75 次请求、约 0.394003 美元。Jev 只占这局模型费用的约 **1.57%**，但不能因此把整局价格写成 0.006193 美元；上层规划仍是开销的一部分。费用使用项目冻结的 token 单价估算，实际中转账单或缓存折扣可能不同。[固定版本费用与延迟记录](https://github.com/FBddcz/embodied-jev/blob/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e/docs/results/libero-vision/COSTS.json)

这份记录还提醒我们：Jev 请求的 p50 约 1.07 秒、p95 约 10.60 秒，不能套用另一地点、负载与输入条件下的 70–500 ms 范围。这里仅有 63 次 Jev 请求，尾分位估计也不应被当作稳定承诺。两行 p50 或 p95 不能按次数平均后当作混合分布的对应分位数；记录中的 314 个步骤、75 次请求和 319.7 秒整局时间，也各有自己的统计单位。

### 6.2 NavJev：先保留待核实状态 {#52-navjev先保留待核实状态}

截至本文核对日期，尚未定位到可核验的 **NavJev** 原始论文、作者项目页或代码，因此不把待核实的 “27.0% SR / 22.4% SPL / 0.65 秒” 纳入已验证结果。这个证据空缺不等于断言项目不存在；补齐来源后，还需核对环境版本、训练数据、观测接口与计时范围。

若将这一架构拓展到视觉语言导航，仍要分别回答：候选是转向、前进还是可达路点；结构化状态来自地图还是 VLM；停止动作由谁判断；路径长度是否包含失败轨迹；每步耗时是否包含感知与网络。GUI 的一次点击、导航的一次路点决策和机械臂的一次接触动作，没有共同的自然“步长”，不能仅按每步延迟横向排名。

#### SR 与 SPL 各自衡量什么 {#navigation-metrics}

**SR**（Success Rate）是成功回合占比；**SPL** 在成功判定上再加入路径效率。对 $N$ 个回合，令 $S_i$ 为成功指示，$\ell_i>0$ 为起点到目标的最短可行路径长度，$d_i$ 为实际走过的路径长度，则：

$$
\begin{aligned}
\mathrm{SR}&=\frac1N\sum_i S_i,\\
\mathrm{SPL}&=\frac1N\sum_i S_i\frac{\ell_i}{\max(d_i,\ell_i)}.
\end{aligned}
$$

失败回合的 SPL 贡献为零，但仍保留在分母中；成功回合绕路越多，贡献越低。最短路距离考虑障碍与可达性，不是隔墙的直线距离。具体成功条件、停止动作和距离容差应遵循对应 benchmark。[SPL 原始定义，第 4 节](https://arxiv.org/pdf/1807.06757)

例如两个回合仅一个成功，该回合最短路 6 米、实际走了 8 米，则 SR 为 50%，SPL 为 $(6/8)/2=37.5\%$。这是独立算例，与待核实的 NavJev 数字无关。若只是把模型等待时间减半，而路径与成功判定不变，SR、SPL 都不会因此改变；还需另报真实耗时。

## 7. 候选动作是整个系统的接口契约 {#candidate-contract}

把抽屉例子写成一次调用：$o_t$ 是第 $t$ 次观测，$g_k$ 是当前第 $k$ 个局部目标，$f$ 把观测整理成状态 $s_t$，$G$ 再构造本轮候选 $C_t$。参数为 $\phi$ 的选择模型读取这些条件：

$$
\begin{aligned}
s_t&=f(o_t),\\
C_t&=G(s_t,g_k),\\
\hat p_t&=p_\phi(\cdot\mid s_t,g_k,C_t).
\end{aligned}
$$

模型返回候选 ID $i_t$ 和相应分布 $\hat p_t$；公开 Choice 契约将 ID 描述为最高概率项，而不是要求执行器重新从分布采样。实际遇到 ID 与分布不一致时，示例门控的处理见[离线练习](#lab)。

若返回 `approach_handle`，执行器查询 $C_t[i_t]$ 中绑定的目标与参数，再调用接近技能。下面先看这份候选记录，再检查 $f$ 丢失信息、$G$ 漏掉动作和响应过期会分别造成什么结果。

### 7.1 每个候选至少携带什么 {#61-每个候选至少携带什么}

以下是独立的机械臂接口示例。距离、时间和可行性由程序或相应模块计算，不让 Jev 从长段文字里数出来。

```json
{
  "observation_id": 42,
  "local_goal": "close the drawer",
  "state": {
    "handle_visible": true,
    "grasp_status": "not_established",
    "drawer_status": "open",
    "distance_to_handle_mm": 38.0
  },
  "candidates": [
    {
      "id": "approach_handle",
      "skill": "approach",
      "target": "handle_1",
      "description": "Approach the visible handle before grasping"
    },
    {"id": "observe", "description": "Acquire a new observation"},
    {"id": "blocked", "description": "Return control to the planner"}
  ]
}
```

候选 ID 只在本次请求绑定的 `observation_id` 下有效。即使 ID 的字符串下一轮仍叫 `approach_handle`，目标位姿也可能已改变。收到响应后，应检查请求关联的观测版本、时间有效性和执行前条件，而不是只检查字符串是否在全局技能库里。

当前请求通过 `state`、`model` 和 `questions` 描述状态、模型与问题；Choice 问题用 `type` 和 `criteria` 定义类型与选项，`instructions` 可补充判断要求。以下只展示问题部分；完整服务还要提供模型版本、状态与认证。[官方 API 结构](https://api.typesafe.ai/openapi.json)

```json
{
  "questions": {
    "next_action": {
      "type": "choice",
      "instructions": "Choose the next grounded action for the local goal.",
      "criteria": {
        "approach_handle": "Approach the visible handle before grasping.",
        "observe": "Get another observation when the current state is insufficient.",
        "blocked": "No available action can advance the current local goal."
      }
    }
  }
}
```

这里的说明文本属于选项语义，物理参数仍保留在程序的候选记录中。不要把模型返回的自由字符串直接拼接成 shell 命令、任意函数调用或控制报文。

### 7.2 把失败拆成覆盖、选择与交接 {#62-把失败拆成覆盖选择与交接}

<figure class="article-figure" id="fig-jev-failure-modes">
  {{< post-image src="assets/jev-failure-modes.webp" alt="三种失败分别是候选里缺少重新抓取、候选存在但选错，以及局部目标完成后没有交回规划器" >}}
  <figcaption><span class="article-figure__number">图 5</span><span class="article-figure__text"><strong>错误可能发生在选择之前或之后。</strong>左侧需要补充候选，中间需要改进选择，右侧需要改进终止与交接。三种问题不能仅用一个最终成功率定位。 <a href="assets/jev-failure-modes.webp">查看原图</a></span></figcaption>
</figure>

评测前要区分普通技能、补充观测和控制权交接。若衡量普通技能的候选覆盖，只对需要选择这类技能的状态计数；不能因为总有 `BLOCKED` 可选，就把技能缺失也记成已覆盖。

对这 $N$ 个需要普通技能的状态，令 $A_t^\star$ 为标注可接受的技能 ID 集合，交集中也只取 $C_t$ 的普通技能 ID，则覆盖率为：

$$
\mathrm{Coverage}=\frac{1}{N}\sum_t
\mathbf 1[C_t\cap A_t^\star\ne\varnothing].
$$

一步选对首先要求候选中有可接受技能，所以“选对”事件包含在“已覆盖”事件中。按条件概率展开，整体正确率就是覆盖率乘以覆盖后的选择正确率：80% 的状态有候选，即使这些状态全部选对，总体也只有 80%。多步系统仍可重新观察或重规划，因此这不是完整任务成功率上界。

交接还应单独统计：提前 `DONE`、应该 `BLOCKED` 却继续动作、目标完成后仍重复执行。记录事件原因与观测版本，比只存最终 ID 更有助于复盘。

### 7.3 状态压缩也可能把问题变成无解 {#state-bottleneck}

想象两个场景：A 中红杯在左、蓝杯在右；B 中位置互换。目标都是“取红杯”，候选都是“取左杯”或“取右杯”。若上游只输出“两只杯子可见”，那么两种场景传给 Jev 的状态、问题与选项完全相同。

<figure class="article-figure" id="fig-jev-state-bottleneck">
  {{< post-image src="assets/jev-state-bottleneck.webp" alt="两种红蓝杯位置互换的场景被压缩为相同的两只杯子可见状态，导致决策层无法区分应该选择左杯还是右杯" >}}
  <figcaption><span class="article-figure__number">图 6</span><span class="article-figure__text"><strong>状态相同，所需动作却不同。</strong>例子刻意省略颜色与位置关系，用于分析信息丢失；补充观测或保留对象关系可以改变问题条件。 <a href="assets/jev-state-bottleneck.webp">查看原图</a></span></figcaption>
</figure>

如果每次独立、等概率出现这两种场景，并且必须立即二选一，任何只读这份状态的选择器都面临相同限制。令它选择左杯的概率为 $q$，则平均正确率为：

$$
\Pr(\mathrm{correct})=\tfrac12q+\tfrac12(1-q)=\tfrac12.
$$

这里的 50% 是限定信息与动作空间下的算例，不是 Jev 实测结果。一旦允许读取颜色位置、请求新观测或交回 VLM，输入条件改变，这个上界便不再适用。

因此，一份可用状态应按决策需要保留：对象身份和关系、坐标系和单位、接触与可见性、最近动作的实际效果，以及哪些字段未知。`unknown`、未观测和已确认的 `false` 应分开；“没看到抓稳”不能自动写成“确认没有抓稳”。数字转换、计数和几何比较放在代码中，语义字段仍应保留可追溯的观测依据。

### 7.4 观测年龄与请求延迟是两个时钟 {#observation-age}

设观测采集时间为 $t_o$，请求发出时间为 $t_s$，响应到达时间为 $t_r$，准备执行时为 $t_e$。同一时间基准下：

$$
\begin{aligned}
\mathrm{ObservationAge}&=t_e-t_o,\\
\mathrm{RequestAge}&=t_e-t_s.
\end{aligned}
$$

请求年龄只从发出请求开始计时，不能覆盖此前的感知预处理、排队与候选构造。服务调用的往返耗时则是 $t_r-t_s$；若响应到达后又排队，执行时的请求年龄还要加上 $t_e-t_r$。不要把这两个量混成同一个“模型延迟”。

假设观测在 9.0 秒采集，请求在 10.125 秒发出，10.25 秒收到响应并立即准备执行：请求只经历 0.125 秒，但观测已经旧了 1.25 秒。若门控误用请求时间当作采集时间，就会把旧观测判断为新鲜。脚本分别保存观测年龄与请求年龄，并在实际准备提交时重新计算。

| 要检查的条件 | 解决的问题 | 不能替代什么 |
| --- | --- | --- |
| 观测年龄上限 | 依据是否已经过时 | 目标是否被新的感知结果推翻 |
| 请求有效期 | 从请求发出到准备提交是否超出预算 | 单次网络往返耗时与动作执行器停止条件 |
| 活动目标版本 | 回答是否还属于当前任务阶段 | 目标是否可达 |
| 候选快照版本 | ID 与参数是否仍对应同一次决策 | 实际提交动作前的约束复核 |
{.table-readable}

快照版本由调度器管理，不必等同于相机每一帧的序号。若 30 Hz 视频每来一帧就无条件废弃所有未返回请求，而决策通常超过一帧时间，系统可能永远无法执行。可以绑定一次决策快照，按其年龄、目标变更与执行前复核决定是否失效；原始帧号仍单独保存以供追溯。

物理误差也能帮助理解年龄预算。只在相对运动速度有可信上界 $v_{\max}$、测量误差不超过 $e_0$ 等假设下，目标位置误差可保守写为 $e_0+v_{\max}\Delta t$。例如误差预算 20 mm、原测量误差 5 mm、相对速度上界 100 mm/s，对应剩余时间预算 0.15 秒。这是说明参数如何关联的算例；突发运动、接触变化或错误的速度上界会使该推理失效。

### 7.5 结果返回后，还差一次提交与一次结果确认 {#execution-lifecycle}

<figure class="article-figure" id="fig-jev-execution-contract">
  {{< post-image src="assets/jev-execution-contract.webp" alt="观测和请求绑定目标及候选版本，Jev 返回后检查当前有效性；接受后执行有界动作，结果不明时先检查再重试" >}}
  <figcaption><span class="article-figure__number">图 7</span><span class="article-figure__text"><strong>从选择到执行需要明确的状态转换。</strong>执行前再次检查时效；响应超时、动作超时和结果不明分别记录。动作 ID 可帮助去重，但不能单凭一个 ID 保证物理世界中的恰好一次执行。 <a href="assets/jev-execution-contract.webp">查看原图</a></span></figcaption>
</figure>

假设一个动作已经提交，设备完成了点击或移动，但确认消息丢失。此时“没有收到成功返回”并不意味着“动作没有发生”。再次发送同一动作可能导致重复输入、额外位移或错误的状态切换。先查询实际状态，再决定补发、恢复或交接，才能将网络结果与物理结果分开。

相对地，重新请求一次 Jev 判断通常只产生新的推理费用与等待，并不会自行移动机器人；但第二次响应仍可能基于过期状态。SDK 支持重试和退避，具体预算应与本轮决策的截止时间对齐，不能把一般服务调用的重试设置直接当作控制周期。[SDK 重试说明](https://docs.typesafe.ai/sdk/python/api/retries)

因此“响应已验证”“动作已提交”“结果已观测”是三个不同状态；被拒绝的选择尚未成为实际动作。Jev-Mobile 按实际动作历史交接，并要求非幂等动作结果不明时先检查。[论文的观测绑定与历史约定](https://arxiv.org/html/2609.30186v1#S3.SS2)

## 8. 概率、confidence 与置信度路由 {#confidence-routing}

### 8.1 概率分布并不是物理成功保证 {#71-概率分布并不是物理成功保证}

第 2.2 节已经区分候选概率与 Choice confidence。进入机器人路由后，还要区分它们与“物理动作能否成功”这项事件。

官方把 `confidence` 定义为从概率分布派生的统计量。同页交互演示对三个选项使用 $(3p_{\max}-1)/2$，并明确称其为近似：最高概率为 0.9 时，演示值为 0.85。

这个演示不能被当作所有 Choice／Score 响应的服务端实现契约；集成应保留实际返回字段。它也不能被直接定义成 `max(probabilities)`，或与另一个问题的 Noul 值互换。[Confidence 文档](https://docs.typesafe.ai/confidence)

例如，当候选数 $K>1$ 时，自行定义归一化熵指标 $1-H(p)/\log K$ 可以反映集中程度，其中 $H(p)=-\sum_i p_i\log p_i$，约定 $0\log0=0$。这只是**自定义指标**，不是对 Jev 字段实现的复现。

候选只有一个时，归一化公式的分母为零，也无法借此判断该动作是否适合世界状态。模型在遗漏观测或分布变化时仍可能高度确信地犯错，故阈值应在本项目的标注数据上选择并验证。

### 8.2 一次返回多个问题，不等于得到联合动作分布 {#72-一次返回多个问题不等于得到联合动作分布}

第 2.3 节的共享前缀减少重复计算，却没有增加题目之间的联合约束。若分别询问 X、Y、Z 方向，仍须在取回三个答案后检查合成位移；例如第 4 节的两个 8 mm 合成后已超过 10 mm 总幅值。需要互斥时，可以把允许的组合定义成一个 Choice，或由程序投影到合法动作集合；后者改变了实际动作，应记录变换并重新检查有效性。三个边缘概率也不能未经假设相乘成整个运动的成功概率。

官方列出的 Jev 1.13 局限包括算术、计数、时间比较、复杂间接推理和跨问题结构一致性。工程上将这些精确计算放在程序内，并用直接、边界清楚的语义描述提问。[版本局限说明](https://docs.typesafe.ai/model-jaggedness/jev-1.13)

### 8.3 置信门控应与观测门控串起来 {#73-置信门控应与观测门控串起来}

一种可检验的处理顺序是：

1. 检查时钟与活动目标；目标已变更时，旧响应交回规划处理。
2. 观测过期或快照不匹配时重新观测；请求超过有效期时，记录过期并进入恢复路径。
3. 返回类型、ID、概率或 confidence 无效时拒绝响应；非有限数值不能进入动作判断。
4. `BLOCKED` 交回规划；`DONE` 先验证局部终止条件；读取型 `observe` 请求补充观测。
5. 普通候选同时通过独立执行条件与经验证的置信度阈值，才允许提交；模型概率不能覆盖约束。
6. 执行后观察物体与任务进度，限制重复次数，避免一直“很确信地原地尝试”。

置信度路由是 TypeSafe 文档支持的用法，但阈值与机器人恢复策略是集成者的设计，不是已经由 Jev 自动保证的行为。[路由模式](https://docs.typesafe.ai/patterns/confidence-routing)

### 8.4 怎样选择阈值：同时报告覆盖与错误 {#74-怎样选择阈值同时报告覆盖与错误 data-short-id="section-8-4"}

取 $N$ 条一步决策记录，$y_i\in\{0,1\}$ 是人工或独立验证器标注的选择正确性，$c_i$ 是返回的 confidence。阈值 $\tau$ 将记录分成接受与拒绝两组，指标为：

$$
\mathrm{AcceptRate}(\tau)=\frac{1}{N}\sum_i\mathbf 1[c_i\ge\tau],
$$

$$
\mathrm{SelectiveError}(\tau)=
\frac{\sum_i\mathbf 1[c_i\ge\tau](1-y_i)}
{\sum_i\mathbf 1[c_i\ge\tau]}.
$$

第一式以全部 $N$ 条为分母，第二式只以接受记录为分母；$1-y_i$ 数错误。无人接受时第二式未定义，不能填零。阈值改变了交给低层与上层的任务分配，应在验证集选择，再固定到测试集，同时比较错误与成本。

此外，要明确标注的是“选项语义正确”还是“执行后成功”。两种标签对应不同问题；第一种校准得好，仍不能证明接触控制可靠。

### 8.5 一个可以手算的阈值反例 {#routing-counterexample}

下面用 **200 条人为构造的记录**说明阈值选择，不代表 Jev、VLM 或任何机器人的测量表现。每条记录包含唯一 ID、分组、用于路由的分数和“所选动作是否可接受”的布尔标签。为避免混淆 API 字段，脚本将这个人为分数命名为 `routing_score`。

| 路由分数 | 合成验证组：正确 / 总数 | 合成留出组：正确 / 总数 | 合成分布变化组：正确 / 总数 |
| --- | ---: | ---: | ---: |
| 0.95 | 10 / 10 | 19 / 20 | 12 / 20 |
| 0.85 | 9 / 10 | 17 / 20 | 18 / 20 |
| 0.65 | 7 / 10 | 14 / 20 | 15 / 20 |
| 0.45 | 5 / 10 | 10 / 20 | 10 / 20 |
{.table-readable}

选阈值时只查看验证组。预先固定候选阈值为 0、0.6、0.8、0.9、1；要求至少接受 10 条，且**样本内**错误率不超过 5%，在满足条件的阈值中选接受数量最多的一个。结果是 **0.8**：验证组接受 20 条，其中错 1 条。阈值 0.9 虽然在验证组零错误，却只接受 10 条；阈值 1 没人通过，不满足最小数量条件。

把这个阈值冻结后，留出组接受 40 条、错 4 条，错误率为 **10%**；分布变化组接受 40 条、错 10 条，错误率为 **25%**。若再把后者阈值提高到 0.9，只留下最高分段的 20 条，却有 8 条错误，错误率反而升到 **40%**。因此，阈值本身没有“越高越可靠”的数学保证，可靠性依赖分数与真实标签的关系。

<div class="blog-experiment" id="try-routing" tabindex="-1">

{{< jev-routing-lab id="jev-routing-lab-4" >}}

</div>

<figure class="article-figure" id="fig-jev-routing-tradeoff">
  {{< post-image src="assets/routing-tradeoff.png" alt="固定合成记录中的路由阈值与接受部分错误率，以及接受率与平均调用费用；分布变化组在阈值提高时可能出现更高错误率" >}}
  <figcaption><span class="article-figure__number">图 8</span><span class="article-figure__text"><strong>阈值同时改变错误与调用分配。</strong>左图用颜色、点标记与线型区分分组，只连接预先指定阈值的算例点；阈值为 1 时错误率未定义。右图使用选择器 1、上层 20 的任意费用单位。全部数据由表中计数展开，不是模型实验。 <a href="assets/routing-tradeoff.png">查看原图</a></span></figcaption>
</figure>

这里的分组是为了演示“先选阈值、再检查”的协议，并不具有随机抽样的统计代表性。真实实验还应按任务、环境或轨迹划分，避免同一轨迹相邻帧跨进训练、验证和测试集合。看到测试结果后调整阈值，会让该测试集参与选择，需再用新的留出数据评估。

样本内 5% 也不等于真实风险已被证明低于 5%。作为另一个独立算例，若**固定规则下的 20 次独立同分布伯努利试验**恰有 1 次错误，95% Wilson 区间约为 **0.9%–23.6%**，远宽于一个点估计。这个区间演算不能套成上述构造记录的统计结论，也不能忽略阈值筛选或轨迹内相关性。[Wilson 区间定义](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

### 8.6 校准、区分能力与成本还要分别检查 {#calibration-and-cost}

若 $q_i$ 明确表示某个二元事件发生的概率，才能问“报 0.9 的那组事件是否约有 90% 发生”。对 $N$ 条记录，用实际标签 $y_i\in\{0,1\}$ 计算二元 Brier：

$$
\mathrm{Brier}=\frac1N\sum_i(q_i-y_i)^2.
$$

再固定一个条件：$Y$ 是尚未观测的二元结果，发生概率为 $p$，模型报出的概率为 $q$。按 $Y=1$ 与 $Y=0$ 两种情况展开：

$$
\begin{aligned}
\mathbb E[(q-Y)^2]&=p(q-1)^2\\
&\quad+(1-p)q^2\\
&=(q-p)^2+p(1-p).
\end{aligned}
$$

因此期望平方误差在 $q=p$ 处最小。这个推导说明概率评分的意义，**不是 Jev RLCD 的公开损失函数**。如果输出仅是路由分数或分布集中度，先在保留数据上定义并验证“分数 → 事件概率”的映射；不能只因数值位于 0–1 就直接赋予成功概率含义。

按预测概率分箱后，可用各箱平均概率与事件频率之差观察校准；期望校准误差（Expected Calibration Error，ECE）把这些绝对差按箱内样本占比加权。分箱方式与样本量会影响估计，报告时应保留定义。[校准与 ECE 的讨论](https://proceedings.mlr.press/v70/guo17a.html)

一个独立的构造反例是：20 条二元事件全报 0.9，其中 18 条为真。放在一起时，单箱 ECE 为 0，Brier 为 0.09；但若 A 类 10 条全部为真、B 类 10 条只有 8 条为真，两个子组各自的概率偏差都是 0.1。总体数字掩盖了子组差异，而且统一报 0.9 也没有区分哪一条更容易出错。机器人评估因此还要按技能、遮挡、接触阶段等切片，观察接受率与错误是否集中在特定条件。

再看调用费用。设接受比例为 $a$，每条先调用选择器需 $C_f$，被拒绝后调用上层需 $C_s$，暂不计执行与重试，则：

$$
\bar C=C_f+(1-a)C_s.
$$

相对于每条直接交给上层的费用 $C_s>0$，节省费用要求 $a>C_f/C_s$。取图中的 $C_f=1,C_s=20$，接受一半时平均费用为 11；完全不接受时却为 21，比直接交上层更贵。若上层也只花 1 单位，接受一半会花 1.5 单位，同样没有节省。

这只是一层路由的调用账本。它没有假设上层必然正确，也没有把低层错误造成的恢复成本算进去；机器人最终是否划算，仍要用包含失败、动作时长与重试的完整任务记录判断。

## 9. 可运行练习：离线检查响应是否能进入执行 {#lab}

下载 [decision_gate.py](decision_gate.py)，用 Python 3.10+ 标准库运行：

```bash
python -B decision_gate.py
```

脚本使用合成响应，不连接 API、不调用机器人。它检查候选分布、观测绑定、过期响应、门控条件及 `DONE` / `BLOCKED`，并重算前文的费用降幅、分层账本与独立统计算例。程序中的阈值与时间限制是测试夹具，不是推荐的真机参数。

也可以下载 [完整离线练习包](jev-decision-lab.zip)，包含两个脚本、[运行说明](README.txt)、固定数据与结果曲线。

在该实现中，请求包装层记录观测 ID、目标版本、观测采集时刻、请求时刻与不可变候选集合；这些不是假装由 Jev 自动返回的字段。返回的 `choice`、`probabilities` 和 `confidence` 才是被检查的 Choice 答案。时间差使用同一个单调时钟基准，不能混用另一台机器的墙上时钟。脚本不会在模型返回非法 ID 时偷偷换成“看起来最接近”的技能。

真实 API 把各题答案放在响应的 `answers` 中，按问题名对应；例如前面的 `next_action` 对应 `answers["next_action"]`。离线脚本接收的是这一题的答案对象，完整响应的 `model` 与 `usage` 则另行用于版本和费用记录。[响应字段定义](https://api.typesafe.ai/openapi.json)

| 自检场景 | 预期结果 |
| --- | --- |
| 合法候选、观测新鲜、条件通过 | 返回可执行 ID |
| ID 不存在、概率键不全、分布不归一或含 NaN | 拒绝无效响应 |
| 最高概率很高，但 confidence 没达到阈值 | 交回上层，不用最高概率替代 confidence |
| 请求只花 125 ms，但观测已经旧了 1.25 秒 | 按观测年龄拒绝，重新观测 |
| 观测仍新鲜，但服务请求超过本轮预算 | 记录请求过期，交给调用方恢复 |
| 目标版本改变或提交前排队过久 | 重新规划或重新观测 |
| 独立执行条件拒绝 | 不执行普通动作 |
| `DONE`，但局部终止条件未通过 | 重新检查目标 |
| `BLOCKED` | 交回规划器 |
{.table-readable}

这些检查验证的是**接口边界与程序行为**，不验证 Jev 的判断准确率，更不构成机器人安全系统认证。实际集成还需在控制器提交动作的原子边界重新检查时效，避免“检查完以后、执行以前”环境已经改变。

脚本还采用一条明确的严格策略：若所选 ID 的概率低于另一选项，便将响应记为无效；它不会擅自改成 `argmax` 再执行。这是示例门控的保守设计。社区项目曾记录返回 ID 与最高概率项不一致的案例，其处理是保存原始选择并记录差异；实际集成应核对服务契约并确定自己的处理方式。[社区接口观察记录](https://github.com/FBddcz/embodied-jev/blob/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e/docs/JEV_EVALUATION.md)

脚本中的 `observe` 仅表示重新读取传感器，不包含移动相机。主动调整相机或机械臂属于物理动作，应经过对应的执行检查，不能借用读取分支绕过约束。`execute:approach` 也只是输出字符串，程序不会据此调用设备。

阈值实验由 [routing_lab.py](routing_lab.py) 复现；核心计算同样只需标准库：

```bash
python -B routing_lab.py --output routing-results.json \
  --samples routing-fixtures.json --csv routing-fixtures.csv
```

若需要重画图，在已有 Matplotlib 环境中再加 `--figure routing-tradeoff.png`。脚本检查分组计数、仅用验证组选择阈值、无人接受时的未定义错误率、成本累计和子组校准反例。可以对照 [JSON 结果](assets/routing-results.json)、[逐条记录](assets/routing-fixtures.json)与 [CSV 数据](assets/routing-fixtures.csv)；所有合成标签由源码公开定义，没有付费模型调用。

## 10. 怎样做有解释力的消融实验 {#evaluation}

如果目标是判断 Jev 能否改善自己的系统，应先冻结感知、候选和执行器，再替换选择模块。以下是一套可执行的比较顺序。

| 对照 | 固定什么 | 能回答的问题 |
| --- | --- | --- |
| 规则选择器 vs Jev | 相同状态、候选与执行器 | 任务是否真的需要语义判断 |
| 同一分层架构下的小模型 / VLM vs Jev | 相同局部目标、历史与调用预算 | 选择模型本身贡献多少 |
| 同一选择器，粗技能 vs 细粒度方向 | 感知与任务集合 | 动作粒度怎样改变效率与成功率 |
| 有无置信度交接 | 相同阈值选择流程与测试集 | 上层调用节省是否导致错误累积 |
| 有无物体进度反馈 | 相同可用传感器和动作接口 | “手在动、任务不进展”能否被发现 |
| 完整状态 vs 受控遮挡 / 延迟 / 噪声 | 相同任务、候选生成器与扰动规则 | 表现受感知质量影响多大 |
{.table-readable}

各组使用配对初态，并固定模型、候选与执行协议；调用、尾延迟、失败和重试费用都进入任务统计。

### 10.1 离线回放能隔离判断，闭环评估才能观察后果 {#91-离线回放能隔离判断闭环评估才能观察后果}

离线比较时，把同一份观测、局部目标与候选快照交给不同选择器，检查它们选了什么。这样容易隔离模型判断，也能针对遮挡、缺项和过期响应构造反例。但记录中的下一帧来自原来执行过的动作，不一定是新选择器采取另一个动作后会到达的状态。不能把“换个 ID 后继续播放原视频”当作新的真实闭环轨迹。

闭环比较则从配对初态分别运行，各系统执行不同动作后，可以到达不同状态。此时最终成功率、恢复次数与任务费用都有意义，但结果同时包含状态分布变化。两类实验互相补充：先用固定状态定位候选或选择问题，再用闭环判断改进是否真的帮助任务。

可以增加三项接口扰动：保持物理意义不变，只交换候选顺序、重新命名不含语义的 ID，或用等价句改写选项。若输出对这些变化非常敏感，说明接口表述影响很大。每次必须保留 ID 到实际技能的映射，不能把一次重命名误算成选择了另一个物理动作。

汇总时先按候选缺失、选择错误、时效拒绝和交接错误归因。未执行不一定表示模型选错，被拒绝请求的费用也仍属于任务成本。

### 10.2 任务、轨迹与单步记录应有不同统计单位 {#92-任务轨迹与单步记录应有不同统计单位}

一个长任务产生很多相邻步骤，不等于获得同样数量的独立任务样本。建议同时保存任务级完成结果与步骤级选择记录，明确分母；划分数据时优先按完整轨迹或环境分组。同初态配对比较，还应保留哪一对任务两者都成功、只有一方成功或两者都失败，而不只报告总体均值。

单步正确率也不能直接换算成长任务成功率。作一个独立算例：任务固定 20 步，只有全部选对才成功，任一步错误都不可恢复。

若各步相互独立且正确率均为 95%，成功概率是 $0.95^{20}\approx35.8\%$；若每个任务要么全部选对、要么全部选错，并有 95% 的任务全部选对，则各步正确率仍是 95%，任务成功率却是 95%。两组相同的单步数字，对应不同的错误相关性。真实机器人还可能恢复，因此应测完整闭环，不能直接套这两个算例。

延迟至少区分一次请求、一次完整决策、一次技能和整个任务。重试等待应进入实际经历的请求或决策延迟；超时按单独的失败/删失记录保留，不要丢掉以后再计算一个更漂亮的 p95。尾延迟的估计同样依赖样本数，十几次调用无法支持精确稳定的高分位结论。

### 10.3 费用按尝试记账，再按问题汇总 {#93-费用按尝试记账再按问题汇总}

成本也建议同时保留两种量：

$$
\begin{aligned}
\text{成功轨迹条件均价}&=
\frac{\sum_{i:y_i=1}C_i}{\sum_i y_i},\\
\text{全部尝试的每成功成本}&=
\frac{\sum_i C_i}{\sum_i y_i}.
\end{aligned}
$$

这里 $y_i$ 表示**整次任务**是否成功，与上一节一步标签的统计层次不同。例如三次尝试费用是 \$0.1、0.2、0.6，前两次成功，条件均价是 \$0.15，包含失败的每成功成本是 \$0.45。二者回答不同问题；成功数为零时都不能给出有限的“每成功成本”。

## 11. 与行为树、VLA 动作头和后续研究怎样连接 {#10-与行为树vla-动作头和后续研究怎样连接}

### 11.1 行为树负责生命周期，Jev 负责一次有限选择 {#behavior-tree-integration}

行为树可以管理任务顺序、条件检查、超时与恢复，Jev 成为某个有限选择节点。模型输出映射到已有分支，叶节点继续报告运行、成功或失败。模型的 `DONE` 应经过局部条件验证后再映射为成功，不能直接跳过父节点的完成条件。

异步行为节点启动操作后先返回 `RUNNING`，之后的 tick 检查进度；收到停止请求时还需要相应的取消处理。BehaviorTree.CPP 的文档强调不要让长时间阻塞的 tick 卡住整棵树。[异步动作节点](https://behaviortree.dev/docs/guides/asynchronous_nodes/)

据此设计 Jev 节点时，可以让**一次启动对应一次请求**，而不是每次 tick 都发请求。以下时序只是集成算例：

| 时刻 / ms | 发生什么 | 调度器的处理 |
| --- | --- | --- |
| 0 | 当前局部目标为“接近把手”，绑定一次观测并请求选择 | 保存目标版本与请求 ID，节点返回 `RUNNING` |
| 20、40、60 | 行为树继续 tick，请求还没完成 | 检查取消、超时与已有 future，不重复调用 |
| 80 | 上层发现对象识别有误，切换局部目标 | 旧目标版本失效；尝试取消旧请求 |
| 140 | 旧请求仍然返回“向前接近” | 即使置信度很高，也丢弃旧目标的响应 |
| 160 | 新观测和新目标已准备好 | 发出新的请求，使用新的绑定关系 |
{.table-readable}

取消本地等待不一定能撤回远端已经进行的推理，所以“发过取消”不能代替版本检查。若物理动作已经提交，任务切换还要按控制器协议停止或等待，并确认实际状态；不能只清空 Python 对象，就假设机器人也停下来了。

### 11.2 用可观测进度限制局部循环 {#progress-and-handoff}

“向前移动成功”通常只说明动作接口执行完毕。对于推门任务，还需要看门的角度或位置是否变化；对于抓取，还需要看物体是否随夹爪稳定运动。这些任务效果可以成为回到上层的条件，而不是一律由 Jev 从自己的上次回答中推断。

例如，给局部委派设置有限时间、动作次数和无进展次数；每次动作后更新实际观测。当达到预算或连续没有可测进展时，结束委派并交回规划。进度阈值应结合传感器误差和任务含义，不能把测量噪声当作正向进展，也不能仅用动作次数认定任务完成。

交接给规划器的是局部目标、实际动作、最后有效观测与进度依据；未提交选择仍留在决策日志中。这样才能区分抓取失败、候选缺失与执行结果不明。

### 11.3 与连续策略、主动感知及候选学习组合 {#103-与连续策略主动感知及候选学习组合}

**与 VLA 连接**：Jev 可以选择任务阶段或已定义技能，而技能内部使用 VLA 策略。若 VLA 已能稳定直接闭环，额外加入选择层会增加状态压缩与交接误差，是否值得需由对照实验决定。Flow Matching 解决连续动作分布的生成问题；类型化选择解决有限选项的判断问题，它们可以组合，但不是彼此的替代实现。

**与主动感知连接**：把“移动相机”“等待遮挡消失”“重新识别对象”做成明确候选，可让不确定性触发信息获取。是否真的减少后续错误，仍应比较总完成时间，不能只看某次选择的 confidence 提升。

**与学习型候选生成连接**：当主要失败来自覆盖不足时，可以改进技能库、可达性估计或候选生成模型，再重新测选择器。这样形成“生成候选—选择—执行—验证”的可拆解流程，也能知道优化发生在哪一层。

### 11.4 对照 SayCan：有助于任务与能够完成是两种依据 {#saycan-comparison}

2022 年的 SayCan 已经研究如何让语言模型选择机器人技能：语言侧评估技能与指令的关联，技能对应的价值函数提供当前状态下的执行可行性，两类分数共同参与选择。[SayCan 项目与方法说明](https://say-can.github.io/)

用简化记号表示，若技能的语言描述为 $l$，任务为 $g$，已有步骤为 $h$，当前状态为 $s$，其选择分数结合语言项与技能价值项：

$$
\mathrm{score}(l)=p_{\mathrm{LM}}(l\mid g,h)\,V_l(s).
$$

前一项回答“这项技能是否有助于当前指令”，后一项提供“这项技能在当前状态下能否成功”的依据。例如需要海绵清理桌面，但海绵还未找到，任务语义可能偏向抓取，而执行可行性会推动系统先寻找。这两项的来源与评估目标不同。

Jev 的 Choice 可以承担有限候选中的语义选择，但返回的概率并没有自动附带一个从机器人交互数据学得的技能价值函数。若研究两者的组合，应明确哪些可行性依据进入状态、哪些条件在程序中检查，再固定技能库和执行器做对照。语言判断、可行性估计和真实完成结果分别记录，才能定位收益来自哪一层。

## 候选 2 还在，为什么不能照旧执行？ {#worked-case}

设第一帧候选列表依次是杯子、碗、盘子，模型选择第 2 项。等待响应期间，检测器刷新了列表，新顺序变成碗、杯子、盘子。返回值仍是合法编号，直接查新列表却会选中杯子。

把请求对应的帧号和候选快照一起保存。收到响应后，先在旧快照中还原选中的物体，再用当前观测复核身份和可操作性。若关联不可靠，就重新请求。只校验编号范围抓不到这种错配。

## 阅读自测与验收

### 输出格式、执行结果与成本 {#review-1}

<details class="blog-question">
<summary>1. Jev 或 OneJev 会直接输出机器人轨迹吗？</summary>

不会。TypeSafe Jev 本文版本读取文字状态，OneJev 可读取媒体，两者都返回类型化判断，物理轨迹由执行模块实现。

[回看三种类型化输出](#11-三种输出并不等价)

</details>

<details class="blog-question">
<summary>2. 类型化输出是否意味着动作一定正确？</summary>

类型只约束了输出格式。假设正确的抓取方式根本没被列为选项，模型即使完全遵守格式，也只能从有缺陷的候选中选择。

[回看结构与判断的区别](#12-结构正确与判断正确是两件事)

</details>

<details class="blog-question">
<summary>3. 70–500 ms 能直接证明 2–14 Hz 机器人闭环吗？</summary>

取请求时间的倒数得到每秒约 2 到 14 次请求的量级。完整循环还包括感知、排队、执行和反馈。应另存观测到执行的总耗时分布，特别检查高分位延迟。

[回看请求耗时和控制频率](#22-214-hz只是特定延迟的倒数)

</details>

<details class="blog-question">
<summary>4. Jev-Mobile 的 73.4% 是否统计了全部失败尝试？</summary>

该数字由成功轨迹平均模型费用计算，不能当成包含失败的每成功成本。

[回看成功轨迹的费用分母](#43-79327-与-734-的分母)

</details>

<details class="blog-question">
<summary>5. confidence 可以直接用最高选项概率代替吗？</summary>

要保留两个字段。在文中的 OneJev 三选一例子里，最高概率为 0.8，按均匀基准缩放后 `confidence` 为 0.7。换一个选项数后，同样的最高概率还可能得到不同的分数。

[回看概率字段的含义](#71-概率分布并不是物理成功保证)

</details>

<details class="blog-question">
<summary>6. 局部动作方向全部正确，任务就会成功吗？</summary>

局部方向只回答下一小步往哪走。例如夹爪沿正确方向移动时，物体可能已经滑脱。检查任务进度要同时看物体状态和目标是否达成。

[回看局部决策与可观测进度](#progress-and-handoff)

</details>

### 观测是否新鲜，阈值是否有效 {#review-7}

<details class="blog-question">
<summary>7. 脚本通过是否证明 Jev 已完成真机验证？</summary>

这组脚本只在离线输入上检查协议和路由。它可以发现无效候选或过期观测被误接收，无法测出真实相机延迟、执行误差和任务成功率。

[回看离线检查的范围](#lab)

</details>

<details class="blog-question">
<summary>8. 请求只用 125 ms，观测就一定新鲜吗？</summary>

假设画面先排队 300 ms，请求又花了 125 ms，结果返回时这帧画面就至少已有 425 ms 历史。还要计入从返回到动作实际使用的等待。

[回看观测年龄的起点](#observation-age)

</details>

<details class="blog-question">
<summary>9. 阈值提高，接受部分的错误率一定降低吗？</summary>

不保证。假设分数 0.8 的九条决策都正确，唯一分数 0.9 的决策却错了。把门槛从 0.8 提到 0.9，接受集的错误率会从 10% 升到 100%。

[回看阈值反例](#routing-counterexample)

</details>

<details class="blog-question">
<summary>10. 没有任何样本通过阈值，可以把被接受样本的错误率记为零吗？</summary>

这时接受数为零，条件错误率的分母也是零，应报告为未定义。若输入样本数非零，覆盖率则是 0%，两项要同时展示。

[回看覆盖率与条件错误率](#section-8-4)

</details>

<details class="blog-question">
<summary>11. 总体 ECE 为零能证明每个技能都校准吗？</summary>

假设两个技能都报 80% 置信度，样本数相同，实际正确率却分别是 100% 和 60%。混在一个分箱中恰好得到 80%，分技能看各偏差 20 个百分点。还要另查分数能否区分对错。

[回看校准与区分能力](#calibration-and-cost)

</details>

<details class="blog-question">
<summary>12. 行为树每次 tick 都要重新调用 Jev 吗？</summary>

不需要。等待中的异步节点检查已有请求，目标改变后拒绝旧响应。

[回看行为树的运行状态](#behavior-tree-integration)

</details>

### 模型版本与多问题推理 {#review-13}

<details class="blog-question">
<summary>13. OneJev 的 API 与 TypeSafe 兼容，意味着二者权重相同吗？</summary>

接口兼容只说明两边可以使用相近的调用方式。要判断权重是否相同，需要另核对模型来源、版本和文件校验值，训练配方还需独立记录。

[回看模型、项目和运行时](#onejev-model-and-engine)

</details>

<details class="blog-question">
<summary>14. OneJev1.6-0.8B 与 Flide 0.1.7 是同一种版本号吗？</summary>

不是。前者指定模型，后者指定推理引擎，还应记录权重 revision。

[回看模型、项目和运行时](#onejev-model-and-engine)

</details>

<details class="blog-question">
<summary>15. 三选一分布为 (0.8, 0.1, 0.1)，Choice confidence 就是 0.8 吗？</summary>

该实现先减去三选一均匀基线，再除以从基线到 1 的区间长度。`(0.8 − 1/3) / (1 − 1/3) = 0.7`。最高选项概率仍是 0.8。

[回看选择题的置信度公式](#onejev-probability-readout)

</details>

<details class="blog-question">
<summary>16. “一次前向”意味着多问题请求只有一次底层网络调用吗？</summary>

不意味着。实际引擎可以使用共享前缀、分支与不同执行路径。

[回看多问题请求的网络调用](#onejev-state-forking)

</details>

<details class="blog-question">
<summary>17. 公开的 100 条数据能作为独立测试集吗？</summary>

这 100 条来自训练数据，可以用来发现字段缺失或图像路径错误。要报告泛化能力，应另外划出与训练样本隔离的评测集，防止同一任务片段跨集合重复。

[回看公开微调样本](#onejev-data-and-evaluation)

</details>

### 训练数据、校准和响应验收 {#review-18}

<details class="blog-question">
<summary>18. 公开的 94,707 条数据足以完整复现 OneJev 1.6 吗？</summary>

不能据此断言。1.6 模型卡描述更大训练集和三次微调权重平均。

[回看训练配方与权重来源](#onejev-training)

</details>

<details class="blog-question">
<summary>19. 温度校准能补出缺失的正确动作吗？</summary>

不能。正温度改变分布尖锐程度，不改变既有 logits 的排序或候选集合。

[回看覆盖失败与选择失败](#62-把失败拆成覆盖选择与交接)

</details>

<details class="blog-question">
<summary>20. 十题请求用 51 ms，意味着每题 5.1 ms 即可返回吗？</summary>

整次请求在 51 ms 后返回。平均分到十题，每题摊销成本是 5.1 ms。依赖其中一项判断的执行者仍要等到响应实际返回。

[回看请求延迟和摊销成本](#onejev-results)

</details>

<details class="blog-question">
<summary>21. 四选一最高概率同样是 0.8，confidence 也会是 0.7 吗？</summary>

四选一的基线是 0.25，代入得到 `(0.8 − 0.25) / 0.75 ≈ 0.733333`。候选数量变化时要一起保存完整分布和选项数。

[回看随候选数变化的基线](#onejev-probability-readout)

</details>

<details class="blog-question">
<summary>22. 保存响应并成功读取字段，是否意味着动作可以执行？</summary>

不意味着。字段读取与完整响应校验、观测版本检查和动作前条件是不同步骤。

[回看响应返回后的执行检查](#execution-lifecycle)

</details>

**动手验收** 回放一次类型化决策，保留候选、原始概率、置信度、观测年龄和实际效果。分别计算覆盖率、被接受样本的错误率和包含失败尝试的每成功成本。

## 资料与继续阅读

- [OneJev 固定版本][onejev-repo]、[1.6 模型卡][onejev-model]与 [Flide][flide-repo]：分别核对模型、推理格式和服务版本。
- [Jev-Mobile 论文](https://arxiv.org/abs/2609.30186)：优先阅读方法、表 1 和限制，区分系统比较与模型消融。
- [TypeSafe 文档](https://docs.typesafe.ai/introduction)：检查当前模型版本、类型接口与返回值；上线前重新核对，避免依赖易变默认值。
- [embodied-jev 固定版本](https://github.com/FBddcz/embodied-jev/tree/f08de2e4e20d6cd69fea9c57ac1062c3ef510f1e)：结合结果、失败轨迹和费用记录阅读。
- [VLA 演进与 Flow Matching](../vla-evolution/)：理解连续动作生成与动作块执行。
- [实时动作块执行](../real-time-chunking/)：进一步区分模型延迟、观测时效和控制频率。
- [机器人滤波与状态估计](../../robotics/control/robot-filters/)：分析结构化状态的噪声、滞后与几何含义。

[onejev-repo]: https://github.com/OmniJev/OneJev/tree/d18d82243d82062af9c6c1bed999eaec5f39cbe0
[onejev-model]: https://huggingface.co/OmniJev/OneJev1.6-0.8B/blob/c89933c277629b707895bff752c61d2b0664c85e/README.md
[onejev-prompt]: https://github.com/OmniJev/Flide/blob/ea93bfaf8e8109aad444d9f548957a519212a70a/plugins/onejev/flide_onejev/prompt.py
[onejev-format]: https://github.com/OmniJev/Flide/blob/ea93bfaf8e8109aad444d9f548957a519212a70a/plugins/onejev/flide_onejev/format.py
[onejev-answers]: https://github.com/OmniJev/Flide/blob/ea93bfaf8e8109aad444d9f548957a519212a70a/flide/api/answers.py
[flide-repo]: https://github.com/OmniJev/Flide/tree/ea93bfaf8e8109aad444d9f548957a519212a70a
[onejev-media]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/qev/media.py
[onejev-gguf]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/qev/llamacpp.py
[onejev-training-code]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/train/sft.py
[onejev-training-common]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/train/common.py
[onejev-calibration]: https://github.com/OmniJev/Flide/blob/ea93bfaf8e8109aad444d9f548957a519212a70a/plugins/onejev/flide_onejev/calibrate.py
[onejev-train-config]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/train/configs/onejev_4b_full.yaml
[onejev-data]: https://huggingface.co/datasets/OmniJev/OneJev-Data/blob/1028292856b8bc3029e4e423df78d0637c735dc0/README.md
[onejev-speed]: https://github.com/OmniJev/OneJev/blob/d18d82243d82062af9c6c1bed999eaec5f39cbe0/assets/speed.svg
