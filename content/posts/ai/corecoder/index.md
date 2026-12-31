---
title: "CoreCoder 源码导读：一个 Python 编程智能体怎样读文件、改代码和运行测试"
date: 2026-12-01
lastmod: 2026-12-27
draft: false
tags: ["CoreCoder", "LLM Agents", "Agent Harness", "Python", "CLI"]
categories: ["人工智能"]
authors: ["chase"]
summary: "沿一条 Fibonacci 指令读懂 CoreCoder 的主循环，用 pytest 核对九组编辑的结果，再追踪长日志和断流重试中模型实际拿到的消息。"
description: "沿一条 Fibonacci 指令读懂 CoreCoder 的主循环，用 pytest 核对九组编辑的结果，再追踪长日志和断流重试中模型实际拿到的消息。"
contentLanguage: "zh-CN"
toc: true
imageZoom: true
images: ["assets/request-history.webp"]
reading_prerequisites: "Python 函数与 JSON。离线练习需要 Git 和 Python 3.10 以上版本。"
reading_focus: "对照工具回执、工作区文件和 Git 差异，判断一次修改是否已经完成。"
related_posts:
  - "/posts/ai/pyrua-lean"
  - "/posts/ai/rrsi"
---

终端显示 `tool: bash(...pytest...)` 时，测试跑过了吗？CoreCoder 在执行命令**之前**就打印这行提示。

<!-- reading-guide -->

接下来，用户可能拒绝调用，pytest 可能找不到用例，也可能真的测出一个错误。三种情况都会产生工具回执，但下一步该做的事完全不同。[演示终端的输出位置][demo] · [工具分发顺序][dispatch]

CoreCoder（原名 NanoCoder）是 Yufeng He 用 Python 写的开源终端编程智能体，采用 MIT 许可证。读者可以替换模型、单步调试一次工具调用，或给它接入新工具。本文固定到 2026 年 12 月 1 日的提交 `3082637`，包元数据为 `0.29.0`。

这个快照的 `corecoder/` 目录有 26 个 Python 文件，合计 3,892 行，含空行和注释。测试与文档另计。[固定版本源码][repo] · [包配置][package] · [许可证][license]

第一次接触编程智能体，可以先跑离线演示，再在第四次模型调用上设断点，读出真正的 pytest 输出。[安装与复跑](#demo) · [消息轨迹与断点](#trace)

也可以从一个具体问题开始读。

- 测试失败后，哪条消息会让它回头读代码？[比较四种测试回执](#feedback)
- 工具显示编辑成功，为什么坏掉的测试反而更多了？[重放九次编辑](#edit-lab)
- 昨天的报错还保存在会话里，为什么今天续聊只看得到失败数？[跟踪同一条断言](#retention)

## 1. 五分钟跑通离线演示 {#demo}

下面的命令适用于 Linux 或 macOS 的 shell。在单独的虚拟环境中安装开发依赖，因为演示内部会调用 `python -m pytest`。安装需要联网，演示本身可以离线运行。也可以直接在浏览器里切换下文的编辑实验。[安装配置][package] · [命令行入口][cli]

```bash
git clone https://github.com/he-yufeng/CoreCoder.git
cd CoreCoder
git checkout --detach 3082637e2a91abf0dafe4891033d924f52b21506
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' 'pytest==8.4.2' 'openai==3.61.0'
corecoder --demo
```

这里固定了两个直接影响实验输出的依赖。pytest 负责运行生成的测试，OpenAI Python SDK 负责把服务端的响应流交给 CoreCoder。仓库给这两项设置了版本下限。上面的组合已在 Linux 的 Python 3.10.0 和 3.12.14 环境中分别通过文末的 38 项测试。第 6 节会更换 SDK 来比较同一次断线。[依赖声明][package] · [对照两套 SDK](#stream-replay)

演示结束时，终端会打印 `workspace kept at ...`。生成的两个文件留在这个目录里，两次内置写入也各自登记了一个文件检查点。进入它给出的目录，再运行 `python -m pytest -q test_fib.py`。

这个版本只定义了**一个测试函数，里面有三个断言**，分别检查 `fib(0) == 0`、`fib(1) == 1` 和 `fib(10) == 55`。本文在独立环境中复跑得到 `1 passed`。

在临时目录把最后一个期望值改为 54 再跑一次，pytest 会指出实际得到的 55。演示屏幕上的结束语预先写在脚本里，真正的 pytest 输出保存在工具消息中。[演示及其生成文件][demo]

**接真实模型时**，从要分析的项目目录启动 `corecoder`。默认后端使用 OpenAI 兼容的聊天接口，所选端点和模型需要支持流式输出与工具调用。

将服务商的密钥设为 `CORECODER_API_KEY`，用 `CORECODER_MODEL` 指定模型 ID，自建或第三方端点再设 `OPENAI_BASE_URL`。单次只读任务可以用下面的命令。需要其他协议时，仓库还提供可选的 `litellm` 安装项，配合 `CORECODER_PROVIDER=litellm` 选择后端。[配置读取][config] · [两种后端][llm]

```bash
corecoder -p '阅读 pyproject.toml，指出 corecoder 命令由哪个 Python 函数启动，并给出依据。'
```

## 2. 跟踪一条请求的四次模型返回 {#trace}

命令 `corecoder` 从 `cli.py:main` 进入。普通交互模式会组装模型客户端、工具集合、授权对象和钩子，再调用 `Agent.chat()`。离线演示从同一命令行入口提前分支，创建 `ScriptedLLM`，依次取出预设的四个回答。

它和真实模型共用后面的 `Agent.chat()` 与工具实现。下表中可以逐项检查的回执，都来自这部分共用代码。[主循环][agent] · [演示的四次返回][demo]

| 模型本轮给出什么 | Python 端实际执行什么 | 下一轮可用的证据 |
| --- | --- | --- |
| `c1` 请求 `write_file` | 创建 `fib.py`，写入迭代实现 | 与 `c1` 配对的写入回执 |
| `c2` 请求 `write_file` | 创建 `test_fib.py`，写入三个断言 | 与 `c2` 配对的写入回执 |
| `c3` 请求 `bash` | 在同一目录启动 pytest | 与 `c3` 配对的命令输出，失败时附非零退出码 |
| 返回一段普通文本 | 把结束语追加到历史，本次 `chat()` 返回 | 读者可以把这段文字与 `c3` 的结果核对 |
{.table-readable}

用户只发出一条指令，模型接口却被调用四次。同一个模型回答也可以既含文字又含工具调用。循环判断是否继续，检查的是 `resp.tool_calls`。只要还有待执行的调用，哪怕文字已经写着“完成”，程序仍会先处理工具。顶层默认最多走 50 轮，耗尽时返回达到上限的提示。[Agent.chat 实现][agent]

工具结果靠 ID 与请求配对。CoreCoder 先保存带 `tool_calls` 的 assistant 消息，再写入一条 `role="tool"` 消息，其中 `tool_call_id` 指回对应请求。如果工具执行途中按下 Ctrl+C，循环会给尚未记下回执的调用补上 `[interrupted]`，再重新抛出中断。

这个标记修复了消息配对。某个并行调用可能已经写完文件，只是结果还没写入历史，重试前要先查看磁盘上的内容。若只是屏幕文字重复，可以先比较流式回调和实际工具次数。[断流回放](#stream-replay) · [消息组装][llm] · [中断处理][agent]

<figure class="article-figure" id="fig-request-history">
{{< post-image src="assets/request-history.webp" alt="四次请求都以系统消息和用户指令开头。第二次增加 c1 的调用与回执，第三次再增加 c2 一对，第四次再增加 c3 一对，消息条数依次为 2、4、6、8。" >}}
<figcaption><span class="article-figure__number">图 1</span><span class="article-figure__text">在离线演示的模型入口记录四次 <code>messages</code>。第一次写文件的回执 <code>c1</code> 出现在后面三次请求中。pytest 的回执 <code>c3</code> 到第四次请求才可见，此时最后的回答还没有生成。</span></figcaption>
</figure>

可以用 Python 自带的调试器复查[图 1](#fig-request-history)。在固定提交的仓库根目录启动演示，在脚本模型接收消息处设断点。[断点位置][demo-entry]

```bash
python -m pdb -m corecoder --demo
```

在 `(Pdb)` 提示符输入 `b corecoder/demo.py:39`，再输入 `c`。第一次停住时，`p len(messages)` 得到 2。再输入三次 `c`，第四次停住时，`p messages[-1]["tool_call_id"]` 得到 `'c3'`，`p messages[-1]["content"]` 会显示真正的 pytest 输出。读过测试结果，再用最后一次 `c` 看演示给出的结束语。

这个断点也能解释一句误导人的“通过”。在一次 Linux 复跑里，演示生成的临时目录名含有空格，`c3` 的错误输出显示 `cd` 没能进入目录，退出码为 2。

此时 pytest 还没启动，演示仍然给出了同一句结束语。用引号括住终端打印的完整路径，进入该目录独立运行 `python -m pytest -q test_fib.py`，同一份文件得到 `1 passed`。[演示构造的命令][demo-command]

### 亲手观察一条回执

把最后的模型回复固定成“已结束”，然后分别请求读取 `pyproject.toml` 和一个不存在的文件。两次结束语相同，带 `inspect-1` 的工具回执会分别给出文件内容和找不到路径的错误。[读文件工具][read] · [脚本模型][demo]

<details>
<summary>运行只读示例并查看 inspect-1 回执</summary>

在 CoreCoder 源码根目录，用第 1 节的虚拟环境运行下面这段 Python。

```python
from corecoder.agent import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.read import ReadFileTool

call = ToolCall(
    id="inspect-1",
    name="read_file",
    arguments={"file_path": "pyproject.toml", "limit": 1},
)
model = ScriptedLLM([
    LLMResponse(content="", tool_calls=[call]),
    LLMResponse(content="已结束"),
])
agent = Agent(llm=model, tools=[ReadFileTool()], permission=Permission())
reply = agent.chat("读一下包配置的第一行")
receipt = next(msg for msg in agent.messages if msg["role"] == "tool")
print(receipt["tool_call_id"], receipt["content"].splitlines()[0])
print(reply)
```

第一次会打印 `inspect-1`、行号 1 和 `[build-system]`。把 `file_path` 改成一个不存在的文件再运行，可以直接对照两次输出。

</details>

## 3. 八种内置工具如何分工 {#tools}

模型怎样知道能调用 `read_file`？每个工具提供名字、说明和描述参数的 JSON Schema。主循环把这些定义放进请求的 `tools` 字段，和[图 1](#fig-request-history) 里的 `messages` 分开传。模型提出调用后，`Agent` 按名字查找本地对象，用函数签名检查参数能否绑定，再调用 `execute()`。

例如缺少 `file_path` 会在绑定时被拦住，路径是否存在则要由读文件工具检查。两种错误都会留下回执，模型可以据此修正请求。[工具接口][tool-base] · [注册表][registry] · [调用分发][agent]

| 想完成的动作 | 内置工具 | 读源码时值得看的细节 |
| --- | --- | --- |
| 找到实现并读取它 | `glob`、`grep`、`read_file` | 分别按路径模式、文本内容和行范围缩小结果。`read_file` 带行号，`offset` 从 1 开始。 |
| 修改或创建文件 | `edit_file`、`write_file` | 小改动用唯一文本匹配，成功后回传差异。新建或整体重写可直接提交完整内容。 |
| 验证改动 | `bash` | 运行本地命令，收集标准输出和错误，记录非零退出码，长输出保留头尾。 |
| 维护本次任务的清单 | `todo_write` | 每次提交完整清单。主循环在之后的系统提示里重新插入当前版本。 |
| 分出独立对话做子任务 | `agent` | 子任务使用自己的消息历史，父任务收到一份文字报告。 |
{.table-readable}

要找“已经动了哪一行”，可以看 `edit_file` 成功回执里的 unified diff。要找“动过哪些文件”，交互命令 `/diff` 会列出内置编辑与写入工具登记过的路径。如果想比较一个已纳入 Git 的文件和暂存区之间的实际内容，可在项目里运行 `git diff -- 文件名`。[编辑回执][edit-result] · [交互命令的文件列表][diff-command]

### 一条 pytest 命令的四种结果 {#feedback}

上游的 `ScriptedLLM` 每轮都取出下一个预设回答。即便第三轮的 pytest 失败，第四轮仍会说断言通过。要观察“回执怎样改变下一步”，可以保持 CoreCoder 的主循环和工具不变，只把模型换成一个读取回执的 Python 函数。下面的脚本提供了这个对照。它离线运行，每个用例都在新建的临时目录中测试。[下载 feedback_probe.py](feedback_probe.py)

在第 1 节的虚拟环境中，把下载的文件保存到当前目录后运行。默认输出每种情况的结果，加上 `--receipts` 可以看到完整工具回执。

```bash
python -B feedback_probe.py --receipts
```

四次都请求运行一个期望 `fib(10) == 55` 的测试。测试函数先把实算值写到 `observed.txt`，然后才执行断言。脚本结束前读取这个文件，因此除了调用记录，还能从磁盘独立核对测试函数有没有走到断言前。

| 运行条件 | 回执、实算值和下一步 |
| --- | --- |
| 正确实现 | `1 passed`。实算 55，结束。 |
| 多迭代一次 | `assert 89 == 55`，退出码 1。实算 89，再发 `inspect` 读取循环行。 |
| 用例改名 | `no tests ran`，退出码 5。没有实算值，结束。 |
| 拒绝运行 | `Permission denied`。没有实算值，结束。 |
{.table-readable}

后两行的磁盘结果相同，排查方向却不同。用例改名为 `check_tenth` 时，pytest 已启动，但按默认规则没找到测试。拒绝运行 `bash` 时，授权层就返回了回执，pytest 从未启动。

只有多迭代一次的情况会触发 `inspect`。这是一次新的 `read_file` 调用，它读回第 3 行的 `range(n + 1)`。打开 `ReceiptReader.chat()` 可以看到决策依据。

它只看最新消息，遇到这个断言失败时就读预先指定的行。离线实验验证了反馈分支，真实模型能否自己定位到这一行需要另外评估。[主循环][dispatch] · [shell 回执格式][bash-tool] · [授权返回值][permissions]

## 4. 谁批准一次写入，谁有能力撤销它 {#permissions}

设想你想先看看模型准备怎样修复 `add`。在交互终端输入 `/plan` 后，`read_file`、`glob`、`grep` 和 `todo_write` 仍可用，编辑、shell、子智能体和 MCP 调用会收到拒绝回执。

虽然 `todo_write` 带有 write，它改变的是会话内的清单。输入 `approve` 会退出计划模式，把批准消息送回模型。随后提出的写入仍按当前授权策略处理。[计划模式][agent] · [交互命令][cli]

在源码里沿一次写入可以找到四个位置。[单个工具的调用路径][dispatch] · [钩子实现][hooks]

1. `on_tool` 把工具名和参数交给界面显示。此时工具还没有执行。
2. 匹配的 `PreToolUse` 钩子可以用退出码 2 阻止本次调用，并把错误输出作为理由返回。
3. `_permit()` 检查计划模式和用户授权。只有这一步放行，程序才会调 `execute()`。
4. 工具执行完后，`PostToolUse` 观察其返回值。主循环把结果写回对话，供下一次模型调用使用。

交互模式里的“一直允许”按**工具名**保存。对 `bash` 的持久授权同样适用于以后提交的其他命令。普通单次模式 `-p` 没有人可询问，默认拒绝需要批准的调用。显式指定 `--yes` 会自动授权。

将 `Agent` 嵌入 Python 程序时，要自己传入 `Permission` 才会走这一层授权，演示用的默认构造器省略了这个参数。[授权实现][permissions] · [CLI 装配][cli]

### 同样把减号改成加号，为什么会坏掉两个测试 {#edit-lab}

`ops.py` 里有两个函数。任务是修好加法，同时保住减法。给两个函数同样的输入 7 和 2，加法测试期望 9，减法测试期望 5。初始结果都是 5。

```python
def add(a, b):
    return a - b


def subtract(a, b):
    return a - b
```

每次都请 `edit_file` 把 `a - b` 换成 `a + b`。可以只给公共的返回行，也可以连同其中一个函数签名一起匹配。下面的九份记录来自三种匹配范围和三种编辑条件。每次从原文件重新开始。

授权询问次数来自 `Permission` 回调，回执来自 `Agent.chat()` 的消息历史。随后由实验脚本单独运行两个 pytest 用例，因此即使编辑被拒，仍然有测试结果。[参数匹配][edit-match] · [计划模式与授权][permit]

<div class="blog-experiment" id="try-edit" tabindex="-1">

{{< corecoder-edit >}}

</div>

先看“允许一次”。只给返回行会命中两处，文件保留原样。包含 `add` 签名时，两项测试都通过。换成 `subtract` 签名，回执同样以 `Edited ops.py` 开头，加法却仍算出 5，原本正确的减法也变成了 9。展开回执中的差异，能看见加号究竟落在哪个函数。再选“计划模式”，三种旧文本都会在匹配之前被拦住，授权询问次数为 0。

在第 1 节的虚拟环境里运行下面的命令，可以重做全部九组。加上 `--json` 会打印完整回执和两个测试各自的结果，临时文件的绝对路径统一显示为 `ops.py`。[下载 edit_probe.py](edit_probe.py) · [查看九组原始记录](assets/edit-cases.json)

```bash
python -B edit_probe.py
```

**撤销检查的是文件字节。** 两次成功写入各生成一个检查点。直接撤销后，实验逐字节比对了恢复的文件，包括原有的 CRLF 行尾。在另一份修好加法的文件末尾手动加一行注释，另起一个 Python 进程读取同一份检查点再撤销，结果变为 `Skipped`。注释仍在，检查点也还剩一个。

默认检查点栈保存在 `~/.corecoder/checkpoints.json`，记录的是文件路径和写入前后的内容，新启动的进程也从这份栈取最近一项。第 7 节的会话 ID 则用来找回消息。内置工具新建的文件在撤销时会被移除，shell 和测试进程产生的其他文件由它们自行管理。[记录与撤销][undo-impl] · [检查点的磁盘位置][checkpoints]

## 5. 长日志里的失败断言能保留多久 {#context}

回看[图 1](#fig-request-history)，四次请求依次携带 2、4、6、8 条消息。如果把每个条目每次发送都算一次，合计是 20。演示结束时 `agent.messages` 里只有 8 条，包括一条用户消息、三对调用与回执、一条最终回答。系统消息在每次发起请求时组装。这里数的是条目，实际 token 数还取决于每条消息和工具定义的长度。一段几百行的测试日志被反复带入下一轮时，压缩旧记录就有了意义。[消息组装][agent]

`Agent.chat()` 会在追加用户消息之后，以及一批工具回执写回之后检查上下文。两个检查点都在发起下一次模型调用之前。

即使是一条**刚刚收到**的工具回执，也可能先被截短。`ContextManager` 按字符分布估算 token 数，默认预算为 128,000。每档都要求估算值严格超过阈值，处理后重新估算。[检查时机][dispatch] · [分档条件][compact-layers] · [预算默认值][config]

| 估算超过默认预算的 | 处理动作 |
| --- | --- |
| 50%，即 64,000 | 工具回执同时超过 1,500 个字符和 6 行时，保留头尾各 3 行，中间标记省略。无需额外模型请求。 |
| 70%，即 89,600 | 历史超过 10 条消息时，概括较早的部分，目标是保留最近 8 条消息的当前内容。上一档已经截短的回执会以截短后的形态留下。 |
| 90%，即 115,200 | 历史超过 4 条时执行更激进的收缩，目标改为留最近 4 条，再配上较早历史的摘要。 |
{.table-readable}

### 同一条断言能保留到哪一步 {#retention}

沿用前面多迭代一次的例子。构造一份 9 行的 `pytest.log`，第 4 行填入长跟踪信息，使回执超过 1,500 个字符。第 5 行写入 `assert 89 == 55`，第 9 行是 `1 failed`。通过内置的 `read_file` 读取全文。

实验跟踪的是模型实际收到的消息、保存后重新读出的 JSON，以及把这份历史交给新 `Agent` 后的第一个请求。脚本模型只回一句固定的结束语，避免把断言另抄进一条 assistant 消息。[下载离线实验 context_probe.py](context_probe.py)

用第 1 节的虚拟环境运行下载的脚本。它在临时目录里创建日志和会话文件。设整份回执刚写回时的历史估算为 `E`，预算取 `2E` 时恰好半满，改为 `2E − 2` 时就比第一档阈值高 1 个估算 token。路径也会计入工具调用的参数，所以具体的 `E` 以脚本输出为准。三次使用同一文件路径，最后一次只交换第 5 行和第 8 行的位置。

```bash
python -B context_probe.py
```

| 首次读取条件 | 这句断言去了哪里 |
| --- | --- |
| 第 5 行，恰好半满 | 读取后的请求和 JSON 存档里都有断言。续聊加入新消息时越过阈值，下一次请求仍能看到失败状态，断言已被截掉。 |
| 第 5 行，高于阈值 1 | 回执刚写回就被截短。模型第一次看到结果时已有 `1 failed`，却看不到 89 和 55，存档也是如此。 |
| 第 8 行，高于阈值 1 | 同样发生截短，但断言在末尾三行内。读取后的请求、JSON 存档和续聊请求都能读到原数值。 |
{.table-readable}

第一组看似矛盾。读档时消息仍然完整，随后主循环追加新的用户消息，再检查整段历史。上次的结束语和这次的新消息都计入估算，断言就在发出续聊请求前被截掉。此时重新打开原 JSON，里面仍有 89 和 55。[续聊如何装入消息][resume] · [发起请求前的检查][dispatch]

<details>
<summary>查看第 5 行被截短后，模型收到的整条回执</summary>

```text
1	pytest
2	test_fib.py
3	collected 1 item
... (9 lines, snipped to save context) ...
7	test_tenth FAILED
8	fixture teardown
9	1 failed
```

行号来自读文件工具，中间的省略标记来自压缩器。原日志中的第 5 行仍然存在，可以按行号重读。

</details>

**看到 `1 failed` 足以判断用例失败，却不足以解释为什么失败。** 三组实验最后都用已知行号和 `limit=1` 重读原始文件，重新拿到了断言。实际排查时若不知道行号，可以先用 `grep` 搜索 `assert` 或测试名，再读取命中附近几行。这里能找回证据，靠的是磁盘上还有完整日志。[截短实现][snip] · [读文件的行范围][read]

### 摘要和预算的边界

进入后两档时，切分点如果恰好落在工具回执上，程序会向前移，直到对应的 assistant 请求也能保留。因此“最近四条”有时会多于四条。旧消息送给摘要模型前，每条最多取正文的前 400 个字符，拼接后再取前 15,000 个字符。

单独存放在 `tool_calls` 里的参数不会被这段代码展开。已有的滚动摘要原样带到新摘要前，后来的摘要无法补读第一档已经删掉的中间日志。[切分与滚动摘要][rolling-summary] · [摘要实际输入][summary-input]

手动输入 `/compact` 也会走同一个条件判断。脚本最后把这 9 行合成**一行**，将预算调到 128。用户请求、工具调用、工具回执和最终回答一共只有 4 条消息。

回执虽长，第一档要求超过 6 行，后两档又分别要求超过 10 条和 4 条消息。实测估算已超过 128，调用压缩函数仍返回 `False`。配置里的预算因而不能保证每个请求都能装进服务商的窗口。[手动命令][compact-command] · [分档条件][compact-layers]

`/context` 估算**当前保留的消息**占多少空间。[图 1](#fig-request-history) 的系统消息和单独传入的工具定义都在这个估计之外。`/tokens` 累计服务端随响应返回的输入与输出用量。一次长对话经过压缩后，前者可能下降，后者会保留此前已报告的消耗。费用按实际服务模型的已知单价估算，服务端没有返回用量或本地缺乏价格时，要到服务商账单核对。[CLI 统计][cli] · [模型用量与价格][llm]

## 6. 模型流、并发调用和子智能体 {#concurrency}

### 屏幕上说了两次“正在读”，文件读了几次 {#stream-replay}

第 2 节的脚本模型直接返回完整的工具调用。真实接口还要走一步。服务端可以用 SSE（Server-Sent Events）分段发送正文和工具参数。正文一到，`on_token` 就能让终端显示它。

工具参数先按 `index` 分组，同一索引的参数片段按到达顺序拼接。适配器读完这一轮才解析 JSON，把完整的 `ToolCall` 交给 `Agent.chat()`。[流式组装][stream-drain] · [进入工具分发的时机][dispatch]

用第 1 节的虚拟环境运行下面的脚本。本机端点通过 HTTP 给 SDK 发送固定事件，真实的 `ReadFileTool` 读取临时的 `ops.py`。端点先发一段“正在读。”，再交错发送两个调用。

索引 1 要读第 5 行的 `subtract`，索引 0 要读第 1 行的 `add`。CoreCoder 按索引组装调用，所以下一轮模型请求里的工具回执依次是 `add-line`、`sub-line`。编号把每行内容配回了正确的请求。[下载 stream_probe.py](stream_probe.py)

```bash
python -B stream_probe.py --trace
```

下面这组结果使用 Python SDK `openai 3.61.0`。实验把 SDK 自身的请求重试次数设为 0，以便单独数清 CoreCoder 发出的 HTTP 请求。`primary` 和 `backup` 是同一个本机端点接受的两个模型名。两次中断实验都在正文和第一个工具参数片段送达后提前关闭连接。[建流与备用模型][stream-retry] · [建流重试的次数][create-retry]

| 本机端点做了什么 | 屏幕、读文件工具与下一轮请求的实测结果 |
| --- | --- |
| 一次送完 | “正在读”出现 1 次，两行各读 1 次。主模型接到两份回执后作答。 |
| 主模型建流连续三次返回 HTTP 503 | 备用模型发起两次读取，各读 1 行。工具回执又发给了主模型，新一轮从配置的首选模型开始。 |
| 第一次截断，重发时送完 | “正在读”出现 2 次，历史中发起调用的助手消息只有 1 条。两行各读 1 次。 |
| 每次都在同一位置截断 | 主模型共试 3 次，屏幕上出现 3 次“正在读”。实际读取 0 次，最终抛出 `APIConnectionError`，历史里只剩原用户消息。 |
{.table-readable}

**诊断时先分清故障发生在哪一步。** 建立流之前，暂时性故障耗尽重试后可以换备用模型。已经开始读取的流发生受支持的连接异常时，CoreCoder 在同一模型上从头请求，终端已经显示的文字会留在屏幕上。

工具执行要等一次响应成功组装完成。排查重复执行时，可以同时数工具入口的调用次数，并核对下一轮请求里的 `tool_call_id`。[两层重试的实现][stream-retry] · [中途断流的上游测试][stream-tests]

**同一个断开的连接，在两套 SDK 里表现不同。** 在另一套虚拟环境中，把第 1 节安装命令末尾的 `openai==3.61.0` 换成 `openai==1.109.1`，用同一份脚本重跑。CoreCoder 提交、事件的发送顺序和中断位置都相同。

两组截断都只发出 1 次 HTTP 请求，实际读取 0 次，异常为 `RemoteProtocolError`。这一版直接把底层读流异常向上传递。上表使用的 `3.61.0` 会把它转成 CoreCoder 能识别的 `APIConnectionError`。

所以复核重试次数时，除了 CoreCoder 提交，也要记下脚本首行打印的 SDK 版本。[1.109.1 的事件迭代器][sdk-legacy] · [3.61.0 的异常转换][sdk-modern]

### 两个读请求按什么顺序返回 {#同一轮同时读两个文件}

上一例中哪份回执排在前面，由请求顺序决定。主循环先在调度线程处理整批调用的执行前钩子和授权，再把获准的调用交给最多 8 个线程。它按请求顺序收回结果，实际读完文件的先后可以不同。

如果第二步要验证第一步刚改好的文件，应把“编辑”和“跑测试”放在相邻的两轮，等编辑回执回来再发测试请求。内置文件写锁保护读改写过程，测试命令有自己的执行时机。[批量分发][parallel] · [文件修改锁][tool-base]

### 子任务能看到父任务的什么信息

假设父任务要求“修好 `add`，保留 `subtract`”。想把检查工作交给子任务，应在委托文本里写明这两个约束。子任务有新的消息历史和清单，自己的首条用户消息来自委托文本。

它与父任务共用模型客户端、授权对象和钩子，也能读取同一工作区。单个子任务最多运行 20 轮。指定 `research` 模式时，它只从父级工具中保留只读白名单里的工具。[构造子任务][child-tools] · [委托文本的组装方式][child-prompt]

如果让第二个子任务审查第一个的调查结果，用命名任务的 `depends_on` 声明依赖。调度器会把已完成的上游文字报告附进第二个任务的提示，父级最终按输入顺序收到各份报告。一组最多 8 项，同一批最多 4 项并行。

上游报告若超过 5,000 个字符，传递的是前 4,500 个字符和截短标记。需要下游核对的证据，可以在报告里写出文件路径、测试名和行号，让它重新读取。[报告截短][child-prompt] · [依赖调度][team-schedule] · [离线协作示例][team-demo]

## 7. 保存一次对话，或接入自己的工具 {#extensions}

### 怎样接着昨天的对话工作

**继续排查同一个错误。** 交互终端的 `/save` 把当前消息写入 `~/.corecoder/sessions/` 下的 JSON，并显示会话 ID。先回到原项目目录，再运行 `corecoder -r ID`，把 `ID` 换成刚才的值。

CLI 将存档中的消息装入新 `Agent`，相对路径仍按启动时的工作目录解释。想先核对存档，可离线运行 `corecoder --inspect-session ID --context --json`，查看保留轮数、消息数和估算用量。[存档写入][session-write] · [续聊入口][resume] · [离线检查][session-inspect]

**把排查过程发给同事。** `corecoder --export-session ID` 把保留的用户和助手正文输出为 Markdown，跳过结构化工具回执和系统生成的摘要前缀。

在第 5 节的三个对照中，导出的 Markdown 都没有断言，即使其中两份 JSON 存档还保有 `assert 89 == 55`。如果要让同事复核数值，可以另附原始日志，或让助手在结论里明确引用断言。[导出选择哪些消息][session-export] · [回看对照实验](#retention)

**从一次决定之前另试方案。** `corecoder --fork-session ID --before-turn 2` 用第二个保留的用户轮次之前的消息创建新会话。编号按存档中仍保留的轮次计算。分支只复制消息前缀，恢复当时的源码要另查文件检查点或版本控制。[会话分支实现][session-fork]

### 怎样接入项目手册

假设仓库有一本项目手册，要按编号读一条说明。最小实现只需要一个名字、参数说明和返回文本的 `execute()`。工具对象同时用在两处。它的 `schema()` 告诉模型可以发什么参数，`Agent(tools=[...])` 把名字注册到本地执行表。下面查的是一份固定字典，适合先把从注册到回执的链路走通。[工具基类][tool-base] · [注册与分发][tool-dispatch]

<details>
<summary>运行一个本地手册工具，分别查询已有编号和缺失编号</summary>

在第 1 节的环境中运行以下代码。两次都走完整的 `Agent.chat()`。

```python
from corecoder.agent import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.base import Tool


class LookupNote(Tool):
    name = "lookup_note"
    description = "按编号读取项目手册中的一条说明"
    parameters = {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    }

    def execute(self, code: str) -> str:
        notes = {"E17": "配置文件缺少 project 字段。"}
        return notes.get(code, f"手册中没有 {code}。")


def consent(name, arguments):
    return "once" if name == "lookup_note" else "deny"


for code in ("E17", "E99"):
    call = ToolCall(id=code, name="lookup_note", arguments={"code": code})
    model = ScriptedLLM([LLMResponse(tool_calls=[call]), LLMResponse(content="查阅结束")])
    agent = Agent(llm=model, tools=[LookupNote()], permission=Permission(ask=consent))
    agent.chat(f"查阅 {code}")
    receipt = next(m for m in agent.messages if m.get("tool_call_id") == code)
    print(code, receipt["content"])
```

输出依次为 `E17 配置文件缺少 project 字段。` 和 `E99 手册中没有 E99。`。后者表明查询已执行，只是字典里没有这个编号。再把 `Permission(ask=consent)` 改为 `Permission()`，两次都会得到授权拒绝。这个版本按工具名识别四个内置只读工具，自定义的 `lookup_note` 需要自己的授权决定。[按名称判断的授权表][permissions]

</details>

上例把工具注册在这一个 Python 程序里。要让平时启动的 `corecoder` 也能调用它，可以沿 CLI 创建 `Agent` 的位置找到工具列表，那里合并了内置的 `ALL_TOOLS` 和已发现的 MCP 工具。[内置注册表][registry] · [CLI 装配工具的位置][cli-tools]

若手册已经由独立服务提供，可以用 **MCP（Model Context Protocol）** 接入。在 `~/.corecoder/mcp.json` 配置服务后，客户端通过本地进程的标准输入输出或 Streamable HTTP 握手，按服务声明发现工具、文本资源和提示模板。

外部工具会带上 `mcp__服务名__工具名` 前缀，沿用原有授权与回执流程。`/mcp` 可查连接状态。一次远端操作超时时，服务端可能已经完成操作，重连后应先核对结果。仓库提供了两种传输方式的完整配置示例。[MCP 客户端][mcp] · [本地进程示例][mcp-local] · [HTTP 示例][mcp-http]

## 8. 带着一个行为问题读测试 {#tests}

如果想知道“拒绝写入以后，模型还能继续调查吗”，可以先读 `tests/test_plan_mode.py` 中的拒写用例，再回到 `agent.py` 看拒绝理由在哪一步进入历史。

如果想知道“保存在摘要里的约束还能留多久”，可以从 `tests/test_context_rolling_summary.py` 看第二次压缩究竟提交哪些新消息。这两处测试都能让读者替换一个输入，直接检查工作目录或消息列表的变化。[计划模式测试][plan-tests] · [滚动摘要测试][context-tests]

在固定提交的源码根目录运行以下命令，即可复查本文涉及的离线演示、计划模式、滚动摘要、文件撤销，以及会话的导出和续聊。这组共 26 个用例。其中演示用例核对了入口返回值、函数名和测试文件的存在性。要验收算出来的 Fibonacci 数值，还要查看生成目录里的 pytest 结果。[上游演示测试][demo-test]

```bash
python -m pytest -q \
  tests/test_demo.py::test_demo_runs_the_full_loop \
  tests/test_plan_mode.py \
  tests/test_context_rolling_summary.py \
  tests/test_checkpoints.py \
  tests/test_session_catalog_cli.py::test_export_keeps_only_retained_visible_text \
  tests/test_session_catalog_cli.py::test_valid_resume_installs_history_and_selects_model_before_construction
```

想复核第 4 节和第 6 节，可以再跑下面这组。前两个用例分别验证重复匹配和 Windows 行尾，接着两组覆盖流中重试和备用模型，最后一个检查依赖报告能否传给下游。两组合计实测 `38 passed`。[中途断流用例][stream-tests] · [按依赖转交报告的用例][team-test]

```bash
python -m pytest -q \
  tests/test_tools.py::test_edit_file_duplicate_string \
  tests/test_tools.py::test_edit_file_keeps_crlf_line_endings \
  tests/test_core.py::TestMidStreamRetry \
  tests/test_core.py::TestModelFallback \
  tests/test_multi_agent.py::test_multi_agent_dependencies_share_results_in_dependency_order
```

想往其他模块深入，仓库的 `article/` 目录还收录了作者的八篇中英双语源码导读，其中第 3 篇讲模型与费用，第 5 篇讲并行和子智能体，第 8 篇讲扩展接口。[上游测试目录][tests] · [作者导读目录][essays]

## 工具回执丢了，应该再改一次文件吗？ {#worked-case}

假设请求是给配置文件追加一条记录。工具已经写入，但连接在回执抵达前中断。若重试时原样再追加一次，文件里就可能出现两条相同记录。若只看终端上有没有显示成功，也无法确定第一次是否落盘。

重试前先读取目标文件，对照操作前的内容和期望差异。若恰好已有一次修改，转去验证结果。若文件仍是旧版本，才考虑重放。若同时出现其他编辑，先重新定位改动范围，避免用旧快照覆盖新内容。

## 阅读自测与验收 {#self-check}

### 从调用编号核实测试结果 {#review-1}

<details class="blog-question">
<summary>1. 演示说测试通过，哪条消息能用来核对？</summary>

找到调用 ID 为 `c3` 的工具回执，先确认命令确实进入了演示目录，再检查 pytest 输出和退出码。最后一句由脚本预设。若路径中含空格，给终端打印的完整路径加上引号，进入目录后独立运行 `python -m pytest -q test_fib.py`。

[回看读取回执的断点](#trace)

</details>

<details class="blog-question">
<summary>2. 两次都没留下实算值，如何判断 pytest 到底有没有启动？</summary>

若回执含 `no tests ran` 和退出码 5，pytest 已启动但没收集到用例。若是授权层的拒绝回执，命令没有启动。

[回看一次测试留下的记录](#feedback)

</details>

<details class="blog-question">
<summary>3. 四次请求的消息条数合计为 20，为什么结束时历史只有 8 条？</summary>

四次请求分别携带 2、4、6、8 条消息，合计 20 次发送。历史里只存一条用户消息、三对调用与回执和一条最终回答，共 8 条。系统消息会在每次请求时重新组装。

[回看消息条数和输入预算](#context)

</details>

<details class="blog-question">
<summary>4. 模型一边输出文字一边请求读文件，主循环何时停？</summary>

这一轮先执行读文件并追加回执。后续响应不含工具调用时，本次对话正常返回。

[回看一轮请求的结束条件](#trace)

</details>

### 授权、编辑与上下文 {#review-5}

<details class="blog-question">
<summary>5. 已经批准执行计划，为什么写入时又出现确认？</summary>

批准会退出计划模式，具体工具仍由当前会话的授权策略决定。

[回看计划与工具的授权](#permissions)

</details>

<details class="blog-question">
<summary>6. 编辑回执都是 Edited，怎样看出改错了函数？</summary>

先展开差异看被改函数的签名。若误改 `subtract`，加法仍返回 5，减法却变成 9，两个独立断言都会失败。只有检查修改位置和两项结果，才能判断这次编辑是否符合意图。

[回看编辑差异与两组断言](#edit-lab)

</details>

<details class="blog-question">
<summary>7. 压缩目标是保留最近四条消息，为什么有时更多？</summary>

若切分点落在工具回执上，实现会向前移动，保住发出请求的 assistant 消息。

[回看压缩边界和成对消息](#摘要和预算的边界)

</details>

### 续聊、导出与断流重试 {#review-8}

<details class="blog-question">
<summary>8. JSON 存档里还有 89 和 55，为什么续聊时模型只能说测试失败？</summary>

加入新的用户消息后，主循环会在发给模型前重新检查预算。第 5 行的断言可能在这一刻被截短，末行的失败状态仍然可见。

[回看续聊时重新检查预算](#retention)

</details>

<details class="blog-question">
<summary>9. 导出的 Markdown 没有断言，能据此判断回执已经截短吗？</summary>

不能。导出只选保留的对话正文。若断言仅出现在工具回执里，JSON 仍可能保有它，核对数值还可以回到原始日志。

[回看导出包含的消息](#extensions)

</details>

<details class="blog-question">
<summary>10. 屏幕出现两次“正在读”，怎样核实工具究竟执行了几次？</summary>

对照完整请求次数、工具实际读取的行号和下一轮收到的调用 ID。在 SDK 3.61.0 的首次断流重发实验中，文字出现两次，第 1 行和第 5 行却各只读了一次。输出重复与工具重复执行应分别计数。

[回看同一段文字的重试记录](#stream-replay)

</details>

<details class="blog-question">
<summary>11. 从第二个用户轮次前分支，能拿回当时的文件吗？</summary>

会话分支保存消息前缀。内置编辑可查文件检查点，shell 造成的文件变化需要另行恢复。

[回看会话分支与文件恢复](#怎样接着昨天的对话工作)

</details>

**动手验收** 用离线演示按调用 ID 串起请求、回执和下一轮输入。分别跑一次错改函数和断流重试，记录测试退出码、实际读写次数和最终历史，再核对 JSON 存档与 Markdown 导出各保留了哪些内容。

[edit-match]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/edit.py#L48-L89
[edit-result]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/edit.py#L90-L116
[diff-command]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py#L436-L449
[permit]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/agent.py#L138-L151
[undo-impl]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/checkpoints.py#L67-L110
[stream-drain]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/llm.py#L246-L309
[stream-retry]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/llm.py#L201-L244
[create-retry]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/llm.py#L329-L345
[stream-tests]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/tests/test_core.py#L990-L1036
[parallel]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/agent.py#L170-L215
[child-tools]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/agent.py#L81-L106
[child-prompt]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/agent.py#L138-L161
[team-schedule]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/agent.py#L207-L244
[cli-tools]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py#L252-L269
[tool-dispatch]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/agent.py#L153-L168
[team-test]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/tests/test_multi_agent.py#L127-L159
[sdk-legacy]: https://github.com/openai/openai-python/blob/a1493f92a7cd4399d57046aadc943aeadda5b8e7/src/openai/_streaming.py#L49-L56
[sdk-modern]: https://github.com/openai/openai-python/blob/17a5c4765679a3830ac101e00a6718d52144a48c/src/openai/_streaming.py#L55-L61
[repo]: https://github.com/he-yufeng/CoreCoder/tree/3082637e2a91abf0dafe4891033d924f52b21506
[package]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/pyproject.toml
[license]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/LICENSE
[demo]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/demo.py
[cli]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py
[config]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/config.py
[llm]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/llm.py
[agent]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/agent.py
[read]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/read.py
[tool-base]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/base.py
[registry]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/__init__.py
[bash-tool]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/tools/bash.py
[permissions]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/permissions.py
[hooks]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/hooks.py
[checkpoints]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/checkpoints.py
[context-tests]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/tests/test_context_rolling_summary.py
[team-demo]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/examples/multi_agent_demo.py
[mcp]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/mcp.py
[mcp-local]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/examples/mcp_filesystem.md
[mcp-http]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/examples/mcp_http.md
[plan-tests]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/tests/test_plan_mode.py
[tests]: https://github.com/he-yufeng/CoreCoder/tree/3082637e2a91abf0dafe4891033d924f52b21506/tests
[essays]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/article/00-index.md
[dispatch]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/agent.py#L70-L124
[demo-command]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/demo.py#L81-L95
[demo-entry]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/demo.py#L38-L45
[demo-test]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/tests/test_demo.py#L26-L32
[compact-layers]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/context.py#L67-L99
[snip]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/context.py#L101-L126
[rolling-summary]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/context.py#L129-L205
[summary-input]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/context.py#L227-L265
[compact-command]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py#L421-L430
[session-write]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/session.py#L49-L88
[resume]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py#L263-L278
[session-inspect]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/cli.py#L148-L168
[session-export]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/session.py#L99-L119
[session-fork]: https://github.com/he-yufeng/CoreCoder/blob/3082637e2a91abf0dafe4891033d924f52b21506/corecoder/session.py#L122-L127
