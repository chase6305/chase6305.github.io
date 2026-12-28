---
title: "Python tqdm 进度条的批次、字节与完成计数"
date: 2025-03-07
lastmod: 2026-12-27
draft: false
tags: ["Python", "tqdm"]
categories: ["编程开发"]
authors: ["chase"]
summary: "介绍 tqdm 基础、嵌套和手动进度条，用单次遍历处理批次流，区分未知总量、异常退出、非 TTY 与异步完成量。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "介绍 tqdm 基础、嵌套和手动进度条，用单次遍历处理批次流，区分未知总量、异常退出、非 TTY 与异步完成量。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python 迭代器与终端"
reading_focus: "按实际样本数更新进度，分别记录任务提交和设备完成的时刻。"
related_posts:
  - "/posts/python/f_string"
  - "/posts/linux/watch"
---

一共处理 10 个样本，三批分别完成 4、4、2 个。用样本作单位时，进度应该依次到 4、8、10。手动更新要传入 `4、4、2` 这三个增量。如果传入累计数 `4、8、10`，进度最后会变成 22。

<!-- reading-guide -->

## 进度条首先要定义“完成了什么”

`tqdm` 可以包装迭代器，也可以手动调用 `update(n)`。先明确一次迭代完成的是一个样本、一批数据还是一次任务提交，再让总量、单位和更新时机保持一致。

## 安装到实际运行的解释器

```bash
python -m pip install tqdm
python -c "import sys, tqdm; print(sys.executable); print(tqdm.__version__)"
```

在项目虚拟环境中执行；Notebook 可选 `from tqdm.auto import tqdm`。本教程不需要外部消息服务、凭据或其他进度条库。

## 三种常用写法

[下载 progress_examples.py](progress_examples.py) 可一次拿到下方脚本和后面的 `scan_bytes` 函数。运行 `python progress_examples.py`，再把输出重定向到日志文件。两次都应看到 `All work completed`。若进度条仍然出现，检查终端的标准错误流是否也已重定向。

下面的脚本可以单独运行。它给出三种计数单位，分别是条目、批次中的记录和嵌套循环的层次。

```python
from tqdm import tqdm


def process_items(items):
    results = []
    # disable=None：非交互输出不刷动态进度；始终独立记录业务结果。
    for item in tqdm(
        items, desc="Items", unit="item", disable=None, mininterval=0.2
    ):
        results.append(item * item)
    return results


def process_batches(batches, total=None):
    if total is not None and (
        isinstance(total, bool) or not isinstance(total, int) or total < 0
    ):
        raise ValueError("total must be a nonnegative record count or None")
    completed = 0
    with tqdm(total=total, desc="Records", unit="record", disable=None) as bar:
        for batch in batches:
            results = [value * value for value in batch]
            completed += len(results)
            bar.update(len(results))  # 不是 bar.update(completed)
    if total is not None and completed != total:
        raise ValueError(f"expected {total} records, processed {completed}")
    return completed


def nested():
    outputs = []
    for epoch in tqdm(range(2), desc="Epoch", position=0, disable=None):
        for batch in tqdm(
            range(3), desc="Batch", position=1, leave=False, disable=None
        ):
            outputs.append((epoch, batch))
    return outputs


if __name__ == "__main__":
    item_results = process_items([1, 2, 3])
    empty_results = process_items([])
    known_count = process_batches([[1, 2], [], [3, 4, 5]], total=5)
    streamed_count = process_batches(batch for batch in ([1, 2], [], [3, 4, 5]))
    empty_count = process_batches(iter(()), total=0)
    nested_results = nested()
    assert item_results == [1, 4, 9] and empty_results == []
    assert known_count == streamed_count == 5 and empty_count == 0
    assert len(nested_results) == 6
    tqdm.write("All work completed")
```

关闭显示后，不应依赖 `bar.n` 作为业务计数器；业务状态由自己的变量保存。上下文管理器在正常结束或异常退出时都会关闭进度条，异常仍应由业务层处理。

实际处理放在 `assert` 外，断言只核对结果。这样即使用 `python -O` 关闭断言，程序仍会执行工作；输入与总量校验通过显式异常完成。

### 批次流只遍历一次

`process_batches` 的外层输入既可以是列表，也可以是只能消费一次的生成器。总记录数已由数据清单等元信息确定时传入 `total`；未知时保留 `None`，显示已完成记录数和速率，不编造百分比或剩余时间。`total=0` 则明确表示预期零条记录，与未知总量不同。这里的计数单位是记录，不是批次数：三个批次 `[[1, 2], [], [3, 4, 5]]` 共处理五条记录。

不要先对同一个批次生成器执行 `sum(len(batch) for batch in batches)`，再用第二个循环处理它：第一次遍历已经耗尽数据。把流全部转为列表可以重复访问，但会物化全部批次；先消费一个 `itertools.tee` 分支来计数，也可能让另一个分支积累大量缓存，见 [Python 对 `tee` 的存储说明](https://docs.python.org/3/library/itertools.html#itertools.tee)。未知总量通常直接使用 `None` 更合适。

本函数在给出 `total` 时核对最终完成量，不匹配就抛出 `ValueError`。总量错误时，显示本身可能暂时超过预期；因此百分比不能代替结果验收。批次处理抛出异常时，不会继续更新后续批次，也不会输出末尾的 `All work completed`。关闭进度条只是清理展示，既不吞掉异常，也不回滚业务已经产生的文件或数据库写入。

![原笔记的基础进度条效果](tqdm_1.png)
![原笔记的自定义格式效果](tqdm_2.png)
![原笔记的嵌套进度条效果](tqdm_3.png)

终端宽度、字体与是否支持光标移动会改变实际显示，图片仅用于理解布局。

## 文件进度：行与字节不能混用

文本行数通常未知，可以直接包装文件迭代器，但不能拿文件字节数当作总行数。下面按 **二进制字节** 计数；它只读取文件，不修改原文件内容。

```python
from pathlib import Path
from tqdm import tqdm


def scan_bytes(path, chunk_size=1024 * 1024):
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    path = Path(path)
    total = path.stat().st_size
    completed = 0
    with path.open("rb") as stream, tqdm(
        total=total, unit="B", unit_scale=True, desc=path.name, disable=None
    ) as bar:
        while chunk := stream.read(chunk_size):
            # 在这里处理 chunk；处理成功后再累计。
            completed += len(chunk)
            bar.update(len(chunk))
    return completed
```

这是普通、大小稳定的本地文件示例；读取过程中被追加或截断的文件，最终读取量可能不同于起始 `stat` 大小。网络流或生成器没有可靠总量时，应省略 `total`，不编造百分比。

可以把下载的脚本本身当输入。在所在目录执行下面的命令，故意把每次读取量设为 7 字节，检查最后一个短块有没有按实际长度入账。

```bash
python -c 'from pathlib import Path; from progress_examples import scan_bytes; p = Path("progress_examples.py"); print(scan_bytes(p, 7), p.stat().st_size)'
```

两列数字应相同。换成空文件时两列都应为 0。若把函数里的 `len(chunk)` 全部改成 `chunk_size`，文件大小不能被 7 整除时，第一列就会偏大。

## 日志、并发与性能边界

| 现象 | 处理思路 |
| --- | --- |
| CI 日志出现大量回车和重复行 | `disable=None` 自动识别非 TTY；必要时显式 `disable=True` |
| `print` 打断动态进度条 | 使用 `tqdm.write`；普通日志系统可考虑官方 logging 集成 |
| 每步刷新拖慢高频循环 | 增大 `mininterval`，或先累计一批完成量再 `update` |
| 嵌套进度覆盖同一行 | 使用不同 `position`；日志系统不支持光标上移时关闭嵌套显示 |
| 不知道任务总量 | 展示已完成量和速率，不展示不可靠的 ETA / 百分比 |
| 并行任务全部提交后立即显示 100% | 在完成事件、结果回收或 `as_completed` 时更新，而非提交时 |

`tqdm` 不会自动等待异步 GPU 内核；为了更新进度每步强制同步又可能损害性能。应明确统计的是“提交批次”“主机已回收结果”还是“设备已完成工作”，性能实验再在规定边界同步计时。

多进程中不要让各子进程无协调地写同一条进度条；可由主进程接收完成结果并统一更新。进度条是展示层，不承担线程同步、异常重试或任务成功判定。

## 最后一个批次只剩两条，进度该加多少？ {#worked-case}

一共有 10 条记录，按 4 条一批送进处理函数，三个批次的实际大小是 4、4、2。若总量按记录数填写，每批都加 4 最终会得到 12。若总量按批次填写，每批加 1，第二批后显示约 67%，此时记录其实已处理 80%。

再假设最后一批只有一条写入成功。若进度表示已确认写入的记录，最后应停在 9 / 10。把这组输入当作验收样本，可以同时检查尾批长度、计数单位和更新时机。

## 参考与选择

参数、`update`、`write`、非 TTY 与刷新行为以 [tqdm 官方文档](https://tqdm.github.io/docs/tqdm/) 为准。简单循环先使用本文的最小方案；确实需要复杂终端面板时，再评估其他 UI 工具，不必为了一个进度条同时安装多个库。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 同一段循环在终端显示一行，重定向后却出现大量回车，应该检查哪个输出流？</summary>

先查进度条的`file`，默认输出到标准错误。把实际输出流接到文件，用`disable=None`检查非交互情形。即使关闭显示，业务代码也应单独记录处理结果。

[回看日志与刷新](#日志并发与性能边界)

</details>

<details class="blog-question">
<summary>2. 队列已接收 100 个计算任务，已有 63 个结果写入成功。如果进度表示落盘数，应显示多少？</summary>

只计已确认写入的 63 个。要测计算吞吐量，另选计算完成的同步边界，再按这个边界计时。提交数量无法说明设备已经处理了多少。

[回看异步任务的计时](#日志并发与性能边界)

</details>

<details class="blog-question">
<summary>3. 对生成器先求一遍记录总数，再交给处理函数，为什么得到的完成量是零？</summary>

第一遍已经耗尽了生成器。可以从清单另取总量，也可以保留`total=None`，在唯一一次遍历中累加实际完成的记录数。

[回看一次性批次流](#批次流只遍历一次)

</details>

<details class="blog-question">
<summary>4. 三个批次分别有 2、0、3 条记录，每次更新多少？未知总量时能填零吗？</summary>

依次传给`update`的增量为 2、0、3，累计完成量才是 2、2、5。`total=None`表示未知，本文函数用`total=0`表示预期没有记录，若最终完成了 5 条就会报错。

[回看总量和增量](#批次流只遍历一次)

</details>

<details class="blog-question">
<summary>5. 第二批写到一半抛出异常，退出上下文后进度条关闭，能从第二批开头直接重跑吗？</summary>

要先查已提交的写入和重试是否幂等。关闭进度条只清理显示。按整批完成后才计数的循环可能漏掉部分已经写出的结果，恢复位置要以业务记录为准。

[回看中途失败的计数](#批次流只遍历一次)

</details>

**动手验收** 把同一组数据分别做成列表和一次性生成器，核对完成量。加入空批、末尾短块和中途异常，再检查非交互日志、实际写入与异常传播。
