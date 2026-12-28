---
title: Unicode 符号在程序开发中的应用指南
date: 2025-02-26
lastmod: 2026-12-27
draft: false
tags: ["Unicode"]
categories: ["编程开发"]
authors: ["chase"]
summary: "整理程序中的 Unicode 状态、方向和进度符号，补充编码、字素、终端宽度、可访问性与 ASCII 回退。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "整理程序中的 Unicode 状态、方向和进度符号，补充编码、字素、终端宽度、可访问性与 ASCII 回退。"
contentLanguage: "zh-CN"
reading_prerequisites: "字符串编码与日志输出"
reading_focus: "对照字符、码点和编码字节数，为状态符号保留可读文字。"
related_posts:
  - "/posts/python/f_string"
  - "/posts/python/tqdm"
---

终端里两行文字看起来一样长，前面各加一个状态符号，表格却错位了。计算补几个空格时，应该数存储的字节，还是屏幕上的格子？

<!-- reading-guide -->

## 先区分四种“长度”

Unicode 符号适合辅助表达状态，但字节、码点、字素簇和终端列宽是四个不同概念。[下载 unicode_check.py](unicode_check.py)，用 `python unicode_check.py` 一次运行本文三组标准库示例。先看字母 A、汉字和组合字符三行输出，再找一个显示成单个图形却包含多个码点的样本。

```python
import unicodedata

samples = ["A", "中", "e\u0301", "👩\u200d💻"]
for text in samples:
    print(repr(text), "code points:", len(text), "UTF-8 bytes:", len(text.encode("utf-8")))

assert len("中") == 1 and len("中".encode("utf-8")) == 3
assert len("e\u0301") == 2  # e + combining acute accent
assert unicodedata.normalize("NFC", "e\u0301") == "é"
assert len("👩\u200d💻") == 3  # woman + ZWJ + laptop；常显示为一个 emoji
```

`len(str)` 计算码点数量，`len(str.encode("utf-8"))` 计算编码后的字节数量。标准库的这段代码没有计算字素边界或终端列宽，不能把码点计数冒称为“屏幕字符数”。规范化规则见 [Python unicodedata 文档](https://docs.python.org/3/library/unicodedata.html)。

## 常用符号：始终配文字

| 用途 | Unicode 示例 | 纯 ASCII 回退 |
| --- | --- | --- |
| 完成 | ✅ 成功 | [OK] |
| 失败 | ❌ 失败 | [ERROR] |
| 注意 | ⚠️ 警告 | [WARN] |
| 运行中 | ⏳ 处理中 | [RUN] |
| 下一步 / 返回 | → / ← | -> / <- |
| 信息 | ℹ️ 说明 | [INFO] |

把符号和颜色都去掉，只读剩下的文字，还能分清任务是成功、失败还是等待吗？保留文字标签，日志采集器和屏幕阅读器就可以直接读取，缺少 emoji 字体时也不影响判断。表中的英文标签是应用约定，与 Unicode 正式字符名称分开使用。

## 一个可测试的状态输出器

调用方明确选择 `unicode_mode`。程序输出到文件、CI 或编码未知的终端时，可以使用 ASCII 模式；不要仅根据 `isatty()` 猜测字体或 emoji 支持。

```python
STATUS = {
    "success": ("✅", "[OK]"),
    "error": ("❌", "[ERROR]"),
    "warning": ("⚠️", "[WARN]"),
    "running": ("⏳", "[RUN]"),
}


def format_status(message, status, unicode_mode=True):
    if status not in STATUS:
        raise ValueError(f"unknown status: {status}")
    symbol, fallback = STATUS[status]
    # 保持日志为一行；这不是完整的不可信终端内容净化器。
    message = str(message).replace("\r", "\\r").replace("\n", "\\n")
    prefix = symbol if unicode_mode else fallback
    return f"{prefix} {message}"


def process_task(task, execute_task, unicode_mode=True):
    try:
        result = execute_task(task)
    except Exception:
        print(format_status("Task failed; see traceback", "error", unicode_mode))
        raise  # 不因打印失败符号而吞掉异常
    print(format_status("Task completed", "success", unicode_mode))
    return result


assert format_status("ready", "success", False) == "[OK] ready"
assert format_status("a\nb", "warning", False) == "[WARN] a\\nb"
assert process_task(3, lambda value: value * value, False) == 9
```

此处把 `execute_task` 作为参数注入，不依赖文章之外的未定义函数。ASCII 回退只替换状态前缀，不会把消息中的中文或 emoji 转为 ASCII；日志编码仍需明确配置。真正的日志入口还应使用结构化字段并处理不可信 ANSI/控制字符；本例只演示状态与异常传递。

## 字节流必须按编码边界解码

UTF-8 的多字节字符可能被网络包或文件读取块拆开；分别对每块 `decode` 可能失败。可以使用增量解码器：

```python
import codecs

payload = "机器人✅".encode("utf-8")
decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
pieces = [decoder.decode(payload[i:i+1], final=False) for i in range(len(payload))]
pieces.append(decoder.decode(b"", final=True))
assert "".join(pieces) == "机器人✅"
```

`final=True` 会检查结尾是否留下不完整字符。诊断数据损坏时不宜默认使用 `errors="ignore"`，否则字节可能被静默丢弃。[Python 增量编码接口](https://docs.python.org/3/library/codecs.html#incremental-encoding-and-decoding)

## C++17 与 C++20 的 u8 类型差异

[下载 utf8_types.cpp](utf8_types.cpp)，用同一份 UTF-8 源文件分别按 C++17 和 C++20 编译。两个程序都检查 3 个编码单元，实际参加类型断言的分支由 `__cpp_char8_t` 决定。

```bash
g++ -std=c++17 -Wall -Wextra utf8_types.cpp -o check17 && ./check17
g++ -std=c++20 -Wall -Wextra utf8_types.cpp -o check20 && ./check20
```

```cpp
#include <cassert>
#include <string>
#include <type_traits>

int main() {
    using Unit = std::remove_cv_t<std::remove_reference_t<decltype(u8"中"[0])>>;
#if defined(__cpp_char8_t)
    static_assert(std::is_same_v<Unit, char8_t>);
    std::u8string text = u8"中";
#else
    static_assert(std::is_same_v<Unit, char>);
    std::string text = u8"中";
#endif
    assert(text.size() == 3);  // UTF-8 code units，仍不是视觉宽度
}
```

C++20 中 `u8` 字面量不能无条件传给接收 `const char*` 的接口；应明确边界所需的编码和字节容器，不通过随意类型强转假定编码转换已经完成。

## 显示与持久化建议

- 源码、文件和通信协议分别声明编码；UTF-8 源码不代表终端也采用 UTF-8。
- 用户看到相同的文字可能使用不同码点序列；是否规范化需由业务约定，不能擅自改写签名或标识数据。
- 终端对 emoji、组合字符和东亚宽度的处理可能不同；精确对齐要在目标终端验证，并保留普通文本输出。
- 日志中的状态字段用于程序判断，符号只是辅助显示。

## 看起来都是 é，为什么字节数不同？ {#worked-case}

第一种写法用单个码点 U+00E9，UTF-8 字节是 `C3 A9`。第二种用字母 e 和组合重音 U+0301，字节是 `65 CC 81`。两者常显示成同一个字形，按原始字节比较却不同。

若应用允许规范等价，可以先把两串文本统一到 NFC，再做文本匹配。若在核对原始文件摘要或协议长度，仍须保留输入字节。把这两组数据一起放进测试，就能发现哪里把显示长度当成了存储长度。

## 阅读自测与验收

<details class="blog-question">
<summary>1. A、中、e 加组合尖音符、🙂 分别有多少个 UTF-8 字节和 Unicode 码点？</summary>

四组的字节数依次是 1、3、3、4，码点数依次是 1、1、2、1。第三组由`U+0065`和`U+0301`组成，通常显示为一个字素簇。实际占用的终端列数还需在目标环境检查。

[回看字节、码点与显示宽度](#先区分四种长度)

</details>

<details class="blog-question">
<summary>2. 旧接口接收 const char 指针，同一个 u8 字面量为什么在 C++20 下传不进去？</summary>

C++17 的这种字面量以`char`为元素，C++20 使用`char8_t`。接收方需要约定编码、字节长度和所有权。先确认它要的是 UTF-8 字节还是其他编码，再选择相应接口。

[回看两种语言标准下的字符串类型](#c17-与-c20-的-u8-类型差异)

</details>

**动手验收** 固定源文件编码，逐项核对四组文本的字节数、码点数和终端列宽。分别用 C++17 和 C++20 编译示例，再确认关闭符号后仍能读懂状态。
