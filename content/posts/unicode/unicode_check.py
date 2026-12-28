import unicodedata

samples = ["A", "中", "e\u0301", "👩\u200d💻"]
for text in samples:
    print(repr(text), "code points:", len(text), "UTF-8 bytes:", len(text.encode("utf-8")))

assert len("中") == 1 and len("中".encode("utf-8")) == 3
assert len("e\u0301") == 2  # e + combining acute accent
assert unicodedata.normalize("NFC", "e\u0301") == "é"
assert len("👩\u200d💻") == 3  # woman + ZWJ + laptop；常显示为一个 emoji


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


import codecs

payload = "机器人✅".encode("utf-8")
decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
pieces = [decoder.decode(payload[i:i+1], final=False) for i in range(len(payload))]
pieces.append(decoder.decode(b"", final=True))
assert "".join(pieces) == "机器人✅"
