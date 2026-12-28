---
title: "用 Python 和 Modbus RTU 管理大寰 PGC 夹爪串口事务"
date: 2025-03-01
lastmod: 2026-12-27
draft: false
tags: ["Serial Communication", "Python", "Robot Gripper"]
categories: ["系统与工具"]
authors: ["chase"]
summary: "把 Modbus RTU 请求与响应封装为串口事务，增加 CRC、异常帧、超时和并发检查，并以线程桥接异步调用。"
showToc: true
TocOpen: true
hidemeta: false
comments: false
description: "把 Modbus RTU 请求与响应封装为串口事务，增加 CRC、异常帧、超时和并发检查，并以线程桥接异步调用。"
contentLanguage: "zh-CN"
reading_prerequisites: "Python、串口与 Modbus 基础"
reading_focus: "用假串口检查应答是否匹配当前请求，接入前核对设备手册。"
related_posts:
  - "/posts/dialout/udev"
  - "/posts/queue"
---

任务 A 发完请求，正在等应答。此时任务 B 也发了一条请求。即使每次 `write` 和 `read` 都单独加锁，A 仍可能读到 B 的应答。

<!-- reading-guide -->

## 先把一次请求—响应作为不可分割的事务

这里把“发送请求、接收应答、核对内容”放进同一把锁。前一个事务结束后，下一个任务才能使用这条半双工串口。

`async def` 不会把 pySerial 的阻塞调用自动变成异步。这里采用“同步事务 + 工作线程”的结构：整个发包、收包和校验都在同一个线程锁内完成，异步调用方通过 `asyncio.to_thread` 等待，不阻塞事件循环。

本文针对 Modbus RTU 单寄存器读写框架，不代替对应 PGC 型号的厂商手册。串口参数、设备 ID、寄存器地址和夹持力范围必须逐项核对；示例不自动执行夹爪初始化或运动。

## 环境与协议约定

用 Python 3.9 以上版本就能跑本文的[离线练习](#offline-replay)，它只依赖标准库。连接串口时才需要在对应环境中安装 pySerial。

```bash
python -m pip install pyserial
```

使用 `0x03` 读取一个保持寄存器、`0x06` 写一个寄存器。数据字段按大端编码，Modbus RTU CRC 的低字节先发送。必须验证设备地址、功能码、长度、CRC，以及写响应是否回显原请求；收到 8 字节不等于写入成功。

## 同步事务实现

保存为 `gripper_bus.py`。构造函数接收已配置的串口对象，使协议逻辑可以用假串口测试。每个物理总线只能共享一个该对象，不要让多个进程同时打开设备。

```python
import asyncio
import math
import threading
import time


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for value in data:
        crc ^= value
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
    return crc


def with_crc(body: bytes) -> bytes:
    return body + crc16(body).to_bytes(2, "little")


class ModbusRegisterBus:
    def __init__(self, port, unit=1, timeout=0.5, frame_gap=0.004, *, clock=time):
        if (type(unit) is not int or not 1 <= unit <= 247 or
                not all(type(t) in (int, float) and math.isfinite(t) and t > 0
                        for t in (timeout, frame_gap))):
            raise ValueError("Invalid unit, timeout, or frame gap")
        self.clock = clock
        self.port = port
        self.unit = unit
        self.timeout = timeout
        self.frame_gap = frame_gap
        self.lock = threading.Lock()
        self.failed = False
        self.last_end = None
        self.port.write_timeout = timeout

    def _read_exact(self, length, deadline):
        data = bytearray()
        while len(data) < length:
            remaining = deadline - self.clock.monotonic()
            if remaining <= 0:
                raise TimeoutError("Incomplete Modbus response")
            self.port.timeout = min(remaining, 0.05)
            chunk = self.port.read(length - len(data))
            if self.clock.monotonic() >= deadline:
                raise TimeoutError("Modbus response deadline exceeded")
            data.extend(chunk)
        return bytes(data)

    def _exchange(self, function, register, value):
        if function not in (0x03, 0x06):
            raise ValueError("Only single-register 0x03/0x06 are implemented")
        if not all(type(n) is int and 0 <= n <= 0xFFFF for n in (register, value)):
            raise ValueError("Register and value must fit uint16")
        request = with_crc(
            bytes([self.unit, function])
            + register.to_bytes(2, "big")
            + value.to_bytes(2, "big")
        )
        with self.lock:
            if self.failed:
                raise RuntimeError("Bus faulted; inspect and resynchronize before reuse")
            try:
                if self.last_end is not None:
                    delay = self.frame_gap - (self.clock.monotonic() - self.last_end)
                    if delay > 0:
                        self.clock.sleep(delay)
                if self.port.write(request) != len(request):
                    raise IOError("Incomplete serial write")
                deadline = self.clock.monotonic() + self.timeout
                header = self._read_exact(3, deadline)
                if header[0] != self.unit:
                    raise ValueError("Unexpected device address")
                if header[1] == (function | 0x80):
                    response = header + self._read_exact(2, deadline)
                elif header[1] == function:
                    if function == 0x03:
                        if header[2] != 2:
                            raise ValueError("Expected exactly one register")
                        response = header + self._read_exact(4, deadline)
                    else:
                        response = header + self._read_exact(5, deadline)
                else:
                    raise ValueError("Unexpected function code")
                if crc16(response[:-2]) != int.from_bytes(response[-2:], "little"):
                    raise ValueError("CRC mismatch")
                if header[1] & 0x80:
                    raise RuntimeError(f"Device exception: {header[2]:#04x}")
                if function == 0x06 and response != request:
                    raise ValueError("Write echo mismatch")
                return response
            except Exception:
                # 超时后晚到的旧响应不能当作下一次响应，停止自动发送。
                self.failed = True
                raise
            finally:
                self.last_end = self.clock.monotonic()

    def read_register(self, register):
        response = self._exchange(0x03, register, 1)
        return int.from_bytes(response[3:5], "big")

    def write_register(self, register, value):
        self._exchange(0x06, register, value)

    async def read_register_async(self, register):
        return await asyncio.to_thread(self.read_register, register)

    async def write_register_async(self, register, value):
        await asyncio.to_thread(self.write_register, register, value)

    def close(self):
        with self.lock:
            self.failed = True
            self.port.close()
```

这里的 `timeout` 有两个用途。写操作用它限制阻塞时间，成功写完才开始计算整帧应答的截止时间。排队等待锁和帧间隔会再增加调用耗时。每次读取前用剩余时间收紧串口超时，返回后还要检查时钟。最后一个字节即使带着正确的 CRC，只要本程序读完它时已到截止时间，就按超时处理。这里测的是应用拿到字节的时刻，无法据此还原线上的精确到达时刻。

`frame_gap` 是事务间的保守等待值，不是通用波特率配置；应按设备手册、字符时间、RS-485 方向切换和适配器行为调整。这里没有实现完整的 RTU 帧间隔接收器或自动重新同步，不能直接替代经过验证的工业协议栈。

## 不接硬件也能先测 CRC

```python
from gripper_bus import crc16, with_crc

# Modbus 常用测试向量：01 03 00 00 00 0A，CRC 低字节先传
request = bytes.fromhex("01 03 00 00 00 0A")
assert crc16(request) == 0xCDC5
assert with_crc(request).hex(" ") == "01 03 00 00 00 0a c5 cd"
print("CRC test passed")
```

还应模拟短帧、CRC 错误、异常响应、错误设备 ID、超时和两个并发读请求，检查事务不会交错。

## 接入 PGC 时的检查顺序

1. 用稳定串口别名识别设备，确认波特率、校验位、停止位和从站地址。
2. 查对应型号/固件手册，先读取明确标为只读的状态或版本寄存器。
3. 记录请求与响应原始十六进制帧，先验证状态读取，再考虑写入。
4. 初始化、目标位置、速度和夹持力属于设备动作，应增加范围校验、状态确认、急停和安全空间检查。

原笔记中的 `0x0100`、`0x0103` 等地址及 `0–1000` 数值是设备相关配置，不是通用角度单位；没有手册确认时不要发送。

取消等待 `asyncio.to_thread` 的协程不会杀死工作线程。关闭总线、重新打开或恢复发送之前，必须确认在途事务已经结束；超时也不能证明设备未执行上一条命令，所以本例不自动重试运动写入。

参考：[pySerial API 与超时语义](https://pyserial.readthedocs.io/en/latest/pyserial_api.html)、[Modbus 官方规范入口](https://www.modbus.org/modbus-specifications)。


## 校验通过的应答也可能已经过期？ {#worked-case}

在假串口里让请求 A 读寄存器 10，请求 B 读寄存器 11。两次都向同一设备读一个保持寄存器。让 A 超时，等 B 发出后才送回 A 的正常应答。

功能码 `0x03` 的正常应答包含字节数和数据，没有回显起始寄存器地址。即使设备号、长度和 CRC 都正确，B 仍可能读到 A 的值。互斥锁只能阻止主动交错。超时后还要按设备时序恢复帧同步，在确认通道可复用前暂停下一次事务。

### 在假串口重放一条迟到的正常应答 {#offline-replay}

下载 [事务实现、原始帧与离线测试](modbus-replay.zip)，解压后进入 `modbus-replay`。用 `python crc_check.py` 检查校验向量，再用 `python serial_replay.py` 观察事件顺序。包内的 `Replay` 只从内存取字节，无需串口权限和 pySerial。

| 事件 | 模拟帧，十六进制 | 能分辨什么 |
| --- | --- | --- |
| A 请求 | `01 03 00 0a 00 01 a4 08` | 起始地址为 10 |
| B 请求 | `01 03 00 0b 00 01 f5 c8` | 起始地址为 11 |
| A 的应答 | `01 03 02 12 34 b5 33` | 值为 `0x1234`，帧中没有 10 |
| B 本应收到的应答 | `01 03 02 56 78 87 c6` | 值为 `0x5678`，帧中没有 11 |

先看 `test_stale_frame`。把 A 的应答直接喂给一个刚发出 B 的全新解析器，它会接受 `0x1234`。再看真正出现超时的那个实例，发包日志里只有 A。即使完整的 A 应答随后到达，B 也没有发出去。

`test_response_deadline` 用虚拟时钟把读取截止时间定在 10 ms。读完末字节若在第 9 ms，返回 `0x1234`。若刚好第 10 ms 或已经第 11 ms，抛出 `TimeoutError`。三次用的是同一条应答。

最后看 `test_cancel`。在 A 的工作线程进入读取后取消等待它的协程，再让 B 尝试拿锁。脚本等到 B 确实遇到锁才继续放行字节。日志应依次出现取消、B 等待、读完 A 的七个字节、发送 B。这里用线程事件决定先后，不依赖机器恰好调度得够快。

## 阅读自测与验收

<details class="blog-question">
<summary>1. 模拟串口已经收到了写请求，调用端却等不到完整应答。为什么不能马上重发？</summary>

命令可能已经执行，只是应答迟到或丢失。重发有重复动作的风险。本文总线对象会记录故障，停止自动发送。测试时分别注入短帧、错误 CRC、错误地址与异常响应，核对每种故障怎样上报。

[回看事务的校验和故障处理](#同步事务实现)

</details>

<details class="blog-question">
<summary>2. 两个协程都在用同一串口。取消第一个协程的等待后，第二个能立刻接管串口吗？</summary>

取消等待不会强制终止已在运行的工作线程。两次调用应共享同一个总线对象，锁要覆盖请求、应答和校验全过程。等待后台事务结束并确认总线状态后，才可复用或关闭端口。

[回看线程锁覆盖的代码范围](#同步事务实现)

</details>

**动手验收** 只用假串口重放四种故障和并发取消，保留按时间排序的收发日志。检查事务没有交错、故障后没有自动重发、关闭后没有残余访问。此测试只覆盖通信逻辑。
