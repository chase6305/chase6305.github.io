"""Offline Modbus transaction exercises distributed with gripper_bus.py.

Fixed frames come from the example, not from the encoder under test.
Python 3.9+ standard library only. Never opens a serial port.
"""
import asyncio
from contextlib import suppress
from threading import Event, Lock
import unittest

from gripper_bus import ModbusRegisterBus, crc16

A = bytes.fromhex("01 03 00 0a 00 01 a4 08")
B = bytes.fromhex("01 03 00 0b 00 01 f5 c8")
FIRST = bytes.fromhex("01 03 02 12 34 b5 33")
SECOND = bytes.fromhex("01 03 02 56 78 87 c6")


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Replay:
    def __init__(self, *responses, pause=False, last_at=None):
        self.clock = Clock()
        self.responses = iter(responses)
        self.pending = b""
        self.writes = []
        self.log = []
        self.last_at = last_at
        self.waiting, self.release = Event(), Event()
        if not pause:
            self.release.set()
        self.closed = False

    def write(self, data):
        if self.closed or self.pending:
            raise AssertionError("Port is closed or transaction is unfinished")
        self.log.append(f"send {data.hex(' ')}")
        self.writes.append(data)
        self.pending = next(self.responses)
        return len(data)

    def read(self, length):
        if self.closed or length < 1:
            raise AssertionError("Invalid read")
        self.waiting.set()
        if not self.release.wait(5):
            raise AssertionError("Replay barrier timed out")
        if not self.pending:
            self.clock.sleep(self.timeout)
            return b""
        # Simulate scheduling delay on return from the final read.
        if self.last_at is not None and len(self.pending) == 1:
            self.clock.now = self.last_at
        value, self.pending = self.pending[:1], self.pending[1:]
        self.log.append(f"recv {value.hex()}")
        return value

    def close(self):
        self.closed = True
        self.log.append("closed")

    def bus(self):
        return ModbusRegisterBus(self, timeout=0.010, frame_gap=0.004, clock=self.clock)


class WatchedLock:
    """Expose the second caller reaching the lock without relying on sleeps."""
    def __init__(self):
        self.lock = Lock()
        self.contended = Event()

    def __enter__(self):
        if self.lock.locked():
            self.contended.set()
        self.lock.acquire()
        return self

    def __exit__(self, *exc):
        self.lock.release()


class Transactions(unittest.TestCase):
    def test_bad_responses(self):
        for frame, error, reason in (
            ("01 03 02 12 34 b5 32", ValueError, "CRC"),
            ("02 03 02 12 34 f1 33", ValueError, "device address"),
            ("01 83 02 c0 f1", RuntimeError, "exception: 0x02"),
            ("01 04 02 00 23 f8 e9", ValueError, "function"),
            ("01 03 04 12 34 56 78 81 07", ValueError, "register"),
            ("01 03 02 12", TimeoutError, "deadline"),
        ):
            with self.subTest(frame=frame):
                port = Replay(bytes.fromhex(frame))
                bus = port.bus()
                with self.assertRaisesRegex(error, reason):
                    bus.read_register(10)
                self.assertTrue(bus.failed)
                with self.assertRaisesRegex(RuntimeError, "faulted"):
                    bus.read_register(11)
                self.assertEqual(port.writes, [A])
                print(frame, "->", reason, "blocked B")

    def test_response_deadline(self):
        for t in (0.009, 0.010, 0.011):
            port = Replay(FIRST, last_at=t)
            bus = port.bus()
            if t < bus.timeout:
                self.assertEqual(bus.read_register(10), 0x1234)
            else:
                with self.assertRaises(TimeoutError):
                    bus.read_register(10)
                self.assertTrue(bus.failed)
            print(f"last byte at {1000*t:.0f} ms, faulted={bus.failed}")

    def test_stale_frame(self):
        port = Replay(b"")
        bus = port.bus()
        with self.assertRaises(TimeoutError):
            bus.read_register(10)
        port.pending = FIRST  # a valid but late reply to A
        with self.assertRaisesRegex(RuntimeError, "faulted"):
            bus.read_register(11)
        self.assertEqual(port.writes, [A])
        self.assertEqual(port.pending, FIRST)
        self.assertEqual(crc16(FIRST), 0)
        # Counterexample: feed the late bytes to a fresh parser as if sent for B.
        wrong = Replay(FIRST)
        self.assertEqual(wrong.bus().read_register(11), 0x1234)
        self.assertEqual(wrong.writes, [B])
        print("fresh parser accepted stale A as B; faulted bus never sent B")

    def test_mismatched_write(self):
        # Playback only. A different register is echoed with a valid CRC.
        port = Replay(bytes.fromhex("01 06 00 0b 00 03 b8 09"))
        bus = port.bus()
        with self.assertRaisesRegex(ValueError, "echo"):
            bus.write_register(10, 3)
        self.assertTrue(bus.failed)
        self.assertEqual(len(port.writes), 1)

    def test_local_errors(self):
        port = Replay(FIRST)
        bus = port.bus()
        for bad in (-1, 65536, 2.5, False):
            with self.assertRaises(ValueError):
                bus.read_register(bad)
        for bad in (float("inf"), float("nan"), -1, 0):
            with self.assertRaises(ValueError):
                ModbusRegisterBus(port, timeout=bad)
        self.assertFalse(bus.failed)
        self.assertEqual(port.writes, [])
        self.assertEqual(bus.read_register(10), 0x1234)

    def test_cancel(self):
        asyncio.run(self.exercise_cancel())

    async def exercise_cancel(self):
        port = Replay(FIRST, SECOND, pause=True)
        bus = port.bus()
        bus.lock = WatchedLock()
        first = asyncio.create_task(bus.read_register_async(10))
        try:
            self.assertTrue(await asyncio.to_thread(port.waiting.wait, 3))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            port.log.append("waiter A cancelled")
            second = asyncio.create_task(bus.read_register_async(11))
            self.assertTrue(await asyncio.to_thread(bus.lock.contended.wait, 3))
            self.assertEqual(port.writes, [A])
            port.log.append("B waiting for lock")
        finally:
            port.release.set()
            with suppress(asyncio.CancelledError):
                await first
        self.assertEqual(await second, 0x5678)
        self.assertEqual(port.writes, [A, B])
        self.assertAlmostEqual(port.clock.now, 0.004)
        bus.close()
        before = list(port.log)
        with self.assertRaisesRegex(RuntimeError, "faulted"):
            await bus.read_register_async(10)
        self.assertEqual(port.log, before)
        self.assertTrue(port.closed)
        print(" -> ".join(port.log))


if __name__ == "__main__":
    unittest.main(verbosity=2)
