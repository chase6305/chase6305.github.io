#!/usr/bin/env python3
"""Exercise article downloads offline without GPUs, display servers, network or devices."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

POSTS = Path(__file__).resolve().parents[1] / "content/posts"


def run(file, *args, success=True):
    result = subprocess.run([sys.executable, "-B", file.name, *args], cwd=file.parent,
                            text=True, capture_output=True, timeout=20)
    if (result.returncode == 0) != success:
        raise AssertionError(f"{file}: {result.stdout}\n{result.stderr}")
    return result.stdout


class Practice(unittest.TestCase):
    def test_addresses(self):
        file = POSTS / "network-protocol/fixed_IP/prefix_check.py"
        with redirect_stdout(io.StringIO()):
            check = runpy.run_path(str(file))["same_link_candidates"]
        for last in (1, 10, 126, 129, 130, 254):
            for prefix in (24, 25):
                robot = f"192.168.50.{last}/{prefix}"
                for wifi in (1, 50):
                    self.assertEqual(check("192.168.50.2/24", robot, f"192.168.{wifi}.5/24"),
                                     (True, last < 128 or prefix == 24, wifi == 50))

    def test_frames_and_routes(self):
        file = POSTS / "network-protocol/tcp-udp-introduction/frame_splits.py"
        self.assertIn("378 split pairs, 27 end positions", run(file))
        decode = runpy.run_path(str(file))["decode_chunks"]
        self.assertEqual(decode([b"\0\0\0\0"], 0), [b""])
        self.assertEqual(decode([b"\0\0\0\x03X\0Y"], 3), [b"X\0Y"])
        with self.assertRaises(ValueError):
            decode([b"\0\0\0\x03X\0Y"], 2)
        with self.assertRaises(ValueError):
            decode([b"\0\0\0\0"], -1)
        route = POSTS / "ai/algorithms/overview/path_choice.py"
        self.assertEqual(len(run(route).splitlines()), 5)
        choose = runpy.run_path(str(route))["choose"]
        for x in range(101):
            graph = {"S": [("B", 2), ("A", 1)], "A": [("G", x)],
                     "B": [("C", 2)], "C": [("G", 2)]}
            self.assertEqual(choose(graph, False), ("SAG", 2))
            path, cost = choose(graph, True)
            self.assertEqual(cost, min(x + 1, 6))
            self.assertEqual(cost, {"SAG": x + 1, "SBCG": 6}[path])

    def test_usb_roles(self):
        file = POSTS / "dialout/udev/serial_roles.py"
        self.assertEqual(run(file).splitlines(), ["A 0 P1 0", "A 1 P1 1", "A 1 P1 0",
                         "expected one port, got [0, 1]", "expected one port, got []", "D/01 1"])
        with redirect_stdout(io.StringIO()):
            example = runpy.run_path(str(file))
        for order in (example["ports"], example["ports"][::-1]):
            resolve = example["resolve"]
            self.assertEqual(resolve(order, serial="D", interface="00"), 0)
            for bad in ({}, {"serial": ""}, {"serial": "D"}, {"serial": "E"}):
                with self.assertRaises(ValueError):
                    resolve(order, **bad)

    def test_environment(self):
        with TemporaryDirectory(prefix="test-environment-") as folder:
            with zipfile.ZipFile(POSTS / "vscode/two-env/environment-check.zip") as bundle:
                bundle.extractall(folder)
            file = Path(folder) / "environment-check/env_report.py"
            config = json.loads((file.parent / ".vscode/launch.json").read_text())
            launch, = config["configurations"]
            self.assertEqual(launch["program"], "${workspaceFolder}/env_report.py")
            self.assertEqual(launch["cwd"], "${workspaceFolder}")
            run(file, "snapshot", "numpy", "--save", "new.json")
            data = json.loads(run(file, *launch["args"]))
            self.assertEqual(data, json.loads((file.parent / "debug.json").read_text()))
            self.assertEqual(json.loads(run(file, "compare", "new.json", "debug.json")), {})
            before = (file.parent / "debug.json").read_bytes()
            run(file, *launch["args"], success=False)
            self.assertEqual(before, (file.parent / "debug.json").read_bytes())
            run(file, "snapshot", "os.path", success=False)
            run(file, "snapshot", "math", "--save", "math.json")
            run(file, "compare", "new.json", "math.json", success=False)
            (file.parent / "unused_module.py").write_text('raise RuntimeError("imported")')
            result = json.loads(run(file, "snapshot", "unused_module"))
            self.assertEqual(Path(result["module_origin"]).name, "unused_module.py")

    def test_kit_sequence_with_stubs(self):
        # Exercise the published script's control flow without loading an installed Kit.
        import builtins
        from types import SimpleNamespace
        check = runpy.run_path(str(POSTS / "isaaclab/UsdContext/usd_startup.py"))["inspect_usd"]
        original = builtins.__import__
        for fault in ("startup", "import", "context", "stage", "no-class", "empty", "ready"):
            events = []
            output = io.StringIO()

            def factory(*, headless):
                self.assertIs(headless, True)
                events.append("launch")
                if fault == "startup":
                    raise RuntimeError("startup")
                return SimpleNamespace(app=SimpleNamespace(close=lambda: events.append("close")))

            def stage():
                events.append("stage")
                if fault == "stage":
                    raise RuntimeError("stage")
                return None if fault == "empty" else object()

            def context():
                events.append("context")
                return None if fault == "context" else SimpleNamespace(get_stage=stage)

            def load(name, *args, **kwargs):
                if name == "isaaclab.app":
                    return SimpleNamespace(AppLauncher=factory)
                if name == "omni.usd":
                    events.append("import")
                    if fault == "import":
                        raise ImportError("missing")
                    usd = SimpleNamespace(get_context=context)
                    if fault != "no-class":
                        usd.UsdContext = object
                    return SimpleNamespace(usd=usd)
                return original(name, *args, **kwargs)

            with self.subTest(fault=fault), patch.object(builtins, "__import__", load), redirect_stdout(output):
                if fault in ("startup", "import", "context", "stage"):
                    error = ImportError if fault == "import" else RuntimeError
                    with self.assertRaises(error):
                        check()
                else:
                    check()
                    self.assertIn(f"class exported {fault != 'no-class'}", output.getvalue())
                    self.assertIn(f"stage present {fault != 'empty'}", output.getvalue())
            calls = ["launch", "import", "context", "stage"]
            expected = calls[:{"startup": 1, "import": 2, "context": 3}.get(fault, 4)]
            if fault != "startup":
                expected.append("close")
            self.assertEqual(events, expected)

    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_owned_children(self):
        output = run(POSTS / "process/pid/child_identity.py")
        self.assertEqual(output.count("finished, status 0, reaped"), 2)
        self.assertEqual(output.count("start ticks"), 2)

    def test_diagnostic_records(self):
        def table(path, columns):
            with (POSTS / path).open(encoding="utf-8", newline="") as file:
                rows = list(csv.reader(file))
            self.assertEqual({len(row) for row in rows}, {columns})
            return rows[1:]
        device = table("nvidia/no_devices/device-record.csv", 15)
        self.assertEqual(len(device), 7)
        self.assertEqual(device[1][3:10], device[2][3:10])
        self.assertNotEqual(device[1][11], device[2][11])
        sessions = {}
        for boot, attempt, account, desktop, delay, _, event, result in table("vscode/gdm/login-events.csv", 8):
            key = boot, attempt, account, desktop
            rows = sessions.setdefault(key, [])
            if rows:
                self.assertGreater(int(delay), rows[-1][0])
            rows.append((int(delay), event, result))
        self.assertEqual([len(r) for r in sessions.values()], [5, 5, 5, 3])
        self.assertEqual(sessions["甲", "01", "A", "Wayland"][3][0], 420)
        self.assertEqual(sessions["乙", "01", "A", "Wayland"][1][-1], "失败")


if __name__ == "__main__":
    unittest.main(verbosity=2)
