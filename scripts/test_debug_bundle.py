"""Check the tutorial's line timing in Python. Does not start VS Code or a server."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import mock
import zipfile


BUNDLE = Path(__file__).resolve().parents[1] / "content/posts/vscode/debug/python-breakpoints.zip"


def before_and_after(file, expression, keys, args):
    lines = file.read_text(encoding="utf-8").splitlines()
    number, = [i for i, line in enumerate(lines, 1) if line.strip() == expression]
    rows = []

    def record(frame, event, _arg):
        if frame.f_code.co_filename != str(file):
            return None
        if event == "line" and frame.f_lineno in (number, number + 1):
            rows.append((frame.f_lineno - number, *(frame.f_locals.get(k) for k in keys)))
        return record

    with mock.patch.object(sys, "argv", [str(file), *args]), contextlib.redirect_stdout(io.StringIO()):
        previous = sys.gettrace()
        try:
            sys.settrace(record)
            runpy.run_path(str(file), run_name="__main__")
        finally:
            sys.settrace(previous)
    return rows


def main():
    with TemporaryDirectory(prefix="python-breakpoints-") as tmp:
        with zipfile.ZipFile(BUNDLE) as archive:
            archive.extractall(tmp)
        root = Path(tmp) / BUNDLE.stem
        launch = json.loads((root / ".vscode/launch.json").read_text(encoding="utf-8"))
        current, module, attach = launch["configurations"]
        assert current["program"] == "${file}" and "module" not in current
        assert module["cwd"] == current["cwd"] == "${workspaceFolder}" and "program" not in module
        assert attach["connect"] == {"host": "127.0.0.1", "port": 5678}
        rows = before_and_after(root / "debug_demo.py", "updated = raw + offset", ("raw", "offset", "updated"), [])
        assert rows == [(side, value, 2, value + 2 if side else None)
                        for value in [10, 20, 30] for side in [0, 1]]
        keys = ("step", "value", "total")
        args = module["args"]
        entry = root / "my_package/train.py"
        rows = before_and_after(entry, "total += value", keys, ["--config", str(root / args[1]), *args[2:]])
        assert rows[:6] == [(0, 1, 2, 0), (1, 1, 2, 2),
                            (0, 2, 4, 2), (1, 2, 4, 6),
                            (0, 3, 6, 6), (1, 3, 6, 12)]
        assert len(rows) == 20 and rows[-1] == (1, 10, 2, 38)
        command = [sys.executable, "-B", "-m", module["module"], *args[:-1]]
        for steps, total in [(2, 6), (10, 38)]:
            output = subprocess.check_output(command + [str(steps)], cwd=root, text=True, timeout=10)
            assert output.splitlines()[-1].endswith(f"total={total}")
            assert f"Module {entry}" in output and f"Config {root / args[1]}" in output
        failed = subprocess.run(command + ["0"], cwd=root, capture_output=True, text=True, timeout=10)
        assert failed.returncode == 2 and "positive step count" in failed.stderr
    print("Debug bundle passed: three calls, ten additions, 2/10-step module launches and invalid step count")


if __name__ == "__main__":
    main()
