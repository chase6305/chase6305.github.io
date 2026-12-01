"""Replay exact-text edits with CoreCoder 0.29.0 at commit 3082637.

Run with the article's virtual environment. --json emits the recorded cases
used in the article. All source, test reports and checkpoints are temporary.
"""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from corecoder import checkpoints
from corecoder.agent import Agent
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.edit import EditFileTool

LINE = "    return a - b"
SOURCE = f"def add(a, b):\n{LINE}\n\n\ndef subtract(a, b):\n{LINE}\n"
OLD_TEXT = {"line": LINE, "add": f"def add(a, b):\n{LINE}",
            "subtract": f"def subtract(a, b):\n{LINE}"}
TESTS = """from ops import add, subtract

def test_add():
    assert add(7, 2) == 9

def test_subtract():
    assert subtract(7, 2) == 5
"""


def run_tests(directory):
    env = dict(os.environ, PYTEST_ADDOPTS="", PYTEST_PLUGINS="", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    report = directory / "cases.xml"
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-m", "pytest", "-q", "-c", os.devnull,
         "--noconftest", "-p", "no:cacheprovider", "--junitxml", str(report), "test_ops.py"],
        cwd=directory, env=env, capture_output=True, text=True, timeout=30, check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stdout + result.stderr)
    rows = list(ElementTree.parse(report).iter("testcase"))
    if len(rows) != 2 or any(case.find("error") is not None or case.find("skipped") is not None for case in rows):
        raise RuntimeError(f"Both tests must run to an assertion:\n{result.stdout}")
    cases = {case.attrib["name"]: "failed" if case.find("failure") is not None else "passed"
             for case in rows}
    if set(cases) != {"test_add", "test_subtract"} or result.returncode != int("failed" in cases.values()):
        raise RuntimeError(f"Unexpected pytest report: {cases}, exit {result.returncode}")
    return cases


def try_edit(path, target, gate):
    asked = []

    def consent(name, arguments):
        if name != "edit_file" or arguments["file_path"] != str(path):
            raise ValueError("Unexpected permission request")
        asked.append(name)
        return "deny" if gate == "deny" else "once"

    old = OLD_TEXT[target]
    call = ToolCall("edit-1", "edit_file", {
        "file_path": str(path), "old_string": old, "new_string": old.replace("a - b", "a + b"),
    })
    model = ScriptedLLM([LLMResponse(tool_calls=[call]), LLMResponse(content="Done.")])
    agent = Agent(llm=model, tools=[EditFileTool()], permission=Permission(ask=consent))
    agent.plan_mode = gate == "plan"
    agent.chat("Fix add without changing subtract.")
    sent = agent.messages[1]["tool_calls"][0]
    arguments = json.loads(sent["function"]["arguments"])
    receipts = [m for m in agent.messages if m.get("tool_call_id") == "edit-1"]
    if sent["id"] != "edit-1" or len(receipts) != 1 or len(asked) != int(gate != "plan"):
        raise RuntimeError("Unexpected receipt or permission request count")
    return receipts[0]["content"].replace(str(path), "ops.py"), len(asked), arguments


def run_case(directory, target, gate):
    directory.mkdir()
    path = directory / "ops.py"
    original = SOURCE.replace("\n", "\r\n").encode()
    path.write_bytes(original)
    (directory / "test_ops.py").write_text(TESTS, encoding="utf-8")
    receipt, prompts, arguments = try_edit(path, target, gate)
    prefix = {"plan": "Plan mode is on", "deny": "Permission denied"}.get(
        gate, "Error: old_string appears 2 times" if target == "line" else "Edited ops.py"
    )
    if not receipt.startswith(prefix):
        raise RuntimeError(receipt)

    functions = runpy.run_path(str(path))
    values = [functions["add"](7, 2), functions["subtract"](7, 2)]
    tests = run_tests(directory)
    changed = gate == "allow" and target != "line"
    expected = [9 if changed and target == "add" else 5, 9 if changed and target == "subtract" else 5]
    pending = checkpoints.pending()
    if (values != expected or pending != int(changed) or
            (path.read_bytes() != original) != changed or
            tests["test_add"] != ("passed" if expected[0] == 9 else "failed") or
            tests["test_subtract"] != ("passed" if expected[1] == 5 else "failed")):
        raise RuntimeError(f"Inconsistent edit: {target}/{gate}, {values}, {tests}, {pending}")

    undo = checkpoints.undo().replace(str(path), "ops.py")
    if path.read_bytes() != original or checkpoints.pending() != 0:
        raise RuntimeError("Undo did not restore the original bytes and empty the stack")
    if undo != ("Restored ops.py." if changed else "Nothing to undo."):
        raise RuntimeError(undo)
    return {"target": target, "gate": gate, "old_string": arguments["old_string"],
            "new_string": arguments["new_string"], "prompts": prompts, "receipt": receipt,
            "values": values, "tests": tests, "checkpoints": pending, "undo": undo}


def check_manual_edit(root):
    path = root / "ops.py"
    path.write_text(SOURCE, encoding="utf-8")
    try_edit(path, "add", "allow")
    edited = path.read_bytes()
    manual = edited + b"# keep this note\n"
    path.write_bytes(manual)
    # A fresh interpreter loads the persisted stack. Redirect only the article's
    # checkpoint file, exactly as in the editing process.
    code = """from pathlib import Path
import json
from corecoder import checkpoints
checkpoints.CHECKPOINTS_FILE = Path.cwd() / "checkpoints.json"
print(json.dumps([checkpoints.undo(), checkpoints.pending()]))
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=root,
                            capture_output=True, text=True, check=True, timeout=30)
    message, pending = json.loads(result.stdout)
    if "file changed after the edit" not in message or pending != 1 or path.read_bytes() != manual:
        raise RuntimeError("A restarted undo must retain the edited file, note and checkpoint")
    return {"undo": message.replace(str(path), "ops.py"), "checkpoints": pending, "note_kept": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the full receipts and measurements")
    parser.add_argument("--check", metavar="JSON", type=Path, help="compare the measurements with a saved JSON file")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="corecoder-edit-") as directory:
        root = Path(directory).resolve()
        # Isolate the in-memory stack too if the probe is called twice in one process.
        with (patch.multiple(checkpoints, CHECKPOINTS_FILE=root / "checkpoints.json", _stack=[], _loaded=False),
              patch("corecoder.tools.edit._changed_files", set())):
            cases = [run_case(root / f"{gate}-{target}", target, gate)
                     for gate in ("allow", "deny", "plan") for target in OLD_TEXT]
            manual = check_manual_edit(root)
    records = {"cases": cases, "manual": manual}
    if args.check and records != json.loads(args.check.read_text(encoding="utf-8")):
        raise SystemExit("Recorded edit cases differ from " + str(args.check))
    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
    else:
        print("条件 / 旧文本 | 授权询问 | add(7,2), subtract(7,2) | test_add, test_subtract | 检查点 | 撤销")
        for c in cases:
            print(f"{c['gate']}/{c['target']} | {c['prompts']} | {c['values']} | "
                  f"{c['tests']['test_add']}, {c['tests']['test_subtract']} | {c['checkpoints']} | {c['undo']}")
        print(f"手改后在新进程撤销 | {manual['undo']} | 检查点 {manual['checkpoints']}")


if __name__ == "__main__":
    main()
