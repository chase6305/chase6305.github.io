"""Offline receipt experiment for CoreCoder 0.29.0 (3082637), on Linux/macOS.

Install the article's CoreCoder checkout with its dev dependencies. Run
python -B feedback_probe.py --receipts to also see the real tool messages.
"""

import argparse
import shlex
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from corecoder.agent import Agent
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.bash import BashTool
from corecoder.tools.read import ReadFileTool


FIB = """def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""

TEST = """from pathlib import Path
from fib import fib

def test_tenth():
    actual = fib(10)
    Path(__file__).with_name("observed.txt").write_text(str(actual))
    assert actual == 55
"""


def request(call_id, tool, **arguments):
    return LLMResponse(content="", tool_calls=[ToolCall(call_id, tool, arguments)])


class ReceiptReader:
    """Choose the next action from the latest message without seeing the case label."""

    def __init__(self, implementation, command):
        self.implementation = implementation
        self.command = command

    def chat(self, messages, **kwargs):
        last = messages[-1]
        if last["role"] == "user":
            return request("test", "bash", command=self.command)

        receipt = last["content"]
        if last["tool_call_id"] == "inspect":
            return LLMResponse(content=f"查到循环边界：{receipt.splitlines()[0]}")
        if receipt.startswith("Permission denied:"):
            return LLMResponse(content="未获执行授权")
        if receipt.endswith("[exit code: 5]"):
            return LLMResponse(content="未收集到测试")
        if receipt.endswith("[exit code: 1]") and "test_tenth" in receipt:
            return request("inspect", "read_file", file_path=str(self.implementation),
                           offset=3, limit=1)
        if receipt.startswith(".") and receipt.splitlines()[-1].startswith("1 passed in "):
            return LLMResponse(content="测试通过")
        return LLMResponse(content=f"未识别的 pytest 回执：{receipt}")


def run_case(directory, case, show_receipts):
    implementation = directory / "fib.py"
    source = FIB.replace("range(n)", "range(n + 1)") if case == "off-by-one" else FIB
    implementation.write_text(source, encoding="utf-8")
    test_file = directory / "test_fib.py"
    test = TEST.replace("def test_tenth", "def check_tenth") if case == "empty" else TEST
    test_file.write_text(test, encoding="utf-8")

    # Use the active interpreter and run only the new fixture, even if launched from another project.
    args = [sys.executable, "-I", "-B", "-m", "pytest", "-q", "--color=no",
            "-c", "/dev/null", "--noconftest", "-p", "no:cacheprovider",
            "--rootdir", str(directory), str(test_file)]
    command = "PYTEST_ADDOPTS='' PYTEST_PLUGINS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 " + shlex.join(args)

    def consent(tool, arguments):
        if case != "denied" and tool == "bash" and arguments == {"command": command}:
            return "once"
        return "deny"

    agent = Agent(llm=ReceiptReader(implementation, command), tools=[BashTool(), ReadFileTool()],
                  permission=Permission(ask=consent), max_rounds=3)
    reply = agent.chat("请运行测试。有断言失败时，读出循环边界。")
    receipts = [m for m in agent.messages if m["role"] == "tool"]
    observed_file = directory / "observed.txt"
    observed = observed_file.read_text() if observed_file.exists() else None
    ids = [m["tool_call_id"] for m in receipts]
    print(f"{case:12}  {' → '.join(ids):16}  observed={observed}  {reply}")
    if show_receipts:
        for message in receipts:
            print(f"  [{message['tool_call_id']}] {message['content']}")

    expected = {
        "pass": (["test"], "55", "测试通过"),
        "off-by-one": (["test", "inspect"], "89", "for _ in range(n + 1):"),
        "empty": (["test"], None, "未收集到测试"),
        "denied": (["test"], None, "未获执行授权"),
    }
    expected_ids, expected_value, expected_text = expected[case]
    if ids != expected_ids or observed != expected_value or expected_text not in reply:
        raise RuntimeError(f"{case}: unexpected result; run with --receipts to inspect")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", action="store_true", help="print the full tool responses")
    args = parser.parse_args()
    for case in ("pass", "off-by-one", "empty", "denied"):
        with TemporaryDirectory(prefix="corecoder-feedback-") as directory:
            run_case(Path(directory), case, args.receipts)


if __name__ == "__main__":
    main()
