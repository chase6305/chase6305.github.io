"""Trace one tool receipt through truncation, saving and resuming (CoreCoder 3082637).

Use the article's Python environment. Every file is created in a temporary
directory. The scripted responses make no network calls.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from corecoder import session
from corecoder.agent import Agent
from corecoder.context import ContextManager, estimate_tokens
from corecoder.demo import ScriptedLLM
from corecoder.llm import LLMResponse, ToolCall
from corecoder.permissions import Permission
from corecoder.tools.read import ReadFileTool


ASSERTION = "assert 89 == 55"
READ_REQUEST = "Read the test log."
FOLLOWUP = "Check the relevant line of the log again."


class RecordingModel(ScriptedLLM):
    def __init__(self, call):
        super().__init__([LLMResponse(content="", tool_calls=[call]), LLMResponse(content="Read complete.")])
        self.receipts = []

    def chat(self, messages, **kwargs):
        # Copy strings now: the compactor later rewrites the message dictionaries in place.
        self.receipts.append({m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"})
        return super().chat(messages, **kwargs)


def read_turn(path, budget, *, saved=None, line=None):
    arguments = {"file_path": str(path)}
    if line is not None:
        arguments.update(offset=line, limit=1)
    call = ToolCall(id="log" if saved is None else "line", name="read_file", arguments=arguments)
    model = RecordingModel(call)
    agent = Agent(llm=model, tools=[ReadFileTool()], permission=Permission(), max_context_tokens=budget)
    if saved is not None:
        agent.messages = saved.messages  # the assignment used by the CLI's -r path
    agent.chat(READ_REQUEST if saved is None else FOLLOWUP)
    return agent.messages, model.receipts


def write_log(path, line):
    # The long line stays in the middle in both fixtures; only lines 5 and 8 swap.
    lines = ["pytest", "test_fib.py", "collected 1 item", "trace " + "x" * 1600,
             "E       " + ASSERTION, "end of trace", "test_tenth FAILED", "fixture teardown", "1 failed"]
    if line == 8:
        lines[4], lines[7] = lines[7], lines[4]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_case(path, line, budget, *, expect_truncation):
    write_log(path, line)
    history, requests = read_turn(path, budget)
    session_id = session.save_session(history, "scripted-demo")
    saved = session.read_session(session_id)
    if saved.messages != history:
        raise ValueError("Saved JSON does not match the message buffer")

    first_receipt = requests[1]["log"]
    in_request = ASSERTION in first_receipt
    truncated = "9 lines, snipped to save context" in first_receipt
    expected_lines = 7 if expect_truncation else 9
    if truncated != expect_truncation or len(first_receipt.splitlines()) != expected_lines:
        raise RuntimeError(f"Unexpected receipt length at line {line}, budget {budget}")
    if "1 failed" not in first_receipt:
        raise RuntimeError("The final pytest status disappeared")
    in_json = any(m.get("tool_call_id") == "log" and ASSERTION in m["content"] for m in saved.messages)
    in_export = ASSERTION in saved.to_markdown()

    _, resumed = read_turn(path, budget, saved=saved, line=line)
    in_resumed_request = ASSERTION in resumed[0]["log"]
    recovered = ASSERTION in resumed[1]["line"]
    if session.read_session(session_id).messages != history:
        raise RuntimeError("Resuming changed the saved snapshot on disk")
    in_kept_lines = line <= 3 or line > 6
    if in_request != (not expect_truncation or in_kept_lines) or in_json != in_request:
        raise RuntimeError("Initial request and saved history do not match the expected evidence")
    if in_resumed_request != in_kept_lines or not recovered or in_export:
        raise RuntimeError("Unexpected evidence after resume, reread or export")
    label = "高于阈值 1" if expect_truncation else "恰好半满"
    observations = (truncated, in_request, in_json, in_resumed_request, recovered, in_export)
    print(f"第 {line} 行/{label}", *("有" if seen else "无" for seen in observations), sep=" | ")


def check_single_line(path):
    # Keep all the original text, but remove its line boundaries.
    write_log(path, 5)
    path.write_text(" ".join(path.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
    history, requests = read_turn(path, 128)
    estimate = estimate_tokens(history)
    changed = ContextManager(max_tokens=128).maybe_compress(history)
    if changed or len(history) != 4 or estimate <= 128 or ASSERTION not in requests[1]["log"]:
        raise RuntimeError("Unexpected result for a one-line receipt")
    print(f"单行对照 | 4 条历史消息 | 估算 {estimate}，预算 128 | /compact 同一路径返回 {changed}")


def main():
    with TemporaryDirectory(prefix="corecoder-context-") as directory:
        path = Path(directory) / "pytest.log"
        write_log(path, 5)
        # Calibrate from a real, uncompressed turn. The final text was generated
        # AFTER the receipt was sent. It does not contribute to the boundary here.
        history, _ = read_turn(path, 128_000)
        estimate = estimate_tokens(history[:-1])
        print(f"原始估算 E={estimate}，恰好半满的预算为 {2 * estimate}")
        print("条件 | 截短标记 | 首次读后见断言 | 存档见断言 | 续聊见断言 | 定点重读见断言 | 导出见断言")
        with patch.object(session, "SESSIONS_DIR", Path(directory) / "sessions"):
            run_case(path, 5, 2 * estimate, expect_truncation=False)
            run_case(path, 5, 2 * estimate - 2, expect_truncation=True)
            run_case(path, 8, 2 * estimate - 2, expect_truncation=True)
        check_single_line(path)


if __name__ == "__main__":
    main()
