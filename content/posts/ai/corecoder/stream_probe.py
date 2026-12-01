"""Trace a streamed pair of reads on a loopback HTTP endpoint (CoreCoder 3082637).

Use the article's virtual environment. The built-in HTTP server listens only on
127.0.0.1 and serves fixed SSE events. No provider credentials are used.
"""

import argparse
import json
import os
from collections import Counter
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from unittest.mock import patch

from corecoder.agent import Agent
from corecoder.llm import LLM
from corecoder.permissions import Permission
from corecoder.tools.read import ReadFileTool
from openai import APIConnectionError, OpenAI

PREFIX = "正在读。"
FINAL = "读完了。"
SOURCE = "def add(a, b):\n    return a + b\n\n\ndef subtract(a, b):\n    return a - b\n"


def call_fragment(index, arguments, call_id=None):
    function = {"arguments": arguments}
    call = {"index": index, "function": function}
    if call_id is not None:
        call.update(id=call_id, type="function")
        function["name"] = "read_file"
    return {"tool_calls": [call]}


def response_body(model, deltas, *, finish):
    events = []
    for delta in deltas:
        chunk = {"id": "fixture", "created": 0, "object": "chat.completion.chunk", "model": model,
                 "choices": [{"index": 0, "delta": delta}]}
        events.append("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n")
    if finish:
        events.append("data: [DONE]\n\n")
    return "".join(events).encode("utf-8")


def handler_for(scenario, path, requests):
    class Endpoint(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            model = request["model"]
            has_receipts = request["messages"][-1]["role"] == "tool"
            if scenario == "busy" and model == "primary" and not has_receipts:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"busy","type":"temporary"}}')
                return

            head = '{"file_path":' + json.dumps(str(path)) + ',"offset":'
            deltas = [
                {"content": PREFIX}, call_fragment(1, head, "sub-line"), call_fragment(0, head, "add-line"),
                call_fragment(1, '5,"limit":1}'), call_fragment(0, '1,"limit":1}'),
            ]
            if has_receipts:
                deltas = [{"content": FINAL}]
            cut = scenario == "always-cut" or (scenario == "cut-once" and len(requests) == 1)
            body = response_body(model, deltas[:2] if cut else deltas, finish=not cut)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            # The wire case closes the socket after two complete SSE events but
            # before the declared HTTP body is complete.
            self.send_header("Content-Length", str(len(body) + (64 if cut else 0)))
            self.end_headers()
            self.wfile.write(body)

    return Endpoint


class CountedRead(ReadFileTool):
    def __init__(self):
        self.offsets = []
        self.lock = Lock()

    def execute(self, file_path: str, offset: int = 1, limit: int = 2000) -> str:
        with self.lock:
            self.offsets.append(offset)
        return super().execute(file_path, offset, limit)


def run_case(scenario, path, trace):
    requests = []
    with HTTPServer(("127.0.0.1", 0), handler_for(scenario, path, requests)) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            # Forward two settings to the real SDK so only CoreCoder retries.
            with patch("corecoder.llm.OpenAI", partial(OpenAI, max_retries=0, timeout=5)):
                model = LLM(model="primary", api_key="offline-fixture", base_url=base, fallback_models=["backup"])
            with model.client:
                read = CountedRead()
                agent = Agent(llm=model, tools=[read], permission=Permission())
                visible = []
                try:
                    outcome = agent.chat("Read the two function signatures.", on_token=visible.append)
                except Exception as error:
                    if scenario not in ("cut-once", "always-cut") or (
                            not isinstance(error, APIConnectionError) and type(error).__name__ != "RemoteProtocolError"):
                        raise
                    outcome = type(error).__name__
        finally:
            server.shutdown()
            thread.join()

    models = [request["model"] for request in requests]
    expected = {"normal": ["primary"] * 2, "busy": ["primary"] * 3 + ["backup", "primary"],
                "cut-once": ["primary"] * 3, "always-cut": ["primary"] * 3}
    # Older SDKs propagate the transport exception directly after the first cut.
    if outcome == "RemoteProtocolError":
        expected[scenario] = ["primary"]
    calls = [m for m in requests[-1]["messages"] if m.get("tool_calls")]
    receipts = [(m["tool_call_id"], m["content"].splitlines()[0]) for m in requests[-1]["messages"]
                if m["role"] == "tool"]
    expected_ids = ["add-line", "sub-line"]
    expected_receipts = list(zip(expected_ids, ["1\tdef add(a, b):", "5\tdef subtract(a, b):"]))
    if models != expected[scenario]:
        raise RuntimeError(f"{scenario}: unexpected requests {models}")
    before_receipts = requests[:-1] if outcome == FINAL else requests
    if any(req["messages"] != requests[0]["messages"] for req in before_receipts):
        raise RuntimeError("A restarted request unexpectedly carried a partial response")
    if outcome != FINAL:
        if (read.offsets or receipts or calls or visible != [PREFIX] * len(models) or
                (outcome == "APIConnectionError" and scenario != "always-cut") or
                [message["role"] for message in agent.messages] != ["user"]):
            raise RuntimeError(f"Unexpected interrupted state: {outcome}, {read.offsets}, {visible}")
    else:
        expected_text = [PREFIX] * (2 if scenario == "cut-once" else 1) + [FINAL]
        if (visible != expected_text or outcome != FINAL or Counter(read.offsets) != Counter([1, 5]) or
                receipts != expected_receipts or len(calls) != 1 or calls[0]["content"] != PREFIX or
                [call["id"] for call in calls[0]["tool_calls"]] != expected_ids or
                [m["role"] for m in agent.messages] != ["user", "assistant", "tool", "tool", "assistant"]):
            raise RuntimeError(f"{scenario}: unexpected transcript: {visible}, {read.offsets}, {receipts}")
    print(f"{scenario:10} | {' → '.join(models)} | {visible.count(PREFIX)} | "
          f"{sorted(read.offsets)} | {[call_id for call_id, _ in receipts]} | {outcome}")

    if trace:
        print(f"  Visible text: {''.join(visible)}")
        for call_id, line in receipts:
            print(f"  {call_id}: {line}")
        print("  Final history:", [m["role"] for m in agent.messages])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="show visible text, paired receipts and final history roles")
    args = parser.parse_args()
    print(f"corecoder {version('corecoder')}, openai {version('openai')}")
    with TemporaryDirectory(prefix="corecoder-stream-") as directory:
        path = Path(directory).resolve() / "ops.py"
        path.write_text(SOURCE, encoding="utf-8")
        # Keep this local connection local even when the shell has an HTTP proxy.
        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
            print("条件 | HTTP 请求所用模型 | 可见前缀次数 | 读取行号 | 下轮回执 ID | 结果")
            for scenario in ("normal", "busy", "cut-once", "always-cut"):
                run_case(scenario, path, args.trace)


if __name__ == "__main__":
    main()
