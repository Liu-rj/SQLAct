"""Run one Codex session in the sandbox through `codex app-server`, and count its tokens.

The app server is the agent of the Codex CLI behind a JSON protocol. It reports the token use after every model call, so
that the use of a session that runs out of time is known too.
"""

import json
import selectors
import subprocess
import time

from baselines.agent import openai_cost
from runner_utils.sandbox.claude_cli import stop_process


class EventCollector:
    def __init__(self):
        self.calls = []         # the token use of each model call
        self.total = None       # and of the session so far
        self.messages = {}
        self.tools = set()
        self.models = set()
        self.thread_id = None
        self.turn = None
        self.settings = {}
        self.errors = []
        self.malformed_lines = 0

    def add(self, event):
        params = event.get("params") or {}
        method = event.get("method")
        if event.get("id") == 2 and isinstance(event.get("result"), dict):      # the reply to thread/start
            result = event["result"]
            self.thread_id = (result.get("thread") or {}).get("id")
            self.settings = {key: result.get(key) for key in ("model", "reasoningEffort", "instructionSources")}
            self.models.add(result.get("model"))
        if method == "thread/tokenUsage/updated":
            use = params.get("tokenUsage") or {}
            if isinstance(use.get("total"), dict) and use["total"] != self.total:   # an update can come twice
                self.total = use["total"]
                self.calls.append(use.get("last") or {})
        if method == "item/completed":
            item = params.get("item") or {}
            if item.get("type") == "agentMessage":
                self.messages[item.get("id")] = item
            if item.get("type") in ("commandExecution", "fileChange", "mcpToolCall", "dynamicToolCall"):
                self.tools.add(item.get("id"))
        if method == "turn/completed":
            self.turn = params.get("turn") or {}
            if self.turn.get("error"):
                self.errors.append(self.turn["error"])
        if method == "error":
            self.errors.append(params)
        if method == "model/rerouted":
            self.models.add(params.get("toModel"))
        if event.get("error"):
            self.errors.append(event["error"])

    def completed(self):
        return self.turn is not None and self.turn.get("status") == "completed"

    def cost(self):
        """Dollars at OpenAI's list prices. A login of a ChatGPT plan is not billed by token."""
        total = 0
        for call in self.calls:
            prompt, cached = call.get("inputTokens") or 0, call.get("cachedInputTokens") or 0
            # Codex can leave out the cache writes. OpenAI writes every new part of a prompt to its cache.
            written = call.get("cacheWriteInputTokens") or prompt - cached
            cost = openai_cost(self.settings.get("model"), prompt, cached, written, call.get("outputTokens") or 0)
            if cost is None:
                return None
            total += cost
        return total

    def summary(self):
        final = [message for message in self.messages.values() if message.get("phase") == "final_answer"]
        messages = final or list(self.messages.values())[-1:]
        total = self.total or {}
        prompt, output = total.get("inputTokens"), total.get("outputTokens")
        return {
            "answer": "\n".join(message.get("text", "") for message in messages) if self.completed() else "",
            "errors": self.errors, "model": self.settings.get("model"),
            "response_models": sorted(filter(None, self.models)), "effort_observed": self.settings.get("reasoningEffort"),
            "instruction_sources": self.settings.get("instructionSources"), "session_id": self.thread_id,
            "observed_tool_calls": len(self.tools), "malformed_lines": self.malformed_lines,
            "usage_status": "unknown" if self.total is None else "complete" if self.completed() else "partial",
            "llm_calls": len(self.calls) if self.calls else None,
            "prompt_tokens": prompt, "cache_read_input_tokens": total.get("cachedInputTokens"),
            "cache_creation_input_tokens": total.get("cacheWriteInputTokens"), "completion_tokens": output,
            "reasoning_tokens": total.get("reasoningOutputTokens"),
            "total_tokens": prompt + output if self.total else None, "cost_usd": self.cost() if self.calls else None,
        }


def run_codex(sandbox, prompt, artifact, timeout, model, effort, accounting=None, redact=str, crashed=lambda: False,
              provider="openai"):
    """One session: the prompt, one turn, done. crashed(): whether the task's browser has stopped."""
    collector = EventCollector()
    logs = {"stdout": [], "stderr": []}
    buffers = {"stdout": b"", "stderr": b""}
    start = accounting.start_agent(timeout) if accounting else time.monotonic()
    ended = status = None
    process = subprocess.Popen(sandbox.command([sandbox.cli_command, "app-server", "--stdio"]),
                               env=sandbox.environment(True), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, start_new_session=True)

    def send(message):
        process.stdin.write((json.dumps(message) + "\n").encode())
        process.stdin.flush()

    def finish(outcome):
        nonlocal ended, status
        if ended is None:
            status, ended = outcome, time.monotonic()
            if accounting:
                accounting.stop_agent(status, ended=ended)

    def fail(error):
        collector.errors.append(error)
        finish("cli_error")

    def publish():
        if accounting:
            accounting.update(agent={key: value for key, value in collector.summary().items()
                                     if key not in ("answer", "errors", "instruction_sources")})

    def handle(event):
        collector.add(event)
        method = event.get("method")
        if event.get("error"):
            finish("cli_error")
        elif event.get("id") == 1 and "result" in event:
            send({"method": "initialized"})
            # Bubblewrap is the sandbox, so Codex needs none of its own.
            send({"id": 2, "method": "thread/start", "params": {
                "model": model, "modelProvider": provider, "cwd": "/work", "approvalPolicy": "never",
                "sandbox": "danger-full-access", "ephemeral": True, "config": {"model_reasoning_effort": effort},
                "threadSource": "cli"}})
        elif event.get("id") == 2 and "result" in event:
            settings = collector.settings
            if not collector.thread_id or (settings["model"], settings["reasoningEffort"]) != (model, effort):
                fail("Codex did not apply the requested model and effort")
            elif settings["instructionSources"]:
                fail("Codex loaded instruction files")
            else:
                send({"id": 3, "method": "turn/start", "params": {
                    "threadId": collector.thread_id, "input": [{"type": "text", "text": prompt}], "model": model,
                    "effort": effort, "approvalPolicy": "never", "sandboxPolicy": {"type": "dangerFullAccess"}}})
        elif method == "model/rerouted" and (event.get("params") or {}).get("toModel") != model:
            fail("The request went to another model than the requested one")
        elif method == "turn/completed":
            finish("completed" if collector.completed() else "cli_error")
        elif method and "id" in event:      # a question to the user
            send({"id": event["id"], "error": {"code": -32601, "message": "Nobody can answer requests in this session"}})
        if method == "thread/tokenUsage/updated" or ended is not None:
            publish()

    def emit(name, raw):
        line = redact(raw.decode(errors="replace"))
        logs[name].append(line + "\n")
        if name == "stdout":
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                collector.malformed_lines += 1
                return
            if isinstance(event, dict):
                handle(event)

    try:
        send({"id": 1, "method": "initialize", "params": {
            "clientInfo": {"name": "sqlact_baseline", "version": "1.0"}, "capabilities": {"experimentalApi": True}}})
        with selectors.DefaultSelector() as selector:
            for stream, name in ((process.stdout, "stdout"), (process.stderr, "stderr")):
                selector.register(stream, selectors.EVENT_READ, name)
            while selector.get_map() and ended is None:
                remaining = timeout - (time.monotonic() - start)
                if crashed():
                    finish("browser_crash")
                    break
                if remaining <= 0:
                    finish("timed_out")
                    break
                for key, _ in selector.select(min(remaining, 0.25)):
                    chunk = key.fileobj.read1(65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    *lines, buffers[key.data] = (buffers[key.data] + chunk).split(b"\n")
                    for line in lines:
                        emit(key.data, line)
            for name, rest in buffers.items():
                if rest:
                    emit(name, rest)
        finish("output_error")      # it stopped without completing its turn
    except Exception as error:
        fail(redact(f"{type(error).__name__}: {error}"))
    finally:
        publish()
        stop_process(process)
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        for name, file in (("stdout", "stdout.jsonl"), ("stderr", "stderr.log")):
            (artifact / file).write_text("".join(logs[name]))
    return {**collector.summary(), "execution_status": status, "exit_code": process.returncode,
            "agent_elapsed_sec": ended - start}
