"""Run one Claude Code session in the sandbox: send its messages, log its events, and sum up its usage."""

import json
import os
import selectors
import signal
import subprocess
import time

from .claude_sandbox import redact


class EventCollector:
    def __init__(self):
        self.messages = {}
        self.tools = set()
        self.models = set()
        self.stream_ids = {}
        self.result = None
        self.results = []  # one per turn when a controller keeps the session going (run_cli)
        self.init = {}
        self.malformed_lines = 0

    def add(self, event):
        if event.get("type") == "stream_event":
            streamed = event.get("event", {})
            stream_key = event.get("parent_tool_use_id") or "main"
            if streamed.get("type") == "message_start":
                message = streamed.get("message", {})
                if message.get("model"):
                    self.models.add(message["model"])
                self.stream_ids[stream_key] = message.get("id")
                self._usage(message.get("id"), message.get("usage") or {})
            elif streamed.get("type") == "message_delta":
                self._usage(self.stream_ids.get(stream_key), streamed.get("usage") or {})
            elif streamed.get("type") == "content_block_start":
                block = streamed.get("content_block", {})
                if block.get("type") == "tool_use" and block.get("id"):
                    self.tools.add(block["id"])
        if event.get("type") == "system" and event.get("subtype") == "init":
            self.init = event
        if event.get("type") == "result":
            self.result = event
            self.results.append(event)
        if event.get("type") == "assistant":
            msg = event.get("message", {})
            if msg.get("model"):
                self.models.add(msg["model"])
            if msg.get("id"):
                self._usage(msg["id"], msg.get("usage") or {})
            for block in msg.get("content", []):
                if block.get("type") == "tool_use" and block.get("id"):
                    self.tools.add(block["id"])

    def _usage(self, message_id, usage):
        if message_id:
            old = self.messages.setdefault(message_id, {})
            for key, value in usage.items():
                if isinstance(value, (int, float)):
                    old[key] = max(old.get(key, 0), value)

    def summary(self):
        result = dict(self.result or {})
        if len(self.results) > 1:  # several turns of one session: add up their counts, keep the last answer
            def total(key):
                values = [r.get(key) for r in self.results if isinstance(r.get(key), (int, float))]
                return sum(values) if values else None
            usages = [r["usage"] for r in self.results if isinstance(r.get("usage"), dict)]
            result.update(num_turns=total("num_turns"), duration_ms=total("duration_ms"),
                          duration_api_ms=total("duration_api_ms"), total_cost_usd=total("total_cost_usd"),
                          usage={key: sum(u.get(key, 0) for u in usages if isinstance(u.get(key), (int, float)))
                                 for key in {k for u in usages for k, v in u.items() if isinstance(v, (int, float))}}
                          if usages else None)
        cumulative = result.get("usage")
        usage = cumulative if isinstance(cumulative, dict) else {
            key: sum(msg.get(key, 0) for msg in self.messages.values())
            for key in {k for msg in self.messages.values() for k in msg}
        }
        def value(key):
            return usage.get(key) if usage else None
        inputs = [value(k) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")]
        prompt = sum(x or 0 for x in inputs) if any(x is not None for x in inputs) else None
        completion = value("output_tokens")
        return {
            "answer": result.get("result", ""), "is_error": result.get("is_error"),
            "result_subtype": result.get("subtype"), "errors": result.get("errors"),
            "api_error": result.get("api_error"),
            "api_error_status": result.get("api_error_status"),
            "terminal_reason": result.get("terminal_reason"),
            "rate_limit_info": (result.get("api_error_params") or {}).get("rate_limit_info"),
            "model": self.init.get("model"), "session_id": result.get("session_id"),
            "response_models": sorted(self.models),
            "tools": self.init.get("tools", []),
            "num_turns": result.get("num_turns"),
            "cli_duration_ms": result.get("duration_ms"),
            "cli_api_duration_ms": result.get("duration_api_ms"),
            "observed_assistant_messages": len(self.messages),
            "observed_tool_calls": len(self.tools),
            "usage_status": "complete" if cumulative else "partial" if usage else "unknown",
            "usage": usage or None, "prompt_tokens": prompt, "completion_tokens": completion,
            "uncached_input_tokens": value("input_tokens"),
            "cache_read_input_tokens": value("cache_read_input_tokens"),
            "cache_creation_input_tokens": value("cache_creation_input_tokens"),
            "total_tokens": prompt + completion if prompt is not None and completion is not None else None,
            "cli_estimated_cost_usd": result.get("total_cost_usd"),
            "malformed_lines": self.malformed_lines,
        }


TOOLS = "Bash,Read,Write,Edit,Glob,Grep"
STOP = object()  # a controller's tick() result that stops the session (run_cli)


def stop_process(process, grace=3):
    """Terminate a dedicated process group, including surviving shell children."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        process.kill()
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def cli_arguments(sandbox, effort, tools=TOOLS, streaming=False):
    return [
        sandbox.cli_command,
        "--safe-mode",
        "--effort", effort,
        "--setting-sources", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        "--disable-slash-commands", "--no-session-persistence",
        "--tools", tools,
        "--allowedTools", tools,
        "--permission-mode", "bypassPermissions", "--dangerously-skip-permissions",
        "--output-format", "stream-json", "--include-partial-messages", "--verbose",
        *(["--input-format", "stream-json"] if streaming else []), "-p",
    ]


def user_message(text):
    """One user message for the CLI's streaming input (--input-format stream-json)."""
    return (json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}})
            + "\n").encode()


def run_cli(sandbox, provider, prompt, artifact, timeout, effort="high", accounting=None, failure_probe=None,
            tools=TOOLS, controller=None, on_event=None):
    """One CLI session. Without a controller: the prompt, one turn, done. With one (streaming input): the session
    stays open across turns; controller.on_result(event) returns the next user message after a turn, or None to end
    the session, and controller.tick() returns None, a message to send at once (it reaches the model at its next
    step), or STOP to stop the session. on_event(event) sees every event as it arrives."""
    collector = EventCollector()
    buffers = {"stdout": b"", "stderr": b""}
    start = accounting.start_agent(timeout) if accounting else time.monotonic()
    ended = None
    timed_out = False
    failure = None
    logs = {"stdout": [], "stderr": []}
    process = subprocess.Popen(
        sandbox.command(cli_arguments(sandbox, effort, tools, controller is not None)),
        env=sandbox.environment(provider), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True,
    )

    def send(text):
        if not process.stdin.closed:
            process.stdin.write(user_message(text))
            process.stdin.flush()

    try:
        if controller:
            send(prompt)
        else:
            process.stdin.write(prompt.encode())
            process.stdin.close()
        with selectors.DefaultSelector() as selector:
            for stream, name in ((process.stdout, "stdout"), (process.stderr, "stderr")):
                selector.register(stream, selectors.EVENT_READ, name)

            def emit(name, line):
                nonlocal ended
                line = redact(line.decode(errors="replace"), provider)
                logs[name].append(line + "\n")
                if name == "stdout":
                    try:
                        event = json.loads(line)
                        if isinstance(event, dict):
                            collector.add(event)
                            if on_event:
                                on_event(event)
                            if event.get("type") == "result" and controller:
                                follow_up = controller.on_result(event)
                                if follow_up:
                                    send(follow_up)
                                elif not process.stdin.closed:
                                    process.stdin.close()  # the session ends once its output is read
                            elif event.get("type") == "result" and ended is None and not timed_out:
                                ended = time.monotonic()
                                if accounting:
                                    accounting.stop_agent("cli_error" if event.get("is_error") else "completed", ended=ended)
                            inner = event.get("event")
                            inner_type = inner.get("type") if isinstance(inner, dict) else None
                            if accounting and (event.get("type") in ("assistant", "result") or
                                               inner_type in ("message_start", "message_delta")):
                                stats = {k: v for k, v in collector.summary().items()
                                         if k not in ("answer", "errors", "tools")}
                                if stats.get("usage"):
                                    stats["usage"] = {k: v for k, v in stats["usage"].items()
                                                      if isinstance(v, (int, float))}
                                accounting.update(agent=stats)
                    except json.JSONDecodeError:
                        collector.malformed_lines += 1

            while selector.get_map():
                if failure_probe and failure_probe():
                    failure = "browser_crash"
                    ended = time.monotonic()
                    if accounting:
                        accounting.stop_agent(failure, ended=ended)
                    break
                action = controller.tick() if controller else None
                if action is STOP:
                    timed_out = True
                    ended = time.monotonic()
                    break
                if action:
                    send(action)
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    timed_out = True
                    ended = time.monotonic()
                    if accounting:
                        accounting.stop_agent("timed_out", ended=ended)
                    break
                for key, _ in selector.select(min(remaining, 0.25)):
                    chunk = key.fileobj.read1(65536)
                    name = key.data
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    buffers[name] += chunk
                    while b"\n" in buffers[name]:
                        line, buffers[name] = buffers[name].split(b"\n", 1)
                        emit(name, line)
                if ended is not None:
                    break
            for name, tail in buffers.items():
                if tail:
                    emit(name, tail)
        if ended is None:
            ended = time.monotonic()
        if not timed_out and not failure and collector.result is None:
            try:
                process.wait(timeout=max(0.01, timeout - (time.monotonic() - start)))
            except subprocess.TimeoutExpired:
                timed_out = True
        status = failure or ("timed_out" if timed_out else "cli_error" if (process.returncode and not collector.result) or (
            collector.result and collector.result.get("is_error")
        ) else "output_error" if not collector.result else "completed")
        if accounting:
            accounting.stop_agent(status, ended=ended)
            accounting.update(execution_status=status)
        return {**collector.summary(), "execution_status": status,
                "exit_code": process.returncode, "agent_elapsed_sec": ended - start}
    finally:
        stop_process(process)
        process.stdout.close()
        process.stderr.close()
        (artifact / "stdout.jsonl").write_text("".join(logs["stdout"]))
        (artifact / "stderr.log").write_text("".join(logs["stderr"]))
