"""Codex: how it signs in, what it reports, and the installed program against a local stand-in of the API."""

import json
import shutil
import sys
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from baselines.agent import load_config
from baselines.codex.agent import Agent, CodexSandbox, codex_login
from baselines.codex.app_server import EventCollector, run_codex
from runner_utils.sandbox.sandbox import PYTHON, Sandbox
from runner_utils.task_accounting import TaskAccounting
from tests.test_sandbox import serve  # noqa: F401 (fixture)


def tokens(prompt=100, cached=40, written=0, output=20):
    return {"inputTokens": prompt, "cachedInputTokens": cached, "cacheWriteInputTokens": written, "outputTokens": output,
            "reasoningOutputTokens": 5, "totalTokens": prompt + output}


def update(total, last=None):
    return {"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {"total": total, "last": last or total}}}


def message(text, phase):
    return {"method": "item/completed", "params": {"item": {"id": text, "type": "agentMessage", "phase": phase, "text": text}}}


# ----- what a session reports

def test_token_updates_are_cumulative_and_can_repeat():
    collector = EventCollector()
    for event in (update(tokens(100, 40, 10, 20)), update(tokens(100, 40, 10, 20)),
                  update(tokens(200, 90, 20, 50), last=tokens(100, 50, 10, 30))):
        collector.add(event)
    result = collector.summary()
    assert result["llm_calls"] == 2 and result["usage_status"] == "partial"
    assert (result["prompt_tokens"], result["cache_read_input_tokens"], result["completion_tokens"]) == (200, 90, 50)
    assert result["total_tokens"] == 250        # the reasoning tokens are part of the output
    assert EventCollector().summary()["total_tokens"] is None


def test_only_a_completed_turn_has_an_answer():
    collector = EventCollector()
    for event in (message("Working on it", "commentary"), message("42", "final_answer"), update(tokens())):
        collector.add(event)
    assert collector.summary()["answer"] == ""
    collector.add({"method": "turn/completed", "params": {"turn": {"status": "completed"}}})
    assert collector.summary()["answer"] == "42" and collector.summary()["usage_status"] == "complete"


def test_cost_without_reported_cache_writes():
    collector = EventCollector()
    collector.add({"id": 2, "result": {"thread": {"id": "t"}, "model": "gpt-6.1-sol", "reasoningEffort": "low"}})
    collector.add(update(tokens(10_000, 6_000, 0, 200)))
    # The 4,000 tokens that were not in the cache are counted as written to it.
    assert collector.summary()["cost_usd"] == pytest.approx((6_000 * 0.10 + 4_000 * 2.50 + 200 * 10) / 1e6)


# ----- how it signs in

@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "host-codex"
    folder.mkdir()
    (folder / "auth.json").write_text(json.dumps({"tokens": {"access_token": "secret-access", "refresh_token": "secret-refresh"}}))
    (folder / "AGENTS.md").write_text("instructions of this machine")
    monkeypatch.setenv("CODEX_HOME", str(folder))
    monkeypatch.setenv("OPENAI_API_KEY", "paid-key")
    return folder


def test_the_login_is_used_and_never_an_api_key_unasked(home):
    agent = Agent(load_config("codex"))
    assert agent.hosts == {"chatgpt.com", "auth.openai.com"}
    assert agent.redact("secret-access secret-refresh") == "<redacted> <redacted>"
    (home / "auth.json").unlink()
    with pytest.raises(RuntimeError, match="not signed in"):
        Agent(load_config("codex"))
    agent = Agent(load_config("codex"), api_key=True)
    assert agent.hosts == {"api.openai.com"} and agent.redact("paid-key") == "<redacted>"


def test_only_a_copy_of_the_login_enters_the_sandbox(home, tmp_path, monkeypatch):
    work = tmp_path / "private/work"
    work.mkdir(parents=True)
    sandbox = CodexSandbox(work, tmp_path / "chromium", tmp_path / "codex")
    sandbox.prepare("gpt-6.1-sol", "low", codex_login())
    assert sorted(path.name for path in sandbox.codex_home.iterdir()) == ["auth.json", "config.toml"]
    assert (sandbox.codex_home / "auth.json").stat().st_mode & 0o777 == 0o600
    assert "OPENAI_API_KEY" not in sandbox.environment(True)
    monkeypatch.setattr(Sandbox, "command", lambda self, argv: ["bwrap", "--", *argv])
    assert sandbox.command([PYTHON])[1:4] == ["--bind", str(sandbox.codex_home), "/home/agent/.codex"]
    assert "--bind" not in sandbox.command(["/runtime/chromium/chrome"])


# ----- the protocol, with a script in place of Codex

SERVER = """
import json, sys, time
def emit(value): print(json.dumps(value), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("method") == "initialize":
        emit({"id": 1, "result": {}})
    if request.get("method") == "thread/start":
        params = request["params"]
        assert params["model"] == "gpt-6.1-sol" and params["config"] == {"model_reasoning_effort": "low"}
        assert params["cwd"] == "/work" and params["ephemeral"]
        emit({"id": 2, "result": {"thread": {"id": "t"}, "model": "gpt-6.1-sol", "reasoningEffort": EFFORT,
                                  "instructionSources": []}})
    if request.get("method") == "turn/start":
        for event in EVENTS: emit(event)
        time.sleep(60)
"""
ANSWER = [update(tokens()), message("fixture answer", "final_answer")]
DONE = {"method": "turn/completed", "params": {"turn": {"id": "t", "status": "completed"}}}


def session(tmp_path, events, effort="low", timeout=20, **options):
    script = SERVER.replace("EFFORT", repr(effort)).replace("EVENTS", repr(events))
    sandbox = SimpleNamespace(command=lambda _: [sys.executable, "-c", script], environment=lambda _: {}, cli_command="codex")
    with TaskAccounting(tmp_path / "accounting", create=True) as accounting:
        result = run_codex(sandbox, "fixture", tmp_path, timeout, "gpt-6.1-sol", "low", accounting, **options)
        return result, accounting.read()


def test_a_session_ends_with_its_turn(tmp_path):
    result, state = session(tmp_path, [*ANSWER, DONE])
    assert (result["execution_status"], result["answer"], result["errors"]) == ("completed", "fixture answer", [])
    assert result["agent_elapsed_sec"] < 15 and state["agent"]["usage_status"] == "complete"
    assert "fixture answer" in (tmp_path / "stdout.jsonl").read_text()


def test_the_tokens_of_a_session_that_runs_out_of_time_are_kept(tmp_path):
    result, state = session(tmp_path, ANSWER, timeout=1.5)
    assert (result["execution_status"], result["answer"], result["usage_status"]) == ("timed_out", "", "partial")
    assert result["total_tokens"] == state["agent"]["total_tokens"] == 120


def test_another_effort_than_requested_is_refused(tmp_path):
    result, _ = session(tmp_path, [*ANSWER, DONE], effort="high")
    assert result["execution_status"] == "cli_error" and result["total_tokens"] is None
    assert "requested model and effort" in str(result["errors"])


def test_a_failed_turn_is_an_error(tmp_path):
    failed = {"method": "turn/completed", "params": {"turn": {"status": "failed", "error": {"message": "usage limit"}}}}
    result, _ = session(tmp_path, [failed])
    assert result["execution_status"] == "cli_error" and "usage limit" in str(result["errors"])


# ----- the installed Codex

def test_installed_codex_applies_the_settings_and_reports_its_tokens(tmp_path, serve):  # noqa: F811
    if not shutil.which("bwrap") or not shutil.which("codex"):
        pytest.skip("Requires Bubblewrap and Codex")
    requests = []

    class Api(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))))
            item = {"id": "m", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": "fixture answer", "annotations": []}]}
            response = {"id": "r", "object": "response", "status": "completed", "model": "gpt-6.1-sol", "output": [item],
                        "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 40}, "output_tokens": 20,
                                  "output_tokens_details": {"reasoning_tokens": 5}, "total_tokens": 120}}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for name, payload in (
                    ("response.created", {"response": {"id": "r", "status": "in_progress"}}),
                    ("response.output_item.added", {"output_index": 0, "item": {**item, "status": "in_progress", "content": []}}),
                    ("response.output_text.delta", {"item_id": "m", "output_index": 0, "content_index": 0, "delta": "fixture answer"}),
                    ("response.output_item.done", {"output_index": 0, "item": item}),
                    ("response.completed", {"response": response})):
                self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n".encode())

    port = serve(Api)
    work = tmp_path / "work"
    work.mkdir()
    sandbox = CodexSandbox.discover(work)
    sandbox.prepare("gpt-6.1-sol", "low", {"OPENAI_API_KEY": "fixture-key"})
    with (sandbox.codex_home / "config.toml").open("a") as file:
        file.write('[model_providers.fixture]\nname = "fixture"\nwire_api = "responses"\nsupports_websockets = false\n'
                   f'env_key = "OPENAI_API_KEY"\nbase_url = "http://127.0.0.1:{port}/v1"\n')
    result = run_codex(sandbox, "Say fixture answer.", tmp_path, 60, "gpt-6.1-sol", "low", provider="fixture")
    assert result["execution_status"] == "completed", (result, (tmp_path / "stderr.log").read_text()[-3000:])
    assert (result["answer"], result["effort_observed"], result["usage_status"]) == ("fixture answer", "low", "complete")
    assert (result["prompt_tokens"], result["cache_read_input_tokens"], result["completion_tokens"]) == (100, 40, 20)
    assert requests and all((r["model"], r["reasoning"]["effort"]) == ("gpt-6.1-sol", "low") for r in requests)
