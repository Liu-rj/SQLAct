"""The sandbox of the coding agents: its network allowlist, the forwarder inside it, and how Claude Code signs in.

The websites and model APIs of these tests are small servers on this machine. Tests that start the sandbox itself are
skipped where Bubblewrap or Claude Code is missing.
"""

import asyncio
import contextlib
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from runner_utils.sandbox import egress
from runner_utils.sandbox.claude_cli import cli_arguments, run_cli
from runner_utils.sandbox.claude_sandbox import ClaudeSandbox, claude_provider, redact
from runner_utils.sandbox.egress import BLOCKED, Egress
from runner_utils.sandbox.sandbox import PYTHON, Sandbox


@pytest.fixture
def serve():
    """Start a local server for a request handler and return its port."""
    servers = []

    def start(handler):
        handler.log_message = lambda *_: None
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server.server_port
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def site(serve):
    """A local website: (its port, the requests it saw)."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append({"line": self.requestline, "headers": {k.lower(): v for k, v in self.headers.items()}})
            body = b"<title>fixture</title><p>site page</p>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return serve(Handler), seen


def redirect(monkeypatch, routes):
    """Send the gateway's connections for these host names to local ports."""
    original = Egress._open

    def opener(self, host, port):
        return asyncio.open_connection("127.0.0.1", routes[host]) if host in routes else original(self, host, port)
    monkeypatch.setattr(Egress, "_open", opener)


def proxy_request(path, raw):
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(path))
        client.sendall(raw)
        client.settimeout(10)
        reply = b""
        while data := client.recv(65536):
            reply += data
            if raw.startswith(b"CONNECT") and b"\r\n\r\n" in reply:
                break
        return reply


def events(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


# ----- the allowlist

def test_site_requests_pass_and_everything_else_is_refused(tmp_path, site, monkeypatch):
    port, seen = site
    redirect(monkeypatch, {"site.test": port})
    with Egress(tmp_path / "net", {"site.test"}, {"api.example"}, tmp_path / "net.jsonl") as gateway:
        reply = proxy_request(gateway.proxy_path, f"GET http://site.test:{port}/page?q=1 HTTP/1.1\r\n"
                              f"Host: site.test:{port}\r\nProxy-Connection: keep-alive\r\n\r\n".encode())
        assert reply.startswith(b"HTTP/1.0 200") and b"site page" in reply
        assert seen[-1]["line"] == "GET /page?q=1 HTTP/1.1"
        assert seen[-1]["headers"]["connection"] == "close" and "proxy-connection" not in seen[-1]["headers"]
        refused = proxy_request(gateway.proxy_path, b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\n\r\n")
        assert refused.startswith(b"HTTP/1.1 403") and BLOCKED.encode() in refused
        for target in ("example.com:443", "api.example:80", "other.site.test:80", f"127.0.0.1:{port}"):
            reply = proxy_request(gateway.proxy_path, f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
            assert reply.startswith(b"HTTP/1.1 403"), target
        summary = gateway.summary()
    assert summary["site_requests"] == {f"site.test:{port}": 1}
    assert len(summary["denied"]) == 5
    assert [event["event"] for event in events(tmp_path / "net.jsonl")] == ["denied"] * 5 + ["summary"]


def test_model_api_hosts_get_https_tunnels(tmp_path, site, monkeypatch):
    port, seen = site
    redirect(monkeypatch, {"api.example": port})
    with Egress(tmp_path / "net", set(), {"api.example"}, tmp_path / "net.jsonl") as gateway:
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(gateway.proxy_path))
            client.sendall(b"CONNECT api.example:443 HTTP/1.1\r\nHost: api.example:443\r\n\r\n")
            assert client.recv(4096) == b"HTTP/1.1 200 Connection Established\r\n\r\n"
            client.sendall(b"GET /tunnel HTTP/1.1\r\nHost: api.example\r\nConnection: close\r\n\r\n")
            reply = b""
            while data := client.recv(65536):
                reply += data
        assert b"site page" in reply and seen[-1]["line"] == "GET /tunnel HTTP/1.1"
        end = time.monotonic() + 10
        while not gateway.api_tunnels and time.monotonic() < end:   # logged once both sides have closed
            time.sleep(0.02)
    logged = events(tmp_path / "net.jsonl")[0]
    assert (logged["event"], logged["host"]) == ("tunnel", "api.example") and logged["received"] > 0


def test_a_relay_leads_to_its_one_address(tmp_path, site, monkeypatch):
    port, seen = site
    redirect(monkeypatch, {"site.test": port})
    with Egress(tmp_path / "net", set(), set(), tmp_path / "net.jsonl", relays=[("site.test", 7770)]) as gateway:
        assert gateway.shim_arguments(False)[2:4] == ["--tcp", "127.0.0.1:7770=/run/net/site-7770.sock"]
        reply = proxy_request(gateway.directory / "site-7770.sock", b"GET /direct HTTP/1.0\r\n\r\n")
        assert b"site page" in reply and seen[-1]["line"] == "GET /direct HTTP/1.0"
        assert gateway.summary()["site_requests"] == {"site.test:7770 relay": 1}


def test_plain_http_responses_tell_the_client_the_connection_closes(tmp_path, serve, monkeypatch):
    # The gateway closes the client's connection after each response. A reply that still said keep-alive would make a
    # requests.Session send its next request on a dying connection.
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Connection", "keep-alive")
            self.send_header("Keep-Alive", "timeout=5")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
    redirect(monkeypatch, {"site.test": serve(Handler)})
    with Egress(tmp_path / "net", {"site.test"}, set(), tmp_path / "net.jsonl") as gateway:
        reply = proxy_request(gateway.proxy_path, b"POST http://site.test/form HTTP/1.1\r\nHost: site.test\r\n"
                              b"Expect: 100-continue\r\nContent-Length: 4\r\n\r\nbody")
    assert reply.startswith(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200")
    assert reply.lower().count(b"connection: close") == 1 and b"keep-alive" not in reply.lower()
    assert reply.endswith(b"\r\n\r\nbody")


def test_malformed_requests_are_refused_and_logged(tmp_path):
    with Egress(tmp_path / "net", {"site.test", "a" * 64 + ".test"}, set(), tmp_path / "net.jsonl") as gateway:
        for raw in (b"GET http://site.test:abc/ HTTP/1.1\r\n\r\n", b"CONNECT site.test:70000 HTTP/1.1\r\n\r\n",
                    b"CONNECT " + b"a" * 64 + b".test:443 HTTP/1.1\r\n\r\n"):
            assert proxy_request(gateway.proxy_path, raw).startswith(b"HTTP/1.1 400 Bad Request"), raw
    assert [event["event"] for event in events(tmp_path / "net.jsonl")] == ["bad_request"] * 3 + ["summary"]


def test_the_forwarder_works_both_ways_and_returns_the_command_status(tmp_path):
    target, exposed = tmp_path / "echo.sock", tmp_path / "exposed.sock"
    with socket.socket(socket.AF_UNIX) as server, socket.socket() as probe:
        server.bind(str(target))
        server.listen()
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]
        probe.close()

        def echo():
            for _ in range(2):
                connection, _ = server.accept()
                with connection:
                    connection.sendall(b"echo:" + connection.recv(100))
        threading.Thread(target=echo, daemon=True).start()
        child = (
            "import socket, sys\n"
            f"s = socket.create_connection(('127.0.0.1', {free})); s.sendall(b'ping'); print(s.recv(100).decode())\n"
            f"u = socket.socket(socket.AF_UNIX); u.connect({str(exposed)!r}); u.sendall(b'pong')\n"
            "print(u.recv(100).decode()); sys.exit(7)\n")
        result = subprocess.run(
            [sys.executable, "-I", str(Path(egress.__file__).with_name("netshim.py")),
             "--tcp", f"127.0.0.1:{free}={target}", "--unix", f"{exposed}=127.0.0.1:{free}",
             "--", sys.executable, "-c", child], capture_output=True, text=True, timeout=30)
    assert result.returncode == 7, result.stderr
    assert result.stdout.split() == ["echo:ping", "echo:pong"]


def test_the_network_check_refuses_an_open_sandbox(tmp_path, monkeypatch):
    sandbox = Sandbox(tmp_path / "work", tmp_path / "chromium/chrome", tmp_path / "agent/bin/agent")
    closed = {"direct_internet": "Network is unreachable", "dns": "failed", "outside_http": 403,
              "outside_https": "Tunnel connection failed: 403 Forbidden", "site": 200}
    probe = {}
    monkeypatch.setattr(sandbox, "run", lambda *_, **__: SimpleNamespace(returncode=0, stdout=json.dumps(probe), stderr=""))
    probe.update(closed)
    assert sandbox.check_network("http://site.test/") == closed
    for change, message in (({"site": "timed out"}, "unreachable"), ({"dns": "resolved"}, "resolved an outside name"),
                            ({"direct_internet": "connected"}, "internet directly"), ({"outside_http": 200}, "outside host")):
        probe.update(closed | change)
        with pytest.raises(RuntimeError, match=message):
            sandbox.check_network("http://site.test/")


# ----- how Claude Code signs in

@pytest.fixture
def login(tmp_path, monkeypatch):
    """A saved Claude Code login. Returns its folder."""
    for name in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    home = tmp_path / "host-claude"
    home.mkdir()
    (home / ".credentials.json").write_text(json.dumps(
        {"claudeAiOauth": {"accessToken": "secret-access", "refreshToken": "secret-refresh"}, "other": "not copied"}))
    (home / "settings.json").write_text('{"hooks": {}}')
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
    return home


def test_the_login_is_used_and_never_an_api_key_unasked(login, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "paid-key")
    provider = claude_provider("claude-opus-5-5")
    assert "paid-key" not in provider.values()
    assert redact("secret-access secret-refresh", provider) == "<redacted> <redacted>"
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "long-lived")
    provider = claude_provider("claude-opus-5-5")
    assert provider["CLAUDE_CODE_OAUTH_TOKEN"] == "long-lived" and "saved_login" not in provider
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    (login / ".credentials.json").unlink()
    with pytest.raises(RuntimeError, match="not signed in"):
        claude_provider("claude-opus-5-5")


def test_the_api_key_is_used_when_asked_for(login, monkeypatch):
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        claude_provider("claude-opus-5-5", api_key=True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "paid-key")
    provider = claude_provider("claude-opus-5-5", api_key=True)
    assert provider["ANTHROPIC_API_KEY"] == "paid-key" and "saved_login" not in provider
    assert redact("paid-key", provider) == "<redacted>"


def test_only_a_copy_of_the_login_enters_the_sandbox(login, tmp_path, monkeypatch):
    work = tmp_path / "build/work"
    work.mkdir(parents=True)
    sandbox = ClaudeSandbox(work, Path("/fake/chromium"), Path("/fake/claude"))
    provider = claude_provider("claude-opus-5-5")
    sandbox.prepare(provider)
    copy = sandbox.claude_home / ".credentials.json"
    assert json.loads(copy.read_text()) == {"claudeAiOauth": {"accessToken": "secret-access", "refreshToken": "secret-refresh"}}
    assert copy.stat().st_mode & 0o777 == 0o600
    assert [path.name for path in sandbox.claude_home.iterdir()] == [".credentials.json"]
    assert not {"saved_login", "auth_mode"} & sandbox.environment(provider).keys()
    monkeypatch.setattr(Sandbox, "command", lambda self, argv: ["bwrap", "--", *argv])
    assert sandbox.command(cli_arguments(sandbox, "high"))[1:4] == ["--bind", str(sandbox.claude_home), "/home/agent/.claude"]
    assert "--bind" not in sandbox.command([PYTHON])


# ----- the real Claude Code against a local stand-in of the API

@pytest.mark.parametrize("api_key, public_site", [(False, False), (True, False), (True, True)])
def test_claude_code_runs_a_tool_and_a_second_turn_in_the_sandbox(tmp_path, serve, site, monkeypatch, api_key, public_site):
    """public_site: behind the gateway, next to a relay on port 443, which needs a /dev of its own."""
    if not shutil.which("bwrap") or not shutil.which("claude"):
        pytest.skip("Requires Bubblewrap and Claude Code")
    requests = []
    read = "python3 -c \"import urllib.request as u; print(u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:443').read())\""
    command = f"{read if public_site else 'echo site page'} > /work/ran"

    class Api(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "application/json" if "count_tokens" in self.path else "text/event-stream")
            self.end_headers()
            if "count_tokens" in self.path:
                self.wfile.write(b'{"input_tokens": 100}')
                return
            requests.append((body, dict(self.headers)))
            blocks = [block for message in body["messages"] if isinstance(message["content"], list)
                      for block in message["content"]]
            done = any(block["type"] == "tool_result" for block in blocks)
            content = ({"type": "text", "text": "done"} if done else
                       {"type": "tool_use", "id": "tool_1", "name": "Bash",
                        "input": {"command": command, "description": "Write a file"}})
            delta = ({"type": "text_delta", "text": "done"} if done else
                     {"type": "input_json_delta", "partial_json": json.dumps(content["input"])})
            message = {"id": f"message_{len(requests)}", "type": "message", "role": "assistant", "model": body["model"],
                       "content": [], "stop_reason": None, "stop_sequence": None,
                       "usage": {"input_tokens": 100, "output_tokens": 0}}
            for name, payload in (
                    ("message_start", {"message": message}),
                    ("content_block_start", {"index": 0, "content_block": {**content, **({"text": ""} if done else {"input": {}})}}),
                    ("content_block_delta", {"index": 0, "delta": delta}), ("content_block_stop", {"index": 0}),
                    ("message_delta", {"delta": {"stop_reason": "end_turn" if done else "tool_use", "stop_sequence": None},
                                       "usage": {"output_tokens": 20}}),
                    ("message_stop", {})):
                self.wfile.write(f"event: {name}\ndata: {json.dumps({'type': name, **payload})}\n\n".encode())

    class TwoTurns:
        turns = 0

        def tick(self):
            return None

        def on_result(self, event):
            self.turns += 1
            return "And once more." if self.turns == 1 else None

    port = serve(Api)
    host = "api.test" if public_site else "127.0.0.1"
    provider = {"ANTHROPIC_BASE_URL": f"http://{host}:{port}", "ANTHROPIC_MODEL": "claude-opus-5-5",
                **({"auth_mode": "api_key", "ANTHROPIC_API_KEY": "fixture-key"} if api_key else
                   {"auth_mode": "login", "CLAUDE_CODE_OAUTH_TOKEN": "fixture-token"})}
    work = tmp_path / "work"
    work.mkdir()
    sandbox = ClaudeSandbox.discover(work)
    sandbox.prepare(provider)
    seen = []
    redirect(monkeypatch, {"api.test": port, "site.test": site[0]})
    with contextlib.ExitStack() as stack:
        if public_site:
            sandbox.network = stack.enter_context(Egress(tmp_path / "net", {"api.test"}, set(), tmp_path / "net.jsonl",
                                                         relays=[("site.test", 443)]))
        result = run_cli(sandbox, provider, "Write the file.", tmp_path, 60, "xhigh", tools="Bash,Agent",
                         controller=TwoTurns(), on_event=seen.append)
    assert result["execution_status"] == "completed", (result, (tmp_path / "stderr.log").read_text())
    assert "site page" in (work / "ran").read_text()
    assert result["answer"] == "done" and result["observed_tool_calls"] == 1
    body, headers = requests[0]
    assert headers.get("x-api-key" if api_key else "Authorization") in ("fixture-key", "Bearer fixture-token")
    assert body["output_config"]["effort"] == "xhigh"
    assert {"Bash", "Agent"} <= {tool["name"] for tool in body["tools"]}
    assert "And once more." in json.dumps(requests[-1][0]["messages"])
    assert any(event.get("type") == "result" for event in seen)
