"""The HTTP tools that reads and write scripts go through: observations, budgets and write safety, without a website."""

import json
import time

import pyarrow as pa
import pytest
import requests

from sqlact.sql.contracts import ExecutionContext, ExecutionError, MutationBatch
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.endpoint_tools import EndpointTools


def response(body="ok", status=200, headers=None):
    r = requests.Response()
    r.status_code = status
    r._content = body.encode()
    r.encoding = "utf-8"
    r.headers.update(headers or {})
    return r


class HTTP:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        result.url = url
        return result


def setup(responses, context=None):
    session = EndpointSession("http://site", None)
    session.http = HTTP(responses)
    context = context or ExecutionContext()
    return session, context, EndpointTools(session, context, "http://site/")


def request_id(tool, *args, **kwargs):
    return json.loads(tool(*args, **kwargs))["response_id"]


def test_form_inspection_exposes_tokens_defaults_and_required_choices_but_redacts_trace():
    html = """<form action="/save" method="post"><input name="form_key" value="SECRETKEY123">
    <input name="unselected" type="checkbox"><input name="selected" type="checkbox" checked value="1">
    <input id="blue" type="radio" name="color" value="b" required><label for="blue">Blue</label>
    <select name="size"><option value="">Choose</option><option value="L">Large</option></select>
    <textarea name="text">hello</textarea></form>"""
    _, context, tools = setup([response(html)])
    rid = request_id(tools.http_request, "GET", "/form")
    forms = json.loads(json.loads(tools.inspect_response(rid, mode="form"))["content"])
    assert forms[0]["action"] == "http://site/save"
    assert forms[0]["values"] == {
        "form_key": "SECRETKEY123",
        "selected": "1",
        "size": "",
        "text": "hello",
    }
    assert next(x for x in forms[0]["fields"] if x["name"] == "color")["required"]
    assert "SECRETKEY123" not in json.dumps(context.trace)


def test_response_paging_does_not_discard_unseen_body():
    _, _, tools = setup([response("abcdefghij")])
    rid = request_id(tools.http_request, "GET", "/")
    a = json.loads(tools.inspect_response(rid, limit=4))
    b = json.loads(tools.inspect_response(rid, offset=a["next_offset"], limit=6))
    assert a["content"] + b["content"] == "abcdefghij"
    assert b["next_offset"] is None


def test_headers_expose_client_messages_and_current_token_without_auth_cookie_or_trace_secret():
    session, context, tools = setup(
        [response("page", headers={"Set-Cookie": "PHPSESSID=AUTH_SECRET; HttpOnly"})]
    )
    session.http.cookies = requests.cookies.RequestsCookieJar()
    session.http.cookies.set(
        "PHPSESSID", "AUTH_SECRET", domain="site", rest={"HttpOnly": None}
    )
    session.http.cookies.set("form_key", "CURRENT_KEY", domain="site", rest={})
    session.http.cookies.set("messages", "Invalid%20Form%20Key", domain="site", rest={})
    session.http.cookies.set("other", "not-this-site", domain="elsewhere", rest={})
    rid = request_id(tools.http_request, "GET", "/page")
    content = json.loads(tools.inspect_response(rid, mode="headers"))["content"]
    assert "CURRENT_KEY" in content and "Invalid Form Key" in content
    assert "AUTH_SECRET" not in content and "not-this-site" not in content
    assert "CURRENT_KEY" not in json.dumps(context.trace)


def test_request_budget_prevents_unbounded_execution():
    session, _, tools = setup([response("one")])
    tools.max_requests = 1
    tools.http_request("GET", "/one")
    with pytest.raises(ExecutionError, match="budget"):
        tools.http_request("GET", "/two")
    assert len(session.http.calls) == 1


def test_post_redirect_preserves_session_and_drops_body_for_get():
    session, _, tools = setup(
        [response(status=302, headers={"Location": "/done"}), response("saved")]
    )
    tools.http_request("POST", "/save", form_body={"x": "y"})
    assert [c[0] for c in session.http.calls] == ["POST", "GET"]
    assert "data" not in session.http.calls[1][2]


def test_external_redirect_is_not_followed_after_write():
    session, _, tools = setup(
        [response(status=302, headers={"Location": "http://outside/"})]
    )
    with pytest.raises(ValueError, match="table's site"):
        tools.http_request("POST", "/save")
    assert len(session.http.calls) == 1 and tools.ambiguous_write


def test_timeout_allows_readback_but_no_second_write():
    session, _, tools = setup(
        [requests.Timeout("lost reply"), response("order 9 exists")]
    )
    result = json.loads(tools.http_request("POST", "/place"))
    assert result["ambiguous_write"]
    with pytest.raises(ValueError, match="ambiguous"):
        tools.http_request("POST", "/place")
    tools.http_request("GET", "/orders")
    assert [c[0] for c in session.http.calls] == ["POST", "GET"]


@pytest.mark.parametrize(
    "url", ["http://outside/", "file:///etc/passwd", "http://user:pass@site/"]
)
def test_unrelated_urls_are_rejected_before_io(url):
    session, _, tools = setup([])
    with pytest.raises(ValueError):
        tools.http_request("GET", url)
    assert not session.http.calls


def test_read_only_and_request_deadline_prevent_io():
    session, _, tools = setup([], ExecutionContext(read_only=True))
    with pytest.raises(ExecutionError, match="read-only"):
        tools.http_request("POST", "/save")
    tools.context.read_only = False
    tools.context.deadline = time.monotonic() - 1
    with pytest.raises(ExecutionError, match="deadline"):
        tools.http_request("POST", "/save")
    assert not session.http.calls


def batch():
    return MutationBatch(
        "INSERT", "items", pa.table({"id": [1, 2]}), value_columns={"id": "id"}
    )


def test_cached_read_pages_do_not_use_the_request_budget():
    # A prefetched page asked for again comes from the read cache: it gets its own request id but no budget.
    session = EndpointSession("http://site", None)
    session.http = HTTP([response("page one"), response("page two")])
    session._read_response_cache = {}
    tools = EndpointTools(session, ExecutionContext(), "http://site/list", max_requests=2, mode="read")
    ids = [request_id(tools.http_request, "GET", "/list", params={"p": p}) for p in (1, 1, 2)]
    assert len(session.http.calls) == 2 and tools.attempts == 2 and len(set(ids)) == 3
    with pytest.raises(ExecutionError, match="budget"):
        tools.http_request("GET", "/list", params={"p": 3})


def test_write_request_requires_target_attribution_before_sending():
    session, context, _ = setup([])
    tools = EndpointTools(session, context, "http://site", target_count=2)
    with pytest.raises(ValueError, match="target_indices"):
        tools.http_request("POST", "/add")
    assert session.http.calls == [] and tools.attempted_targets == set()


def lookup(key: str) -> str:
    """Look up one key."""
    return f"value of {key}"


def run_loop(agent, tools, **kwargs):
    return agent._run("read", tools, sql="SELECT 1", original_task="task", logical_goal="goal",
                      binding={}, inputs={}, instructions="MODE RULES", **kwargs)


def action(tool, **args):
    return json.dumps({"thought": f"use {tool}", "tool": tool, "args": args})


def test_idempotent_reads_retry_transient_failures_but_writes_do_not(monkeypatch):
    monkeypatch.setattr("sqlact.sql.endpoint_tools.time.sleep", lambda _s: None)
    session, context, tools = setup(
        [requests.ReadTimeout("slow"), response("busy", 503), response("rows")]
    )
    result = json.loads(tools.http_request("GET", "/search"))
    assert result["status"] == 200 and len(session.http.calls) == 3
    assert [e["error"] for e in context.trace if e["phase"] == "endpoint_retry"] == [
        "ReadTimeout",
        "HTTP 503",
    ]

    session, context, tools = setup([requests.ReadTimeout("slow"), response("x")])
    result = json.loads(tools.http_request("POST", "/cart/add", form_body={"qty": 1}))
    assert result["error"] == "ReadTimeout" and result["ambiguous_write"] is True
    assert len(session.http.calls) == 1


def test_read_retries_stop_after_budget(monkeypatch):
    monkeypatch.setattr("sqlact.sql.endpoint_tools.time.sleep", lambda _s: None)
    session, _context, tools = setup([requests.ConnectionError("down")] * 3)
    assert json.loads(tools.http_request("GET", "/search"))["error"] == "ConnectionError"
    assert len(session.http.calls) == 3


def test_cookie_sync_skips_a_cookie_the_browser_rejects():
    from sqlact.sql.contracts import ExecutionContext
    from sqlact.sql.endpoint_executor import EndpointSession

    session = EndpointSession("http://site", None)
    session.context = ExecutionContext()
    session.http.cookies.set("good", "1", domain="site", path="/")
    session.http.cookies.set("bad", "2", domain="site", path="/")
    added = []

    class Context:
        def add_cookies(self, cookies):
            if any(c["name"] == "bad" for c in cookies):
                raise RuntimeError("Protocol error (Storage.setCookies): Invalid cookie fields")
            added.extend(c["name"] for c in cookies)

    session._browser_context = lambda env: Context()
    session.sync_to_browser(object())
    assert added == ["good"]
    assert [e["names"] for e in session.context.trace if e["phase"] == "cookie_sync_skipped"] == [["bad"]]
