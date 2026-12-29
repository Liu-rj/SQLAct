"""Serves the generated functions to the agent through a socket in its sandbox.

A call arrives as JSON, never as code. The scripts of the table spec, the login and the model behind the semantic functions
stay outside the sandbox.
"""

import json
import socketserver
import time
from collections import Counter
from contextlib import contextmanager
from datetime import date, time as clock_time
from decimal import Decimal
from threading import Event, Thread
from types import SimpleNamespace
from uuid import uuid4

import duckdb
import requests

from baselines.browser import select_page
from baselines.codex_functions.generator import single_item
from baselines.codex_functions.reader import Reader
from baselines.codex_functions.writer import Writer
from evaluation_harness.llm_metrics import get_llm_metrics
from runner_utils.llm_config import LLMConfig
from sqlact.llm import LLM
from sqlact.sql.contracts import ExecutionContext
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.endpoint_tools import origin
from sqlact.sql.udf import SemanticBackend, SemanticError

SOCKET = "site-api.sock"
START_SEC = 30


class SiteTransport(requests.adapters.HTTPAdapter):
    """Sends requests only to the website of the functions, also after a redirect, and changes it only during a write."""

    def __init__(self, addresses, context):
        super().__init__()
        self.allowed = {origin(address) for address in addresses}
        self.context = context
        self.writing = False

    def send(self, request, **kwargs):
        allowed = request.method == "GET" or request.method == "POST" and self.writing and not self.context.read_only
        if origin(request.url) not in self.allowed or not allowed:
            raise ValueError("Outside the website of these functions")
        self.context.record("function_http", host=origin(request.url)[1])
        return super().send(request, **kwargs)


class PageCookies:
    """The cookies of the task's browser. They are read through its page, because the browser context that a second
    connection sees can be another one."""

    def __init__(self, page):
        self.session = page.context.new_cdp_session(page)

    def cookies(self):
        return self.session.send("Network.getAllCookies")["cookies"]

    def add_cookies(self, cookies):
        self.session.send("Network.setCookies", {"cookies": cookies})


class Service:
    def __init__(self, catalogs, context, env, semantic):
        self.context, self.env, self.semantic = context, env, semantic
        self.conn = duckdb.connect(config={"threads": 1})
        self.sessions, self.readers, self.writers, self.cursors = [], {}, {}, {}
        self.semantic_errors = []
        for catalog in catalogs.values():
            base = catalog.config["base_url"]
            starts = [table.get("start_url", "") for table in catalog.tables.values()
                      if table.get("endpoint_read", {}).get("script")]
            addresses = [base, *(url for url in starts if url.startswith(("http://", "https://")) and "{" not in url)]
            session = EndpointSession(base, None)
            session.context = context
            session.http.adapters.clear()
            transport = SiteTransport(addresses, context)
            session.http.mount("http://", transport)
            session.http.mount("https://", transport)
            self.sessions.append(session)
            if not context.read_only:
                writer = Writer(catalog, session, context, env)
                self._register(self.writers, writer.actions, (writer, transport))
            readable = [name for name in catalog.tables if catalog.readable(name)]
            self._register(self.readers, readable, Reader(catalog, session, context, self.conn))

    @staticmethod
    def _register(functions, names, provider):
        for name in names:
            if name in functions:
                raise ValueError(f"Two websites have a function {name}")
            functions[name] = provider

    def dispatch(self, request):
        """Answer one call of the module in the sandbox (client.py)."""
        self.context.remaining()
        operation = request["op"]
        if operation == "write":
            return self._write(request["action"], request["items"])
        if operation in ("satisfy", "semantic_like"):
            contents, text = request["contents"], request["text"]
            if not isinstance(contents, list) or not isinstance(text, str):
                raise ValueError("Expected a list of strings and a constraint")
            return self.semantic.judge_many(operation, [(item, text) for item in contents])
        if operation == "clear_cache":
            for session in self.sessions:
                session.invalidate()
            return None
        if operation == "close":
            pages, _ = self.cursors.pop(request["cursor"], (None, None))
            if pages:
                pages.close()
            return None
        if operation in ("open", "read"):
            return self._read(request["resource"], request["args"], paged=operation == "open")
        if operation == "next":
            pages, reader = self.cursors[request["cursor"]]
            page = self._next(pages, reader, paginated=True)
            return page and {"items": page[0], "url": page[1]["landing_url"], "page": page[1]["page"]}
        raise ValueError("Unknown operation")

    def _write(self, action, items):
        if self.context.read_only:
            raise ValueError("Writes disabled for this task")
        writer, transport = self.writers[action]
        transport.writing = True
        try:
            return writer.write(action, items)
        finally:
            transport.writing = False

    def _read(self, name, args, paged):
        """Read a table: a cursor for next() if the website shows it page by page, else its items."""
        reader = self.readers[name]
        table = reader.catalog.tables[name]
        if paged != bool(table["endpoint_read"].get("pagination")):
            raise ValueError("Use the declared read interface")
        args = dict(args)
        if "columns" in args:
            raise ValueError("Use fields to select the result keys")
        args["columns"] = args.pop("fields", None)
        if single_item(table) and any(isinstance(args.get(key), list) for key in reader.catalog.entry_keys(name)):
            raise ValueError("Pass one identifier at a time")
        rows = reader.read(name, args)
        if paged:
            cursor = uuid4().hex
            self.cursors[cursor] = rows, reader
            return cursor
        items, _ = self._next(rows, reader, paginated=False)
        if not single_item(table):
            return items
        if len(items) != 1:
            raise ValueError(f"Expected one result, found {len(items)}")
        return items[0]

    def _next(self, rows, reader, paginated):
        reader.session.sync_cookies(self.env)
        page = next(rows, None)
        if page:
            self.context.record("function_result", items=len(page[0]), paginated=paginated)
        return page

    def summary(self):
        """How the agent used the functions."""
        counts = Counter(event["phase"] for event in self.context.trace)
        return {"read_calls": counts["function_read"], "write_calls": counts["function_write"],
                "write_receipts": dict(Counter(receipt["status"] for receipt in self.context.mutation_receipts)),
                "http_requests": counts["function_http"], "errors": counts["function_error"],
                "semantic_calls": get_llm_metrics()["by_source"].get("litellm", {}).get("calls", 0),
                "semantic_errors": self.semantic_errors}

    def close(self):
        for session in self.sessions:
            session.http.close()
        self.conn.close()


def json_value(value):
    if isinstance(value, (date, clock_time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError(f"Unsupported value type {type(value).__name__}")


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        service = self.server.service
        self.connection.settimeout(10)
        try:
            reply = {"value": service.dispatch(json.loads(self.rfile.readline(8 * 1024 * 1024)))}
        except Exception as error:
            service.context.record("function_error", kind=type(error).__name__)
            # The agent gets no text that could hold a path or a key of this machine.
            if isinstance(error, SemanticError):
                service.semantic_errors.append(str(error))
                reply = {"error": "Semantic model failed to return a verdict"}
            elif isinstance(error, (ValueError, KeyError, TypeError, RuntimeError)) and not isinstance(error, OSError):
                reply = {"error": f"{type(error).__name__}: {str(error)[:360]}"}
            else:
                reply = {"error": f"{type(error).__name__}: the call failed"}
        self.wfile.write(json.dumps(reply, default=json_value, allow_nan=False).encode() + b"\n")


@contextmanager
def serve(sandbox, browser, catalogs, semantic, read_only, artifact, timeout):
    """Answer the agent's calls during the task. The caches and the connection to the browser last for the whole task,
    while the agent may start many programs."""
    from playwright.sync_api import sync_playwright

    context = ExecutionContext(read_only=read_only, trace_path=str(artifact / "functions.jsonl"))
    settings = LLMConfig(**semantic)
    llm = LLM(settings.model, settings, stage="semantic")
    llm.context = context
    ready, failed = Event(), []
    with socketserver.UnixStreamServer(str(sandbox.network.directory / SOCKET), Handler) as server:
        def run():      # in a thread of its own, because Playwright's objects belong to the thread that made them
            try:
                with sync_playwright() as playwright:
                    connection = playwright.chromium.connect_over_cdp(browser.endpoint, timeout=10000)
                    page = select_page(connection, browser.initial_target_id)
                    env = SimpleNamespace(page=page, env=SimpleNamespace(page=page, context=PageCookies(page)))
                    server.service = Service(catalogs, context, env, SemanticBackend(llm, context=context))
                    ready.set()
                    try:
                        server.serve_forever(poll_interval=0.05)
                    finally:
                        server.service.close()
            except BaseException as error:
                failed.append(error)
                ready.set()

        thread = Thread(target=run, daemon=True)
        thread.start()
        if not ready.wait(START_SEC):
            raise TimeoutError("The functions' service did not start")
        if failed:
            raise failed[0]
        context.deadline = time.monotonic() + timeout
        try:
            yield server.service
        finally:
            server.shutdown()
            thread.join(5)
