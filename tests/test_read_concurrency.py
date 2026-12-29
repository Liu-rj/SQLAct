"""Speculative page prefetch and concurrent semantic batches keep sequential results."""

import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import duckdb
import pytest
import requests
import sqlglot

from sqlact.sql.catalog import Catalog
from sqlact.sql.contracts import ExecutionContext
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.read_acquisition import ReadAcquisition
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from sqlact.sql.udf import SemanticBackend, register_semantic_functions
from runner_utils.llm_config import LLMConfig


class SlowJudge:
    """Matches names containing 'shoe'; records how many calls overlap."""

    def __init__(self, delay):
        self.delay, self.lock = delay, threading.Lock()
        self.active = self.peak = self.calls = 0

    def generate(self, prompt, **kwargs):
        with self.lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        rows = json.loads(prompt.split("\n")[-1])
        return json.dumps(
            {"matching_ids": [r["id"] for r in rows if "shoe" in r["content"]], "input_count": len(rows)}
        )


def test_concurrent_batches_and_in_flight_pairs_are_shared():
    judge = SlowJudge(0.2)
    backend = SemanticBackend(judge, char_budget=60)
    pairs = [(f"shoe rack {i}", "shoe") for i in range(4)] + [("lamp", "shoe")]
    started = time.monotonic()
    results = {}
    threads = [
        threading.Thread(target=lambda k=k: results.__setitem__(k, backend.judge_many("semantic_like", pairs)))
        for k in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results[0] == results[1] == [True, True, True, True, False]
    assert judge.calls == len(backend.batches) >= 2  # each batch judged once
    assert judge.peak >= 2
    assert time.monotonic() - started < 0.2 * judge.calls


def catalog_config():
    return {
        "schema": "CREATE TABLE items(id INTEGER PRIMARY KEY,name TEXT,price INTEGER);",
        "tables": {
            "items": {
                "start_url": "http://site/items",
                "endpoint_read": {
                    "url": {"source": "fixed", "fixed": "/items"},
                    "json_records": {"path": "items"},
                    "pagination": {"page_param": "p", "max_page_size": 2, "limit_param": "size"},
                    "relevance_scan": {"min_pages": 2, "dry_pages": 2, "max_pages": 10},
                    "fields": {name: {"json_key": name} for name in ["id", "name", "price"]},
                    "param_bindings": [
                        {
                            "match": "semantic_like(name, $kw)",
                            "param": "q",
                            "value": "$kw",
                            "approximate": True,
                            "default_order": "relevance",
                        }
                    ],
                },
            }
        },
    }


PAGES = [
    [{"id": 1, "name": "shoe rack", "price": 9}, {"id": 2, "name": "shoe box", "price": 4}],
    [{"id": 3, "name": "shoe shelf", "price": 3}, {"id": 4, "name": "lamp", "price": 1}],
    [{"id": 5, "name": "shoe bench", "price": 8}, {"id": 6, "name": "sock", "price": 1}],
    [{"id": 7, "name": "lace", "price": 1}, {"id": 8, "name": "sock", "price": 2}],
    [{"id": 9, "name": "cup", "price": 1}, {"id": 10, "name": "pan", "price": 2}],
    [{"id": 11, "name": "shoe tree", "price": 1}, {"id": 12, "name": "mat", "price": 2}],
    [],
]


class HTTP:
    def __init__(self, delay):
        self.delay, self.calls = delay, []

    def request(self, method, url, **kwargs):
        self.calls.append(url)
        time.sleep(self.delay)
        page = int(parse_qs(urlsplit(url).query)["p"][0])
        r = requests.Response()
        r.status_code, r.url = 200, url
        r._content = json.dumps({"items": PAGES[page - 1] if page <= len(PAGES) else []}).encode()
        return r


def relevance_read(monkeypatch, speculative_pages):
    monkeypatch.setattr(ReadAcquisition, "SPECULATIVE_PAGES", speculative_pages)
    judge = SlowJudge(0.3)
    catalog, conn = Catalog(catalog_config()), duckdb.connect()
    register_semantic_functions(conn, SemanticBackend(judge))
    sql = "SELECT id FROM items WHERE semantic_like(name, 'shoe') ORDER BY price LIMIT 2"
    plan = plan_read("items", sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    context = ExecutionContext(read_only=True)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(0.05)
    started = time.monotonic()
    result = EndpointReader(context).execute_read(plan, catalog, conn, session)
    elapsed = time.monotonic() - started
    rows = replay_read(conn, plan, result.relation).data.to_pylist()
    processed = [e for e in context.trace if e["phase"] == "read_candidates_page"]
    conn.close()
    return rows, result, processed, judge, elapsed


def test_speculation_overlaps_semantic_judging_without_changing_the_read(monkeypatch):
    rows, result, processed, judge, sequential = relevance_read(monkeypatch, 0)
    rows2, result2, processed2, judge2, overlapped = relevance_read(monkeypatch, 3)
    # Same answer, same in-order stop point and evidence.
    assert rows == rows2 == [{"id": 3}, {"id": 2}]
    assert len(processed) == len(processed2) == 5  # pages 4-5 dry
    assert [e["completion"] for e in result.evidence] == [e["completion"] for e in result2.evidence]
    assert result2.evidence[0]["completion"] == "relevance_bound"
    # Judging of later pages overlapped the in-order loop.
    assert judge.peak == 1 and judge2.peak >= 2
    assert overlapped < sequential * 0.7


@pytest.mark.parametrize("slots", [1, 3])
def test_prefetch_never_exceeds_the_per_task_http_slots(monkeypatch, slots):
    in_flight = {"now": 0, "peak": 0}
    lock = threading.Lock()

    class CountingHTTP(HTTP):
        def request(self, method, url, **kwargs):
            with lock:
                in_flight["now"] += 1
                in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
            try:
                return super().request(method, url, **kwargs)
            finally:
                with lock:
                    in_flight["now"] -= 1

    monkeypatch.setattr(ReadAcquisition, "SPECULATIVE_PAGES", 3)
    judge = SlowJudge(0.2)
    catalog, conn = Catalog(catalog_config()), duckdb.connect()
    register_semantic_functions(conn, SemanticBackend(judge))
    sql = "SELECT id FROM items WHERE semantic_like(name, 'shoe')"
    plan = plan_read("items", sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    session = EndpointSession("http://site/", None, http_concurrency=slots)
    session.http = CountingHTTP(0.05)
    EndpointReader(ExecutionContext(read_only=True)).execute_read(plan, catalog, conn, session)
    if slots == 1:
        assert in_flight["peak"] == 1
    else:
        assert 1 < in_flight["peak"] <= slots  # prefetched pages are fetched side by side
    assert judge.peak >= 2  # judging overlaps the fetches either way
    conn.close()


def test_session_takes_its_http_slots_from_the_task_env():
    from types import SimpleNamespace

    def free_slots(session):
        taken = 0
        while session.http_slots.acquire(blocking=False):
            taken += 1
        return taken

    env = SimpleNamespace(config={"start_url": "http://site/"}, http_concurrency=3)
    assert free_slots(EndpointSession.from_env(env, "")) == 3
    assert free_slots(EndpointSession.from_env(SimpleNamespace(config={"start_url": "http://site/"}), "")) == 1


def test_single_page_listing_is_not_prefetched_beyond_its_first_page(monkeypatch):
    monkeypatch.setattr(ReadAcquisition, "SPECULATIVE_PAGES", 2)
    cfg = catalog_config()
    read_spec = cfg["tables"]["items"]["endpoint_read"]
    read_spec["pagination"] = {"page_param": "p", "max_page_size": 50, "limit_param": "size", "short_page_ends": True}
    catalog, conn = Catalog(cfg), duckdb.connect()
    plan = plan_read("items", sqlglot.parse_one("SELECT id FROM items WHERE name LIKE '%shoe%'", read="duckdb"), catalog, conn)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(0.01)
    EndpointReader(ExecutionContext(read_only=True)).execute_read(plan, catalog, conn, session)
    assert [parse_qs(urlsplit(u).query)["p"] for u in session.http.calls] == [["1"]]
    conn.close()
