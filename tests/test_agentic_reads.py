"""Agent-controlled collection retains deterministic extraction and SQL replay."""

import json
from urllib.parse import parse_qs, urlsplit

import duckdb
import pyarrow as pa
import pytest
import requests
import sqlglot

from sqlact.sql.catalog import Catalog
from sqlact.sql.contracts import (
    ExecutionContext,
    ExecutionResult,
    IncompleteRead,
    ReadResult,
    TypedRelation,
)
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from runner_utils.llm_config import LLMConfig


@pytest.fixture(autouse=True)
def sequential_acquisition(monkeypatch):
    """These tests pin exact request sequences; speculation is tested separately."""
    from sqlact.sql.read_acquisition import ReadAcquisition

    monkeypatch.setattr(ReadAcquisition, "SPECULATIVE_PAGES", 0)


def config(pagination=None):
    return {
        "schema": "CREATE TABLE items(id INTEGER PRIMARY KEY,name TEXT,price INTEGER,category TEXT);",
        "tables": {
            "items": {
                "start_url": "http://site/items",
                "endpoint_read": {
                    "url": {"source": "fixed", "fixed": "/items"},
                    "json_records": {"path": "items"},
                    "pagination": pagination,
                    "fields": {
                        name: {"json_key": name}
                        for name in ["id", "name", "price", "category"]
                    },
                    "param_bindings": [
                        {
                            "match": "category = '$v'",
                            "param": "cat",
                            "value": "$v",
                            "approximate": False,
                        }
                    ],
                },
            }
        },
    }


class HTTP:
    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def request(self, method, url, **kwargs):
        assert method == "GET"
        self.calls.append(url)
        r = requests.Response()
        r.status_code, r.url = 200, url
        r._content = self.handler(url).encode()
        return r


def read(sql, cfg, handler, monkeypatch, semantic=None):
    catalog = Catalog(cfg)
    conn = duckdb.connect()
    if semantic is not None:
        from sqlact.sql.udf import register_semantic_functions

        register_semantic_functions(conn, semantic)
    plan = plan_read("items", sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    context = ExecutionContext(read_only=True)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(handler)
    agent = EndpointReader(context)
    agent.trust_empty = True      # a page without rows is an empty result, as the agent would accept it
    result = agent.execute_read(plan, catalog, conn, session)
    return result, plan, conn, session, context


def test_page_budget_resumes_and_replay_applies_filter_order_limit(monkeypatch):
    pages = [
        [{"id": 1, "name": "a", "price": 2}, {"id": 2, "name": "b", "price": 3}],
        [{"id": 3, "name": "c", "price": 9}, {"id": 4, "name": "d", "price": 4}],
        [],
    ]
    cfg = config({"page_param": "p", "max_page_size": 2, "limit_param": "size"})

    def handler(url):
        page = int(parse_qs(urlsplit(url).query)["p"][0])
        return json.dumps({"items": pages[page - 1]})

    result, plan, conn, session, _ = read(
        "SELECT name FROM items WHERE price>2 ORDER BY price DESC LIMIT 1",
        cfg,
        handler,
        monkeypatch,
    )
    assert result.status == "complete" and result.relation.data.num_rows == 4
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"name": "c"}]
    assert [parse_qs(urlsplit(u).query)["p"] for u in session.http.calls] == [
        ["1"],
        ["2"],
        ["3"],
    ]
    conn.close()


def test_unordered_limit_counts_local_matches_nulls_and_unique_identities(monkeypatch):
    pages = [
        [{"id": 1, "price": None}, {"id": 2, "price": 2}],
        [{"id": 3, "price": 5}],
        [{"id": 3, "price": 5}, {"id": 4, "price": 6}],
    ]
    result, plan, conn, session, context = read(
        "SELECT id FROM items WHERE price >= 4 LIMIT 1 OFFSET 1",
        config({"page_param": "p"}),
        lambda url: json.dumps(
            {"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]}
        ),
        monkeypatch,
    )
    assert len(session.http.calls) == 3
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 4}]
    assert [
        e["matched_rows"] for e in context.trace if e["phase"] == "read_bound_check"
    ] == [0, 1, 2]
    assert result.evidence[0]["completion"] == "local_predicate_bound"
    conn.close()


@pytest.mark.parametrize(
    "where",
    [
        "price >= 4 AND id > 0",
        "id > 0 AND price >= 4 AND price < 100",
        "lower(CAST(price AS VARCHAR)) <> 'x' AND price >= 4",
    ],
)
def test_unordered_limit_stops_on_combined_predicates(monkeypatch, where):
    pages = [
        [{"id": 1, "price": None}, {"id": 2, "price": 2}],
        [{"id": 3, "price": 5}],
        [{"id": 4, "price": 6}],
        [{"id": 5, "price": 7}],
    ]
    result, plan, conn, session, _ = read(
        f"SELECT id FROM items WHERE {where} LIMIT 1",
        config({"page_param": "p"}),
        lambda url: json.dumps(
            {"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]}
        ),
        monkeypatch,
    )
    assert len(session.http.calls) == 2
    assert result.evidence[0]["completion"] == "local_predicate_bound"
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 3}]
    conn.close()


def test_semantic_limit_checks_with_shared_backend_and_final_replay_uses_cache(
    monkeypatch,
):
    from sqlact.sql.udf import SemanticBackend

    class Judge:
        def generate(self, prompt, **kwargs):
            rows = json.loads(prompt.split("\n")[-1])
            return json.dumps(
                {
                    "matching_ids": [r["id"] for r in rows if r["content"] == "needle"],
                    "input_count": len(rows),
                }
            )

    backend = SemanticBackend(Judge())
    pages = [[{"id": 1, "name": "no"}], [{"id": 2, "name": "needle"}]]
    result, plan, conn, session, _ = read(
        "SELECT id FROM items WHERE semantic_like(name, 'needle') LIMIT 1",
        config({"page_param": "p"}),
        lambda url: json.dumps(
            {"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]}
        ),
        monkeypatch,
        semantic=backend,
    )
    assert len(session.http.calls) == 2
    assert backend.batches == [1, 1]
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 2}]
    assert backend.batches == [1, 1]
    conn.close()


def test_literal_and_semantic_limit_stops_at_the_first_match(monkeypatch):
    """A search-bound literal plus a semantic filter (the wishlist plans) stops on the first match."""
    from sqlact.sql.udf import SemanticBackend

    class Judge:
        def generate(self, prompt, **kwargs):
            rows = json.loads(prompt.split("\n")[-1])
            return json.dumps(
                {
                    "matching_ids": [r["id"] for r in rows if "white" in r["content"]],
                    "input_count": len(rows),
                }
            )

    pages = [
        [{"id": 1, "name": "black desk"}, {"id": 2, "name": "desk lamp"}],
        [{"id": 3, "name": "white desk"}],
        [{"id": 4, "name": "white desk with drawers"}],
    ]
    result, plan, conn, session, _ = read(
        "SELECT id FROM items WHERE name ILIKE '%desk%' AND satisfy(name, 'a white desk') LIMIT 1",
        config({"page_param": "p"}),
        lambda url: json.dumps(
            {"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]}
        ),
        monkeypatch,
        semantic=SemanticBackend(Judge()),
    )
    assert len(session.http.calls) == 2
    assert result.evidence[0]["completion"] == "local_predicate_bound"
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 3}]
    conn.close()


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM items LIMIT 1",
        "SELECT DISTINCT price FROM items LIMIT 1",
        "SELECT id FROM items ORDER BY price DESC LIMIT 1",
        "SELECT id FROM items WHERE random() < 0.5 LIMIT 1",
    ],
)
def test_global_or_volatile_queries_are_not_stopped_by_local_limit_probe(
    monkeypatch, sql
):
    pages = [[{"id": 1, "price": 1}], [{"id": 2, "price": 9}], []]
    result, _, conn, session, context = read(
        sql,
        config({"page_param": "p"}),
        lambda url: json.dumps(
            {"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]}
        ),
        monkeypatch,
    )
    assert result.status == "complete" and len(session.http.calls) == 3
    assert not any(e["phase"] == "read_bound_check" for e in context.trace)
    conn.close()


def _optional_field_config():
    cfg = config()
    cfg["tables"]["items"]["endpoint_read"].update(
        {
            "json_records": None,
            "row_selector": "li.row",
            "fields": {
                "id": {"selector": ".id", "transform": "int"},
                "category": {"selector": ".cat"},
            },
        }
    )
    return cfg


# The second row has no category element, as an order line without a color option has none.
OPTIONAL_FIELD_HTML = (
    '<li class="row"><span class="id">1</span><span class="cat">red</span></li>'
    '<li class="row"><span class="id">2</span></li>'
)


def test_multiple_sorted_sources_do_not_stop_at_first_source_limit(monkeypatch):
    cfg = config()
    cfg["tables"]["items"]["endpoint_read"]["natural_order"] = {
        "column": "price",
        "direction": "asc",
    }

    def handler(url):
        category = parse_qs(urlsplit(url).query)["cat"][0]
        return json.dumps(
            {
                "items": [
                    {
                        "id": 1 if category == "A" else 2,
                        "price": 20 if category == "A" else 1,
                    }
                ]
            }
        )

    result, plan, conn, session, _ = read(
        "SELECT price FROM items WHERE category IN ('A','B') ORDER BY price LIMIT 1",
        cfg,
        handler,
        monkeypatch,
    )
    assert len(session.http.calls) == 2
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"price": 1}]
    conn.close()


def test_read_mode_rejects_write_method_and_undeclared_action_route(monkeypatch):
    def script(tools, _inputs):
        from sqlact.sql.contracts import ExecutionError

        with pytest.raises(ExecutionError, match="state-changing"):
            tools["http_request"]("POST", "/items")
        with pytest.raises(ExecutionError, match="route"):
            tools["http_request"]("GET", "/items/delete/1")
        tools["collect_candidates"]()
        tools["finish_read"]("complete", "Read only the declared source")

    result, _, conn, session, _ = read(
        "SELECT id FROM items",
        config(),
        lambda _: '{"items":[{"id":1}]}',
        monkeypatch,
        script,
    )
    assert result.status == "complete" and len(session.http.calls) == 1
    conn.close()


def test_limit_zero_does_not_invoke_model_or_network(monkeypatch):
    def forbidden(*_):
        pytest.fail("LIMIT 0 must not perform I/O")

    result, _, conn, session, _ = read(
        "SELECT name FROM items LIMIT 0", config(), forbidden, monkeypatch, forbidden
    )
    assert result.status == "complete" and result.relation.data.num_rows == 0
    assert session.http.calls == []
    conn.close()


def test_keyed_html_resolver_feeds_json_collection_and_keeps_entry_identity(
    monkeypatch,
):
    cfg = config()
    cfg["schema"] = cfg["schema"].replace(
        "category TEXT", "category TEXT,page_url TEXT"
    )
    table = cfg["tables"]["items"]
    table.update(start_url="{page_url}", entry_keys=["page_url"])
    spec = table["endpoint_read"]
    spec.update(
        url={
            "source": "resolve",
            "key": "page_url",
            "resolve": {"extract": 'data-id="(\\d+)"', "template": "/api/{id}"},
        },
        access_keys=["page_url"],
    )

    def handler(url):
        return (
            '<div data-id="7"></div>'
            if url.endswith("/product")
            else '{"items":[{"id":1,"name":"A"}]}'
        )

    result, plan, conn, session, _ = read(
        "SELECT name FROM items WHERE page_url='http://site/product'",
        cfg,
        handler,
        monkeypatch,
    )
    assert session.http.calls == ["http://site/product", "http://site/api/7"]
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"name": "A"}]
    assert result.relation.navigation[0]["listing_url"] == "http://site/product"
    conn.close()


def test_wrapped_html_next_control_is_used_for_pagination(monkeypatch):
    cfg = config({"page_param": "p", "next_selector": "a.next"})
    cfg["tables"]["items"]["endpoint_read"].update(
        json_records=None,
        row_selector="li",
        fields={"id": {"selector": "b", "transform": "int"}},
    )

    def handler(url):
        page = int(parse_qs(urlsplit(url).query)["p"][0])
        body = f"<li><b>{page}</b></li>" + (
            '<a class="next" href="?p=2">Next</a>' if page == 1 else ""
        )
        return json.dumps({"html": body})

    result, plan, conn, session, _ = read(
        "SELECT id FROM items", cfg, handler, monkeypatch
    )
    assert len(session.http.calls) == 2
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [
        {"id": 1},
        {"id": 2},
    ]
    conn.close()


def test_common_receipt_table_keeps_later_only_fields_and_partial_state():
    result = ExecutionResult.from_receipts(
        [
            {"status": "unknown", "target_index": 0, "error": "timeout"},
            {"status": "not_attempted", "target_index": 1, "evidence": "not sent"},
        ]
    )
    assert result.status == "incomplete"
    assert result.relation.data.to_pylist()[1]["evidence"] == "not sent"


def test_clean_read_is_published_without_the_agent(monkeypatch):
    pages = [[{"id": 1, "name": "a", "price": 2}, {"id": 2, "name": "b", "price": 3}], [{"id": 3, "name": "c", "price": 4}]]

    def handler(url):
        return json.dumps({"items": pages[int(parse_qs(urlsplit(url).query)["p"][0]) - 1]})

    cfg = config({"page_param": "p", "max_page_size": 2, "limit_param": "size", "short_page_ends": True})
    catalog, conn = Catalog(cfg), duckdb.connect()
    plan = plan_read("items", sqlglot.parse_one("SELECT name FROM items WHERE price > 2", read="duckdb"), catalog, conn)
    context = ExecutionContext(read_only=True)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(handler)
    agent = EndpointReader(context)
    result = agent.execute_read(plan, catalog, conn, session)
    assert result.status == "complete" and result.relation.data.num_rows == 3
    published = [e for e in context.trace if e["phase"] == "execution_result"]
    assert published[-1]["backend"] == "deterministic"
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"name": "b"}, {"name": "c"}]
    conn.close()


def test_a_page_past_the_end_that_repeats_an_earlier_page_ends_the_read(monkeypatch):
    # Magento's UI grids answer an out-of-range page number with page 1 again, so a total that is a
    # multiple of the page size never yields a short page. The read must stop there, not at its time limit.
    pages = [[{"id": 1, "name": "a", "price": 2}, {"id": 2, "name": "b", "price": 3}],
             [{"id": 3, "name": "c", "price": 4}, {"id": 4, "name": "d", "price": 5}]]

    def handler(url):
        page = int(parse_qs(urlsplit(url).query)["p"][0])
        return json.dumps({"items": pages[page - 1] if page <= len(pages) else pages[0]})

    cfg = config({"page_param": "p", "max_page_size": 2, "limit_param": "size", "short_page_ends": True})
    catalog, conn = Catalog(cfg), duckdb.connect()
    plan = plan_read("items", sqlglot.parse_one("SELECT name FROM items", read="duckdb"), catalog, conn)
    context = ExecutionContext(read_only=True)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(handler)
    result = EndpointReader(context).execute_read(plan, catalog, conn, session)
    assert result.status == "complete" and result.relation.data.num_rows == 4
    assert len(session.http.calls) == 3
    pages_read = [e for e in context.trace if e["phase"] == "read_candidates_page"]
    assert pages_read[-1]["reason"] == "repeated_page"
    conn.close()


def sorted_config(**extra):
    cfg = config({"page_param": "p"})
    read_spec = cfg["tables"]["items"]["endpoint_read"]
    read_spec["param_bindings"] += [
        {
            "match": "name LIKE '%$v%'",
            "param": "q",
            "value": "$v",
            "approximate": True,
            **extra,
        },
        {
            "match": "ORDER BY $col $dir",
            "param": "sort",
            "values": {"price": "price"},
            "dir": {"param": "dir", "values": {"asc": "asc", "desc": "desc"}},
            "approximate": False,
        },
    ]
    return cfg


def paged(pages):
    def handler(url):
        page = int(parse_qs(urlsplit(url).query)["p"][0])
        return json.dumps({"items": pages[page - 1] if page <= len(pages) else []})

    return handler


def test_ordered_top_k_stops_after_boundary_ties_with_local_filters(monkeypatch):
    pages = [
        [{"id": 1, "name": "a", "price": 1}, {"id": 2, "name": "b", "price": 2}],
        [{"id": 3, "name": "a", "price": 3}, {"id": 4, "name": "a", "price": 3}],
        [{"id": 5, "name": "a", "price": 3}, {"id": 6, "name": "a", "price": 4}],
        [{"id": 7, "name": "a", "price": 0}],
    ]
    result, plan, conn, session, context = read(
        "SELECT id FROM items WHERE price > 0 AND id <> 2 ORDER BY price, id DESC LIMIT 2",
        sorted_config(),
        paged(pages),
        monkeypatch,
    )
    # Page 2 reaches two matches, but the boundary price 3 continues on page 3.
    assert len(session.http.calls) == 3
    assert parse_qs(urlsplit(session.http.calls[0]).query)["sort"] == ["price"]
    assert result.evidence[0]["completion"] == "ordered_bound"
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 1}, {"id": 5}]
    conn.close()


def test_ordered_stop_turns_off_when_site_order_is_not_the_column_order(monkeypatch):
    pages = [
        [{"id": 1, "name": "a", "price": 5}, {"id": 2, "name": "a", "price": 1}],
        [{"id": 3, "name": "a", "price": 0}],
        [],
    ]
    result, plan, conn, session, context = read(
        "SELECT id FROM items WHERE price >= 0 ORDER BY price LIMIT 1",
        sorted_config(),
        paged(pages),
        monkeypatch,
    )
    assert len(session.http.calls) == 3  # every page: the site's order is not used
    assert any(e.get("disabled") for e in context.trace if e["phase"] == "read_order_check")
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 3}]
    conn.close()


def relevance_config(max_pages=5):
    cfg = sorted_config(default_order="relevance")
    cfg["tables"]["items"]["endpoint_read"]["relevance_scan"] = {
        "min_pages": 2,
        "dry_pages": 2,
        "max_pages": max_pages,
    }
    return cfg


def test_relevance_scan_stops_when_matches_dry_up_and_keeps_requested_sort_for_landing(
    monkeypatch,
):
    pages = [
        [{"id": 1, "name": "shoe rack", "price": 9}],
        [{"id": 2, "name": "shoe shelf", "price": 3}],
        [{"id": 3, "name": "lace", "price": 1}],
        [{"id": 4, "name": "sock", "price": 1}],
        [{"id": 5, "name": "shoe box", "price": 1}],
    ]
    result, plan, conn, session, context = read(
        "SELECT id FROM items WHERE name LIKE '%shoe%' ORDER BY price LIMIT 1",
        relevance_config(),
        paged(pages),
        monkeypatch,
    )
    assert len(session.http.calls) == 4
    request = parse_qs(urlsplit(session.http.calls[0]).query)
    assert request["q"] == ["shoe"] and "sort" not in request
    assert result.evidence[0]["completion"] == "relevance_bound"
    landing = parse_qs(urlsplit(result.relation.navigation[0]["listing_url"]).query)
    assert landing["sort"] == ["price"] and landing["dir"] == ["asc"]
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 2}]
    conn.close()


def semantic_relevance_config(max_pages=3):
    cfg = relevance_config(max_pages)
    cfg["tables"]["items"]["endpoint_read"]["param_bindings"].append(
        {
            "match": "semantic_like(name, $kw)",
            "param": "q",
            "value": "$kw",
            "approximate": True,
            "default_order": "relevance",
        }
    )
    return cfg


class ShoeJudge:
    def generate(self, prompt, **kwargs):
        rows = json.loads(prompt.split("\n")[-1])
        return json.dumps(
            {"matching_ids": [r["id"] for r in rows if "shoe" in r["content"]], "input_count": len(rows)}
        )


def test_semantic_relevance_scan_caps_a_listing_where_matches_never_dry_up(monkeypatch):
    from sqlact.sql.udf import SemanticBackend

    pages = [[{"id": i, "name": f"shoe {i}", "price": i}] for i in range(1, 9)]
    result, _plan, conn, session, _context = read(
        "SELECT MIN(price), MAX(price) FROM items WHERE semantic_like(name, 'shoe')",
        semantic_relevance_config(max_pages=3),
        paged(pages),
        monkeypatch,
        semantic=SemanticBackend(ShoeJudge()),
    )
    assert len(session.http.calls) == 3
    assert result.evidence[0]["completion"] == "relevance_cap"
    conn.close()


def test_literal_relevance_scan_reads_until_literal_matches_end_despite_other_filters(monkeypatch):
    # Brand pages rank first; the unrelated price filter matches sparsely and
    # must not end the scan while pages still match the name.
    pages = [
        [{"id": 1, "name": "sony tv", "price": 90}],
        [{"id": 2, "name": "sony radio", "price": 80}],
        [{"id": 3, "name": "sony camera", "price": 70}],
        [{"id": 4, "name": "sony earbuds", "price": 5}],
        [{"id": 5, "name": "lamp", "price": 1}],
        [{"id": 6, "name": "desk", "price": 2}],
        [{"id": 7, "name": "sony cable", "price": 3}],
    ]
    result, plan, conn, session, _context = read(
        "SELECT id FROM items WHERE name LIKE '%sony%' AND price < 10",
        relevance_config(max_pages=2),
        paged(pages),
        monkeypatch,
    )
    assert len(session.http.calls) == 6
    assert result.evidence[0]["completion"] == "relevance_bound"
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 4}]
    conn.close()


def test_relevance_scan_requires_declared_limits():
    from sqlact.sql.config_loader import _validate_endpoint_read

    spec = sorted_config(default_order="relevance")["tables"]["items"]["endpoint_read"]
    with pytest.raises(AssertionError, match="relevance_scan"):
        _validate_endpoint_read("items", spec)
    spec["relevance_scan"] = {"min_pages": 3, "dry_pages": 1, "max_pages": 2}
    with pytest.raises(AssertionError, match="min_pages"):
        _validate_endpoint_read("items", spec)


def test_comparison_with_an_empty_scalar_subquery_reads_nothing(monkeypatch):
    def handler(url):
        pytest.fail("a predicate compared with NULL cannot select any row")

    cfg = config({"page_param": "p"})
    catalog, conn = Catalog(cfg), duckdb.connect()
    conn.execute("CREATE TABLE cat AS SELECT 'x' AS name WHERE false")
    plan = plan_read(
        "items",
        sqlglot.parse_one("SELECT id FROM items WHERE category = (SELECT name FROM cat)", read="duckdb"),
        catalog,
        conn,
    )
    assert plan.branches == []
    session = EndpointSession("http://site/", None)
    session.http = HTTP(handler)
    result = EndpointReader(ExecutionContext(read_only=True)).execute_read(
        plan, catalog, conn, session
    )
    assert result.status == "complete" and result.relation.data.num_rows == 0
    conn.close()


def test_detail_fan_out_beyond_page_budget_completes_without_the_agent(monkeypatch):
    from sqlact.sql.read_acquisition import ReadSource

    cfg = config()
    spec = cfg["tables"]["items"]["endpoint_read"]
    sources = [ReadSource(i, 0, f"http://site/items?cat={i}", spec) for i in range(230)]
    monkeypatch.setattr("sqlact.sql.read_acquisition.prepare_sources", lambda *args: sources)
    catalog, conn = Catalog(cfg), duckdb.connect()
    plan = plan_read("items", sqlglot.parse_one("SELECT id FROM items", read="duckdb"), catalog, conn)
    session = EndpointSession("http://site/", None)
    session.http = HTTP(lambda url: json.dumps({"items": [{"id": int(parse_qs(urlsplit(url).query)["cat"][0])}]}))
    result = EndpointReader(ExecutionContext(read_only=True)).execute_read(
        plan, catalog, conn, session
    )
    assert result.status == "complete" and result.relation.data.num_rows == 230
    conn.close()


def test_relevance_scan_does_not_dry_up_before_its_first_match(monkeypatch):
    pages = [
        [{"id": 1, "name": "red phone case", "price": 9}],
        [{"id": 2, "name": "blue phone case", "price": 8}],
        [{"id": 3, "name": "eyzutak case", "price": 7}],
        [{"id": 4, "name": "green phone case", "price": 6}],
        [{"id": 5, "name": "black phone case", "price": 5}],
        [{"id": 6, "name": "eyzutak ring case", "price": 4}],
    ]
    result, plan, conn, session, _context = read(
        "SELECT id FROM items WHERE name LIKE '%eyzutak%'",
        relevance_config(max_pages=10),
        paged(pages),
        monkeypatch,
    )
    assert len(session.http.calls) == 5  # page 3 is the first match; pages 4-5 dry
    assert replay_read(conn, plan, result.relation).data.to_pylist() == [{"id": 3}]
    conn.close()


def test_relevance_scan_without_any_match_stops_at_the_cap(monkeypatch):
    pages = [[{"id": i, "name": f"phone case {i}", "price": i}] for i in range(1, 9)]
    result, _plan, conn, session, _context = read(
        "SELECT id FROM items WHERE name LIKE '%eyzutak%'",
        relevance_config(max_pages=3),
        paged(pages),
        monkeypatch,
    )
    assert len(session.http.calls) == 3
    assert result.evidence[0]["completion"] == "relevance_cap"
    conn.close()
