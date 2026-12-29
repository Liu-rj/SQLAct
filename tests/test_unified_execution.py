"""Differential tests for actual SQL semantics at execution boundaries."""

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import duckdb
import pandas as pd
import pyarrow as pa
import pytest
import sqlglot

from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql, CompileError
from sqlact.sql.contracts import TypedRelation, ExecutionError
from sqlact.sql.mutation import prepare_mutation
from sqlact.sql.read_planner import plan_read, execute_read
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.udf import SemanticBackend, register_semantic_functions, SemanticError


def config():
    return {
        "schema": """CREATE TABLE items(id INTEGER PRIMARY KEY, a VARCHAR,b VARCHAR,c VARCHAR,
        price INTEGER, stock INTEGER, status VARCHAR);""",
        "tables": {
            "items": {
                "columns": ["id", "a", "b", "c", "price", "stock", "status"],
                "start_url": "/items",
                "insert": {},
                "update": {},
                "delete": {},
                "endpoint_read": {
                    "url": {"source": "fixed", "fixed": "/items"},
                    "json_records": {"path": "items"},
                    "pagination": {"page_param": "page"},
                    "access_keys": [],
                    "param_bindings": [
                        {
                            "match": "c = '$v'",
                            "param": "c",
                            "value": "$v",
                            "approximate": False,
                        }
                    ],
                    "fields": {
                        c: {
                            "json_key": c,
                            "transform": "int"
                            if c in ("id", "price", "stock")
                            else "text",
                        }
                        for c in ["id", "a", "b", "c", "price", "stock", "status"]
                    },
                },
            }
        },
    }


ROWS = [
    {
        "id": 1,
        "a": "yes",
        "b": "no",
        "c": "no",
        "price": 10,
        "stock": 8,
        "status": "active",
    },
    {
        "id": 2,
        "a": "no",
        "b": "yes",
        "c": "yes",
        "price": 20,
        "stock": 3,
        "status": "active",
    },
    {
        "id": 3,
        "a": "no",
        "b": "yes",
        "c": "no",
        "price": 30,
        "stock": 5,
        "status": "inactive",
    },
]


class Pages(EndpointSession):
    def __init__(self):
        super().__init__("http://example.test", None)
        self.urls = []

    def get(self, url):
        self.urls.append(url)
        query = parse_qs(urlparse(url).query)
        rows = [r for r in ROWS if not query.get("c") or r["c"] == query["c"][0]]
        p = int(query.get("page", ["1"])[0])
        return json.dumps({"items": rows[(p - 1) * 2 : p * 2]})


class Oracle:
    def generate(self, prompt, **kwargs):
        rows = json.loads(prompt.split("\n")[-1])
        return json.dumps(
            {
                "matching_ids": [
                    row["id"] for row in rows if row["keyword"] in row["content"]
                ],
                "input_count": len(rows),
            }
        )


# Compiler and logical catalog


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT missing FROM items",
        "WITH X AS (SELECT * FROM items a JOIN items b ON a.id=b.id) SELECT * FROM X",
        "WITH bad AS (SELECT * FROM bad) SELECT * FROM bad",
    ],
)
def test_invalid_plans_fail_before_execution(sql):
    with pytest.raises(CompileError):
        compile_agent_sql([sql], config())


def test_wildcard_keeps_extra_expressions():
    step = compile_agent_sql(["SELECT i.*, price+1 AS extra FROM items i"], config())[
        0
    ].steps[0]
    assert "extra" in dict(step.output_schema)
    assert len(step.output_schema) == 8


def test_nested_and_recursive_local_graphs_remain_executable():
    for sql in [
        "SELECT * FROM (WITH x AS (SELECT 42 AS value) SELECT * FROM x) q",
        "WITH RECURSIVE x(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM x WHERE n<5) SELECT * FROM x",
    ]:
        plan = compile_agent_sql([sql], config())[0]
        assert len(plan.steps) == 1
        conn = duckdb.connect()
        assert (
            conn.execute(plan.steps[0].sql).fetchall() == conn.execute(sql).fetchall()
        )


def test_dml_cte_source_is_scheduled():
    sql = "WITH S AS (SELECT id,price FROM items) INSERT INTO items(id,price) SELECT id+10,price FROM S"
    plan = compile_agent_sql([sql], config())[0]
    assert [s.route for s in plan.steps] == ["web_select", "web_insert"]


def test_logical_catalog_explains_read_scope_without_transport_details():
    cfg = config()
    cfg["tables"]["items"]["candidate_requires_any"] = ["a", "c"]
    logical = Catalog(cfg).logical_view()
    assert "Read scope:" in logical and "['a', 'c']" in logical
    assert "/items" not in logical and "param_bindings" not in logical


# Read acquisition and complete SQL replay


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT id FROM items WHERE a='yes' OR b='yes' AND c='yes' ORDER BY id",
        "SELECT COUNT(*) AS n FROM items LIMIT 1",
        "SELECT id FROM items WHERE a='YES'",
        "SELECT id,price+1 AS v FROM items ORDER BY price DESC LIMIT 1 OFFSET 1",
        "SELECT id FROM items WHERE NOT(c='yes') ORDER BY id",
    ],
)
def test_endpoint_plan_matches_complete_duckdb(sql):
    cat = Catalog(config())
    conn = duckdb.connect()
    conn.register("items", pd.DataFrame(ROWS))
    expected = conn.execute(sql).fetchall()
    ast = compile_agent_sql([sql], cat)[0].steps[0].ast
    actual = execute_read(plan_read("items", ast, cat, conn), cat, conn, Pages())
    assert list(actual.data.to_pylist()) == [
        dict(zip(actual.data.column_names, row)) for row in expected
    ]


def test_tuple_entry_inputs_keep_corresponding_rows():
    cfg = {
        "schema": "CREATE TABLE details(project VARCHAR, branch VARCHAR, value VARCHAR)",
        "tables": {
            "details": {
                "columns": ["project", "branch", "value"],
                "start_url": "http://site/{project}/{branch}",
            }
        },
    }
    conn = duckdb.connect()
    conn.execute(
        "CREATE TABLE inputs AS SELECT * FROM (VALUES ('A','main'),('B','dev')) t(project,branch)"
    )
    ast = sqlglot.parse_one(
        "SELECT value FROM details WHERE (project,branch) IN (SELECT project,branch FROM inputs)",
        read="duckdb",
    )
    plan = plan_read("details", ast, Catalog(cfg), conn)
    assert [e[0][0] for e in plan.entries] == [
        "http://site/A/main",
        "http://site/B/dev",
    ]


def test_required_html_field_missing_is_not_sql_null():
    from sqlact.sql.endpoint_executor import parse_single
    from sqlact.sql.contracts import IncompleteRead

    spec = {"fields": {"body": {"selector": ".body"}}, "_required_fields": ["body"]}
    with pytest.raises(IncompleteRead):
        parse_single("<div>wrong template</div>", spec)
    assert parse_single('<div class="body"></div>', spec) == {"body": None}


def test_repeated_cursor_is_incomplete_not_eof():
    from sqlact.sql.endpoint_executor import _fetch_bounded

    session = Pages()
    session.strict_reads = True
    _fetch_bounded(
        session,
        duckdb.connect(),
        config()["tables"]["items"]["endpoint_read"],
        [],
        lambda *args: "/items?page=1",
        None,
        0,
        complete_scan=True,
    )
    assert session.read_diagnostics[-1]["completion"] == "incomplete"
    assert session.read_diagnostics[-1]["reason"] == "repeated_cursor"


def test_json_null_record_remains_a_row_but_missing_field_is_incomplete():
    from sqlact.sql.endpoint_executor import _json_records
    from sqlact.sql.contracts import IncompleteRead

    spec = {
        "json_records": {"path": "items"},
        "fields": {"body": {"json_key": "body"}},
        "_required_fields": ["body"],
    }
    assert _json_records('{"items":[{"body":null}]}', spec) == [{"body": None}]
    with pytest.raises(IncompleteRead):
        _json_records('{"items":[{}]}', spec)


def test_pagination_overrides_fixed_page_parameter_without_duplicates():
    from sqlact.sql.endpoint_executor import _pagination_url_fn
    from urllib.parse import parse_qs, urlparse

    session = Pages()
    paging = _pagination_url_fn(
        {"page_param": "paging[current]"},
        "http://example.test/grid?paging[current]=1&filter=",
        session,
    )
    assert parse_qs(urlparse(paging(2)).query, keep_blank_values=True) == {
        "paging[current]": ["2"],
        "filter": [""],
    }


def test_offset_pagination_uses_declared_start_and_step():
    from sqlact.sql.endpoint_executor import _pagination_url_fn
    from urllib.parse import parse_qs, urlparse

    f = _pagination_url_fn(
        {"page_param": "offset", "start": 0, "step": 40},
        "http://site/commits?format=json",
        Pages(),
    )
    assert [parse_qs(urlparse(f(n)).query)["offset"] for n in [1, 2, 3]] == [
        ["0"],
        ["40"],
        ["80"],
    ]


def test_declared_short_page_is_verified_exhaustion():
    from sqlact.sql.endpoint_executor import _fetch_bounded

    spec = config()["tables"]["items"]["endpoint_read"]
    spec["pagination"].update(max_page_size=2, short_page_ends=True)
    session = Pages()
    session.strict_reads = True
    rows = _fetch_bounded(
        session,
        duckdb.connect(),
        spec,
        [],
        lambda page, *_: f"/items?page={page}",
        None,
        0,
        complete_scan=True,
    )
    assert len(rows) == 3
    assert session.read_diagnostics[-1]["reason"] == "declared_short_page"
    assert session.read_diagnostics[-1]["pages"] == 2


def test_endpoint_column_analysis_uses_ast_for_timestamp_literals():
    from sqlact.sql.endpoint_executor import _referenced_columns

    assert _referenced_columns(
        {
            "type": "comparison",
            "left": "c.created_at",
            "operator": ">=",
            "right": "CAST('2023-03-05 00:00:00' AS TIMESTAMP)",
        }
    ) == {"created_at"}
    assert _referenced_columns(
        {"type": "in_list", "column": "id", "values": [1, 2]}
    ) == {"id"}


@pytest.mark.parametrize(
    "predicate,interval",
    [
        ("price < 20", "0-20"),
        ("price <= 20", "0-21"),
        ("price BETWEEN 10 AND 20", "10-21"),
        ("price > 10 AND price <= 20", "11-21"),
        ("price <= 25 AND price >= 15", "15-26"),
        ("price > 19.5", "20-"),
        ("price <= 19.5", "0-20"),
    ],
)
def test_half_open_endpoint_interval_preserves_inclusive_sql_boundaries(
    predicate, interval
):
    cfg = config()
    spec = cfg["tables"]["items"]["endpoint_read"]
    for match, ends in [
        ("price BETWEEN $lo AND $hi", {"lower": "$lo", "upper": "$hi"}),
        ("price >= $lo", {"lower": "$lo"}),
        ("price <= $hi", {"upper": "$hi"}),
    ]:
        spec["param_bindings"].append(
            {
                "match": match,
                "param": "range",
                "approximate": True,
                "interval": {**ends, "default_lower": "0", "step": "1"},
            }
        )

    class HalfOpenPages(Pages):
        def get(self, url):
            self.urls.append(url)
            query = parse_qs(urlparse(url).query)
            lower, upper = query["range"][0].split("-")
            rows = [
                r
                for r in ROWS
                if (not lower or r["price"] >= float(lower))
                and (not upper or r["price"] < float(upper))
            ]
            page = int(query.get("page", ["1"])[0])
            return json.dumps({"items": rows[(page - 1) * 2 : page * 2]})

    cat = Catalog(cfg)
    conn = duckdb.connect()
    conn.register("items", pd.DataFrame(ROWS))
    sql = "SELECT id,price FROM items WHERE " + predicate + " ORDER BY id"
    expected = conn.execute(sql).fetchall()
    session = HalfOpenPages()
    result = execute_read(
        plan_read("items", sqlglot.parse_one(sql), cat, conn), cat, conn, session
    )
    assert [tuple(row.values()) for row in result.data.to_pylist()] == expected
    assert parse_qs(urlparse(session.urls[0]).query)["range"] == [interval]


@pytest.mark.parametrize(
    "operator,pattern,pushdown",
    [
        ("LIKE", "%es%", "es"),
        ("ILIKE", "%ES%", "ES"),
        ("LIKE", "%y_s%", None),
        ("LIKE", "%y%s%", None),
    ],
)
def test_literal_pattern_acquisition_keeps_duckdb_as_final_matcher(
    operator, pattern, pushdown
):
    cfg = config()
    cfg["tables"]["items"]["endpoint_read"]["param_bindings"].append(
        {
            "match": f"a {operator} '%$v%'",
            "param": "q",
            "value": "$v",
            "approximate": True,
        }
    )
    cat = Catalog(cfg)
    conn = duckdb.connect()
    conn.register("items", pd.DataFrame(ROWS))
    sql = f"SELECT id FROM items WHERE a {operator} '{pattern}' ORDER BY id"
    expected = conn.execute(sql).fetchall()
    session = Pages()
    result = execute_read(
        plan_read("items", sqlglot.parse_one(sql), cat, conn), cat, conn, session
    )
    assert [tuple(row.values()) for row in result.data.to_pylist()] == expected
    query = parse_qs(urlparse(session.urls[0]).query)
    assert query.get("q") == ([pushdown] if pushdown else None)


def test_each_relation_uses_its_own_origin_for_relative_endpoint_routes():
    cfg = config()
    cfg["tables"]["items"]["start_url"] = "http://second.test/items"
    cat = Catalog(cfg)
    conn = duckdb.connect()
    plan = plan_read("items", sqlglot.parse_one("SELECT id FROM items"), cat, conn)

    class CrossSitePages(Pages):
        def get(self, url):
            assert self.base_url == "http://second.test"
            return super().get(url)

    session = CrossSitePages()
    session.base_url = "http://first.test"
    result = execute_read(plan, cat, conn, session)
    assert result.data.num_rows == 3
    assert session.base_url == "http://first.test"
    assert result.navigation[-1]["listing_url"].startswith("http://second.test/")


def test_nested_origin_scope_restores_the_calling_relation_even_on_failure():
    session = EndpointSession("http://first.test", None)
    with session.at_origin("http://second.test/items"):
        assert session.base_url == "http://second.test"
        with pytest.raises(RuntimeError):
            with session.at_origin("http://third.test/context"):
                assert session.base_url == "http://third.test"
                raise RuntimeError("acquisition failed")
        assert session.base_url == "http://second.test"
    assert session.base_url == "http://first.test"


# Typed relations and navigation provenance


def test_typed_relation_preserves_null_text_and_padded_identifiers():
    from sqlact.sql.relational import typed_candidates

    cfg = {
        "schema": "CREATE TABLE t(id VARCHAR, body VARCHAR, amount DECIMAL(10,2))",
        "tables": {"t": {"columns": ["id", "body", "amount"], "endpoint_read": {}}},
    }
    conn = duckdb.connect()
    cat = Catalog(cfg)
    relation = typed_candidates(
        conn,
        pd.DataFrame([{"id": "000123", "body": None, "amount": "12.50"}]),
        "t",
        cat,
        ["id", "body", "amount"],
    )
    conn.register("typed", relation.data)
    assert conn.execute(
        "SELECT id,typeof(body),typeof(amount) FROM typed"
    ).fetchone() == ("000123", "VARCHAR", "DECIMAL(10,2)")


def test_invalid_required_value_is_not_coerced_to_null():
    from sqlact.sql.relational import typed_candidates

    with pytest.raises(ExecutionError):
        typed_candidates(
            duckdb.connect(),
            pd.DataFrame([{"price": "broken"}]),
            "items",
            Catalog(config()),
            ["price"],
        )


def test_local_selection_carries_only_the_selected_row_navigation():
    from sqlact.sql.relational import execute_local

    conn = duckdb.connect()
    source = TypedRelation(
        pa.table({"name": ["Shoes", "Shoes"], "depth": [1, 2]}),
        navigation=[
            {
                "table": "categories",
                "row_index": 0,
                "row": {"name": "Shoes"},
                "urls": {"page_url": "http://site/men/shoes"},
            },
            {
                "table": "categories",
                "row_index": 1,
                "row": {"name": "Shoes"},
                "urls": {"page_url": "http://site/women/shoes"},
            },
        ],
    )
    conn.register("candidates", source.data)
    node = sqlglot.parse_one(
        "SELECT name FROM candidates ORDER BY depth DESC LIMIT 1", read="duckdb"
    )
    result = execute_local(conn, node, {"candidates": source})
    assert result.data.to_pylist() == [{"name": "Shoes"}]
    assert [item["urls"]["page_url"] for item in result.navigation] == [
        "http://site/women/shoes"
    ]


def test_lineage_does_not_change_star_join_projection():
    from sqlact.sql.relational import execute_local

    conn = duckdb.connect()
    a = TypedRelation(pa.table({"id": [1, 2], "a": ["x", "y"]}))
    b = TypedRelation(pa.table({"id": [2], "b": ["z"]}))
    conn.register("a", a.data)
    conn.register("b", b.data)
    sql = "SELECT * FROM a JOIN b USING(id)"
    expected = conn.execute(sql).fetchall()
    result = execute_local(
        conn, sqlglot.parse_one(sql, read="duckdb"), {"a": a, "b": b}
    )
    assert [tuple(row.values()) for row in result.data.to_pylist()] == expected
    assert result.data.column_names == ["id", "a", "b"]


def test_listing_only_provenance_does_not_mask_complete_key_resolution():
    session = EndpointSession("http://site", None)
    session.navigation_source = {
        "table": "categories",
        "column": "name",
        "url_column": "page_url",
    }
    session.navigation_inputs = [{"table": "categories", "listing_url": "http://site/"}]
    session.navigation_resolver = lambda source, value: [
        "http://site/parent-a/items",
        "http://site/parent-b/items",
    ]
    assert session.navigation_urls("Items") == [
        "http://site/parent-a/items",
        "http://site/parent-b/items",
    ]


def test_literal_resolution_does_not_treat_an_earlier_partial_relation_as_a_full_index():
    session = EndpointSession("http://site", None)
    session.navigation_source = {
        "table": "categories",
        "column": "name",
        "url_column": "page_url",
    }
    selected = {
        "table": "categories",
        "row": {"name": "Items"},
        "urls": {"page_url": "http://site/parent-a/items"},
    }
    session.remember_relation_navigation([selected])
    session.navigation_resolver = lambda source, value: [
        "http://site/parent-a/items",
        "http://site/parent-b/items",
    ]
    assert len(session.navigation_urls("Items")) == 2
    session.navigation_inputs = [selected]
    assert session.navigation_urls("Items") == ["http://site/parent-a/items"]


@pytest.mark.parametrize("paginated", [False, True])
def test_distinct_parent_names_are_resolved_as_complete_http_sources(
    paginated, monkeypatch
):
    from sqlact.sql.runtime import Runtime
    from sqlact.sql.contracts import ExecutionContext
    from sqlact.sql.endpoint_reader import EndpointReader
    from runner_utils.llm_config import LLMConfig
    import requests

    cfg = {
        "schema": "CREATE TABLE categories(page_url VARCHAR PRIMARY KEY,name VARCHAR); CREATE TABLE products(page_url VARCHAR PRIMARY KEY,name VARCHAR,category VARCHAR);",
        "tables": {
            "categories": {
                "columns": ["page_url", "name"],
                "start_url": "http://site/categories",
                "endpoint_read": {
                    "url": {"source": "fixed", "fixed": "/categories"},
                    "json_records": {"path": "items"},
                    "fields": {
                        "page_url": {"json_key": "page_url"},
                        "name": {"json_key": "name"},
                    },
                },
            },
            "products": {
                "columns": ["page_url", "name", "category"],
                "start_url": "http://site/search",
                "candidate_requires_any": ["category"],
                "endpoint_read": {
                    "url": {"source": "fixed", "fixed": "/search"},
                    "json_records": {"path": "items"},
                    "pagination": {"page_param": "p"},
                    "fields": {
                        "page_url": {"json_key": "page_url"},
                        "name": {"json_key": "name"},
                    },
                    "navigation_source": {
                        "table": "categories",
                        "column": "name",
                        "url_column": "page_url",
                    },
                    "param_bindings": [
                        {
                            "match": "category = '$v'",
                            "url": {"via": "nav_index"},
                            "approximate": False,
                        }
                    ],
                },
            },
        },
    }
    if not paginated:
        cfg["tables"]["products"]["endpoint_read"].pop("pagination")
    runtime = Runtime(
        Catalog(cfg),
        duckdb.connect(),
        SimpleNamespace(config={"start_url": "http://site/"}),
        ExecutionContext(),
    )
    calls = []

    def get(url):
        calls.append(url)
        path = urlparse(url).path
        if path == "/categories":
            rows = [
                {"name": "Items", "page_url": "http://site/a"},
                {"name": "Items", "page_url": "http://site/b"},
            ]
        elif not paginated or parse_qs(urlparse(url).query).get("p") == ["1"]:
            rows = [{"name": path[1:], "page_url": "http://site/product-" + path[1:]}]
        else:
            rows = []
        return json.dumps({"items": rows})

    def request(method, url, **kwargs):
        assert method == "GET"
        response = requests.Response()
        response.status_code, response.url = 200, url
        response._content = get(url).encode()
        return response

    runtime.session.http.request = request
    runtime.reader.trust_empty = True
    sql = "WITH ChosenNames AS (SELECT DISTINCT name FROM categories WHERE name='Items') SELECT name FROM products WHERE category IN (SELECT name FROM ChosenNames) ORDER BY name"
    result = runtime.execute(compile_agent_sql([sql], runtime.catalog))
    assert result.data.to_pylist() == [{"name": "a"}, {"name": "b"}]
    assert not any(e["phase"] == "read_adapter_failure" for e in runtime.context.trace)


def test_aliased_lookup_key_keeps_its_selected_row_url():
    from sqlact.sql.relational import replay_read

    cat = Catalog(
        {
            "schema": "CREATE TABLE categories(page_url VARCHAR PRIMARY KEY,name VARCHAR)",
            "tables": {
                "categories": {
                    "columns": ["page_url", "name"],
                    "start_url": "http://site/categories",
                },
            },
        }
    )
    conn = duckdb.connect()
    plan = plan_read(
        "categories",
        sqlglot.parse_one("SELECT name AS label FROM categories"),
        cat,
        conn,
    )
    relation = replay_read(
        conn,
        plan,
        TypedRelation(
            pa.table({"name": ["Shoes"], "page_url": ["http://site/women/shoes"]})
        ),
    )
    assert relation.data.to_pylist() == [{"label": "Shoes"}]
    session = EndpointSession("http://site", None)
    session.navigation_source = {
        "table": "categories",
        "column": "name",
        "url_column": "page_url",
    }
    session.navigation_inputs = relation.navigation
    session.navigation_resolver = lambda *_: ["http://site/men/shoes"]
    assert session.navigation_urls("Shoes") == ["http://site/women/shoes"]


# Arrow semantic evaluation and provider defaults


def test_arrow_is_shared_by_join_local_cte_and_null_logic():
    conn = duckdb.connect()
    backend = SemanticBackend(Oracle(), char_budget=1_000_000)
    register_semantic_functions(conn, backend)
    q = "WITH a AS (SELECT i,CAST(i AS VARCHAR) AS text FROM range(5000) t(i)) SELECT count(*) FROM a WHERE semantic_like(text,'1')"
    assert (
        conn.execute(q).fetchone()
        == conn.execute(q.replace("semantic_like", "contains")).fetchone()
    )
    assert backend.batches == [2048, 2048, 904]
    assert conn.execute(
        "SELECT semantic_like(NULL,'x'),NOT semantic_like(NULL,'x')"
    ).fetchone() == (None, None)
    before = len(backend.batches)
    conn.execute(q).fetchone()
    assert len(backend.batches) == before


def test_malformed_judge_is_an_error_not_false():
    backend = SemanticBackend(SimpleNamespace(generate=lambda **_: "{}"))
    with pytest.raises(SemanticError):
        backend.judge_many("semantic_like", [("a", "a"), ("b", "b")])


def test_a_text_over_the_limit_is_refused_before_any_model_call_and_shorter_ones_are_judged():
    calls = []

    class Judge:
        def generate(self, prompt=None, **_):
            calls.append(prompt)
            return '{"matching_ids": [0], "input_count": 1}'

    backend = SemanticBackend(Judge(), max_text_chars=1_000)
    assert backend.judge_many("semantic_like", [("x" * 1_000, "x")]) == [True]      # at the limit: judged
    assert len(calls) == 1
    with pytest.raises(SemanticError) as refused:
        backend.judge_many("satisfy", [("short", "x"), ("y" * 1_001, "x"), (None, "x")])
    message = str(refused.value)
    assert "1 of the 2 texts to judge is longer than 1,000 characters" in message and "the longest has 1,001" in message
    assert "Narrow the rows first" in message and len(calls) == 1                  # nothing was sent, nothing cut
    assert SemanticBackend(Judge()).max_text_chars == 200_000


def test_a_text_over_the_limit_fails_the_sql_with_the_reason():
    from sqlact.sql.contracts import LocalSQLError
    from sqlact.sql.relational import execute_relation

    conn = duckdb.connect()
    register_semantic_functions(conn, SemanticBackend(Oracle(), max_text_chars=50))
    with pytest.raises(LocalSQLError, match="longer than 50 characters"):
        execute_relation(conn, "SELECT semantic_like(repeat('a', 51), 'a')")
    assert execute_relation(conn, "SELECT semantic_like(repeat('a', 50), 'a') AS ok").data.to_pylist() == [{"ok": True}]


def test_arrow_handles_join_having_qualify_and_recursive_queries():
    conn = duckdb.connect()
    register_semantic_functions(conn, SemanticBackend(Oracle()))
    queries = [
        "SELECT a.s,b.k FROM (VALUES ('apple'),('pear')) a(s) JOIN (VALUES ('a'),('p')) b(k) ON semantic_like(a.s,b.k) ORDER BY a.s,b.k",
        "SELECT g FROM (VALUES ('a','x'),('b','x'),('z','y')) r(s,g) GROUP BY g HAVING semantic_like(max(s),'b')",
        "SELECT s,row_number() OVER(ORDER BY s) n FROM (VALUES ('abc'),('def')) r(s) QUALIFY semantic_like(s,'a')",
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<5) SELECT i FROM n WHERE semantic_like(CAST(i AS VARCHAR),'3')",
    ]
    for query in queries:
        assert (
            conn.execute(query).fetchall()
            == conn.execute(query.replace("semantic_like", "contains")).fetchall()
        )


def test_sparse_verdicts_are_complete_by_id_not_array_position():
    backend = SemanticBackend(
        SimpleNamespace(generate=lambda **_: '{"matching_ids": [1], "input_count": 3}')
    )
    assert backend.judge_many(
        "semantic_like", [("a", "x"), ("b", "x"), ("c", "x")]
    ) == [False, True, False]


@pytest.mark.parametrize(
    "response",
    [
        '{"matching_ids": [0,0], "input_count": 2}',
        '{"matching_ids": [2], "input_count": 2}',
        '{"matching_ids": [], "input_count": 0}',
        '{"matching_ids": [true], "input_count": 2}',
    ],
)
def test_invalid_semantic_id_protocol_fails_explicitly(response):
    backend = SemanticBackend(SimpleNamespace(generate=lambda **_: response))
    with pytest.raises(SemanticError):
        backend.judge_many("semantic_like", [("a", "x"), ("b", "x")])


def test_unconfigured_semantic_calls_leave_provider_defaults_untouched():
    from sqlact.llm import LLM
    from unittest.mock import patch
    from litellm.types.utils import ModelResponse

    captured = []

    def completion(**kwargs):
        captured.append(kwargs)
        rows = json.loads(kwargs["messages"][-1]["content"].split("\n")[-1])
        return ModelResponse(
            choices=[
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {"matching_ids": [], "input_count": len(rows)}
                        ),
                    },
                    "finish_reason": "stop",
                }
            ]
        )

    backend = SemanticBackend(LLM("deepseek/deepseek-v4-flash"))
    with patch("sqlact.llm.completion", completion):
        backend.judge_many("semantic_like", [("sample", "topic")])
    assert backend.char_budget == 32_000
    assert not {
        "temperature",
        "top_p",
        "thinking",
        "reasoning_effort",
        "extra_body",
        "max_tokens",
        "max_completion_tokens",
    } & set(captured[0])


# Native mutation preparation


@pytest.mark.parametrize(
    "sql,expected",
    [
        (
            "UPDATE items SET price=price+5,stock=stock-1 WHERE id IN (1,2)",
            [(1, 15, 7), (2, 25, 2)],
        ),
        ("UPDATE items SET price=stock,stock=price WHERE id=1", [(1, 8, 10)]),
    ],
)
def test_mutation_calculates_values_and_preserves_original_identity(sql, expected):
    cat = Catalog(config())
    conn = duckdb.connect()
    step = compile_agent_sql([sql], cat)[0].steps[-1]
    batch = prepare_mutation(
        step, conn, cat, lambda *_: TypedRelation(pa.Table.from_pylist(ROWS))
    )
    assert [
        (target["id"], value["price"], value["stock"])
        for target, value in batch.records()
    ] == expected
    assert conn.execute("SHOW TABLES").fetchall() == []


def test_insert_values_preserves_all_rows_nulls_and_expressions():
    cat = Catalog(config())
    conn = duckdb.connect()
    step = compile_agent_sql(
        ["INSERT INTO items(id,price) VALUES (1,2+3),(2,NULL)"], cat
    )[0].steps[-1]
    batch = prepare_mutation(step, conn, cat, lambda *_: None)
    assert list(batch.records()) == [
        ({}, {"id": 1, "price": 5}),
        ({}, {"id": 2, "price": None}),
    ]
    assert "stock" in batch.omitted_columns


def test_insert_select_uses_positions():
    cat = Catalog(config())
    conn = duckdb.connect()
    conn.execute("CREATE TABLE src(id INTEGER,price INTEGER)")
    conn.execute("INSERT INTO src VALUES(11,22)")
    node = sqlglot.parse_one(
        "INSERT INTO items(id,price) SELECT price,id FROM src", read="duckdb"
    )
    batch = prepare_mutation(
        SimpleNamespace(ast=node, table="items", op="insert"),
        conn,
        cat,
        lambda *_: None,
    )
    assert list(batch.records()) == [({}, {"id": 22, "price": 11})]


def test_delete_returns_original_target_rows():
    cat = Catalog(config())
    conn = duckdb.connect()
    step = compile_agent_sql(["DELETE FROM items WHERE status='inactive'"], cat)[
        0
    ].steps[-1]
    batch = prepare_mutation(
        step, conn, cat, lambda *_: TypedRelation(pa.Table.from_pylist(ROWS))
    )
    assert [(target["id"], values) for target, values in batch.records()] == [(3, {})]


def test_mutation_keeps_old_identity_when_key_is_updated():
    cat = Catalog(config())
    conn = duckdb.connect()
    step = compile_agent_sql(["UPDATE items SET id=11 WHERE id=1"], cat)[0].steps[-1]
    batch = prepare_mutation(
        step, conn, cat, lambda *_: TypedRelation(pa.Table.from_pylist(ROWS))
    )
    assert [(target["id"], values["id"]) for target, values in batch.records()] == [
        (1, 11)
    ]


def test_insert_defaults_are_omitted_while_explicit_null_is_preserved():
    cat = Catalog(config())
    conn = duckdb.connect()
    sql = "INSERT INTO items(id,price) VALUES (1,DEFAULT),(2,NULL)"
    step = compile_agent_sql([sql], cat)[0].steps[-1]
    result = prepare_mutation(step, conn, cat, lambda *_: None)
    assert list(result.records()) == [({}, {"id": 1}), ({}, {"id": 2, "price": None})]


def test_default_values_prepares_one_action_with_no_invented_values():
    cat = Catalog(config())
    conn = duckdb.connect()
    step = compile_agent_sql(["INSERT INTO items DEFAULT VALUES"], cat)[0].steps[-1]
    result = prepare_mutation(step, conn, cat, lambda *_: None)
    assert list(result.records()) == [({}, {})]


# Runtime execution guards


def test_read_only_runtime_rejects_mutations_before_any_action():
    from sqlact.sql.runtime import Runtime
    from sqlact.sql.contracts import ExecutionContext
    from unittest.mock import patch

    cat = Catalog(config())
    runtime = Runtime(
        cat,
        duckdb.connect(),
        SimpleNamespace(config={}),
        ExecutionContext(read_only=True),
    )
    plans = compile_agent_sql(["DELETE FROM items WHERE id=1"], cat)
    with patch("sqlact.sql.runtime.execute_mutation") as actions:
        with pytest.raises(ExecutionError, match="read-only"):
            runtime.execute(plans)
    actions.assert_not_called()
