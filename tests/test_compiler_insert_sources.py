"""INSERT acquisition uses the same scope and entry checks as Web SELECT."""

from types import SimpleNamespace

import duckdb
import pyarrow as pa
import pytest

from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import CompileError, compile_agent_sql
from sqlact.sql.contracts import ExecutionContext, TypedRelation
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from sqlact.sql.runtime import Runtime
from sqlact.sql.contracts import ExecutionResult


def test_outer_limit_crosses_only_plain_single_use_ctes(catalog, monkeypatch):
    sql = (
        "WITH Pick AS (SELECT page_url,price FROM inventory WHERE page_url IN ('/a','/b')), "
        "Projected AS (SELECT page_url,price AS amount FROM Pick) "
        "INSERT INTO requests(page_url,amount) SELECT page_url,amount FROM Projected LIMIT 1 OFFSET 1"
    )
    plan = compile_agent_sql([sql], catalog)[0]
    assert [s.ast.args["limit"].expression.this for s in plan.steps[:2]] == ["2", "2"]
    reads, rows = prepared_rows(sql, catalog, monkeypatch)
    assert reads[0].limit == 2
    assert rows == [({}, {"page_url": "/b", "amount": 30})]


@pytest.mark.parametrize(
    "consumer",
    [
        "SELECT page_url,price FROM Pick WHERE price > 10 LIMIT 1",
        "SELECT page_url,price FROM Pick ORDER BY price DESC LIMIT 1",
        "SELECT DISTINCT page_url,price FROM Pick LIMIT 1",
        "SELECT MIN(page_url),MAX(price) FROM Pick LIMIT 1",
        "SELECT a.page_url,a.price FROM Pick a JOIN Pick b ON a.page_url=b.page_url LIMIT 1",
    ],
)
def test_outer_limit_does_not_truncate_filtered_sorted_global_or_shared_inputs(
    catalog, consumer
):
    sql = (
        "WITH Pick AS (SELECT page_url,price FROM inventory WHERE page_url IN ('/a','/b')) "
        + consumer
    )
    assert compile_agent_sql([sql], catalog)[0].steps[0].ast.args.get("limit") is None


def test_a_second_consumer_keeps_the_original_cte_complete(catalog):
    sql = (
        "WITH Pick AS (SELECT page_url,price FROM inventory WHERE page_url IN ('/a','/b')), "
        "One AS (SELECT page_url FROM Pick LIMIT 1) SELECT COUNT(*) FROM Pick"
    )
    assert compile_agent_sql([sql], catalog)[0].steps[0].ast.args.get("limit") is None


def test_star_replace_cannot_hide_a_row_expansion_from_limit_propagation():
    catalog = Catalog(
        {
            "schema": "CREATE TABLE items(id INTEGER);",
            "tables": {"items": {"endpoint_read": {}, "start_url": "http://site/items"}},
        }
    )
    sql = (
        "WITH Pick AS (SELECT id FROM items) "
        "SELECT * REPLACE (UNNEST(CASE WHEN id=1 THEN [] ELSE [id] END) AS id) "
        "FROM Pick LIMIT 1"
    )
    conn = duckdb.connect()
    conn.execute("CREATE TABLE items AS SELECT * FROM (VALUES (1),(2)) t(id)")
    expected = conn.execute(sql).fetchall()
    plan = compile_agent_sql([sql], catalog)[0]
    for step in plan.steps[:-1]:
        conn.register(step.name, conn.execute(step.sql).fetch_arrow_table())
    assert conn.execute(plan.steps[-1].sql).fetchall() == expected == [(2,)]
    conn.close()


@pytest.fixture
def catalog():
    return Catalog(
        {
            "schema": """
            CREATE TABLE inventory(page_url TEXT PRIMARY KEY, price INTEGER);
            CREATE TABLE requests(page_url TEXT, amount INTEGER);
        """,
            "tables": {
                "inventory": {
                    "start_url": "{page_url}",
                    "endpoint_read": {},
                    "entry_keys": ["page_url"],
                    "navigation_keys": [],
                },
                "requests": {"start_url": "http://site/requests", "insert": {}},
            },
        }
    )


def prepared_rows(sql, catalog, monkeypatch):
    plans = compile_agent_sql([sql], catalog)
    conn = duckdb.connect()
    runtime = Runtime(catalog, conn, SimpleNamespace(config={}), ExecutionContext())
    reads, records = [], []

    def read(table, ast):
        plan = plan_read(table, ast, catalog, conn)
        reads.append(plan)
        candidates = TypedRelation(
            pa.table(
                {
                    "page_url": ["/a", "/b", "/unselected"],
                    "price": [10, 30, 100],
                }
            )
        )
        return replay_read(conn, plan, candidates)

    def capture(batch, *args):
        records.extend(batch.records())
        return ExecutionResult.from_receipts(
            [{"status": "confirmed", "operation": "INSERT"}]
        )

    runtime.read = read
    monkeypatch.setattr("sqlact.sql.runtime.execute_mutation", capture)
    try:
        runtime.execute(plans)
    finally:
        conn.close()
    return reads, records


PICKS = """Picks AS (
    SELECT page_url, price FROM inventory WHERE page_url IN ('/a', '/b')
)"""
VALUES = "Adjusted AS (SELECT page_url, price + 5 AS amount FROM Picks)"
SELECT = "SELECT page_url, amount FROM Adjusted ORDER BY amount DESC LIMIT 1"


@pytest.mark.parametrize(
    "sql",
    [
        f"WITH {PICKS}, {VALUES} INSERT INTO requests(page_url,amount) {SELECT}",
        f"INSERT INTO requests(page_url,amount) WITH {PICKS}, {VALUES} {SELECT}",
        f"WITH {PICKS} INSERT INTO requests(page_url,amount) WITH {VALUES} {SELECT}",
    ],
)
def test_both_with_placements_acquire_filter_and_compute_identical_values(
    sql, catalog, monkeypatch
):
    reads, rows = prepared_rows(sql, catalog, monkeypatch)
    assert len(reads) == 1
    assert "price" in reads[0].required_columns
    assert rows == [({}, {"page_url": "/b", "amount": 35})]


def test_source_with_can_read_keys_materialized_by_outer_with(catalog, monkeypatch):
    sql = """
        WITH Keys AS (SELECT '/b' AS url)
        INSERT INTO requests(page_url,amount)
        WITH Pick AS (
            SELECT page_url, price FROM inventory
            WHERE page_url IN (SELECT url FROM Keys)
        ) SELECT page_url, price FROM Pick
    """
    _, rows = prepared_rows(sql, catalog, monkeypatch)
    assert rows == [({}, {"page_url": "/b", "amount": 30})]


def test_direct_insert_read_validates_without_changing_expression_or_column_order(
    catalog, monkeypatch
):
    _, rows = prepared_rows(
        "INSERT INTO requests(amount,page_url) "
        "SELECT price * 2, page_url FROM inventory WHERE page_url='/a'",
        catalog,
        monkeypatch,
    )
    assert rows == [({}, {"amount": 20, "page_url": "/a"})]


def test_source_recursive_cte_keeps_its_aliases_and_recursion(catalog, monkeypatch):
    reads, rows = prepared_rows(
        "INSERT INTO requests(amount) WITH RECURSIVE Numbers(n) AS "
        "(SELECT 1 UNION ALL SELECT n+1 FROM Numbers WHERE n<3) SELECT n FROM Numbers",
        catalog,
        monkeypatch,
    )
    assert reads == []
    assert rows == [({}, {"amount": n}) for n in [1, 2, 3]]


@pytest.mark.parametrize(
    ("sql", "error"),
    [
        ("INSERT INTO requests SELECT page_url,price FROM inventory", "entry keys"),
        (
            "INSERT INTO requests WITH Pick AS (SELECT page_url,price FROM inventory) SELECT * FROM Pick",
            "entry keys",
        ),
        (
            "INSERT INTO requests SELECT page_url,price FROM (SELECT page_url,price FROM inventory WHERE page_url='/a') q",
            "one direct Web table",
        ),
        (
            "WITH Key AS (SELECT '/a' AS url) INSERT INTO requests SELECT i.page_url,i.price FROM inventory i JOIN Key k ON i.page_url=k.url",
            "joins belong",
        ),
        (
            "INSERT INTO requests VALUES ('/a', (SELECT price FROM inventory WHERE page_url='/a'))",
            "Web reads in INSERT VALUES",
        ),
        (
            "INSERT INTO requests SELECT page_url,price FROM inventory WHERE page_url='/a' UNION ALL SELECT page_url,price FROM inventory WHERE page_url='/b'",
            "materialize each Web source",
        ),
        (
            "INSERT INTO requests SELECT page_url,amount FROM requests",
            "is not readable",
        ),
    ],
)
def test_unsupported_source_is_rejected_during_compilation(sql, error, catalog):
    with pytest.raises(CompileError, match=error):
        compile_agent_sql([sql], catalog)


def test_shadowed_ctes_are_not_silently_flattened(catalog):
    sql = """
        WITH Pick AS (SELECT 1 AS amount)
        INSERT INTO requests(amount)
        WITH Pick AS (SELECT 2 AS amount) SELECT amount FROM Pick
    """
    with pytest.raises(CompileError, match="shadows an outer CTE"):
        compile_agent_sql([sql], catalog)


@pytest.mark.parametrize("position", ["outer", "source"])
def test_source_contract_is_checked_through_cte_in_either_position(catalog, position):
    catalog.tables["requests"]["insert"].update({"from": "inventory"})
    prefix = "WITH Pick AS (SELECT price FROM inventory WHERE page_url='/a')"
    write = "INSERT INTO requests"
    sql = (
        f"{prefix} {write} SELECT price FROM Pick"
        if position == "outer"
        else f"{write} {prefix} SELECT price FROM Pick"
    )
    assert compile_agent_sql([sql], catalog)[0].steps[-1].route == "web_insert"
    with pytest.raises(CompileError, match="FROM inventory"):
        compile_agent_sql(
            [
                sql.replace(
                    "SELECT price FROM inventory WHERE page_url='/a'",
                    "SELECT 1 AS price",
                )
            ],
            catalog,
        )


@pytest.mark.parametrize(
    "sql,ok",
    [
        ("SELECT name FROM products WHERE category = 'Shoes'", False),
        ("SELECT name FROM products WHERE category IN ('Shoes', 'Boots')", False),
        ("SELECT name FROM products WHERE category ILIKE '%shoe%'", False),
        ("SELECT name FROM products WHERE semantic_like(category, 'shoes')", False),
        ("WITH c AS (SELECT name FROM categories WHERE semantic_like(name, 'shoes')) "
         "SELECT p.name FROM products p WHERE p.category IN (SELECT name FROM c)", True),
        ("WITH c AS (SELECT name FROM categories WHERE name = 'Shoes'), d AS (SELECT name FROM c) "
         "SELECT name FROM products WHERE category = (SELECT name FROM d LIMIT 1) AND price < 20", True),
        ("WITH o AS (SELECT status FROM orders) "
         "SELECT name FROM products WHERE category IN (SELECT status FROM o)", False),
        ("SELECT name FROM products WHERE name = 'Sony WH-1000XM4'", True),
    ],
)
def test_column_from_requires_values_read_from_the_source_table(sql, ok):
    from sqlact.sql.config_loader import load_exploration_config

    catalog = Catalog(load_exploration_config("table_specs/shopping_config.json"))
    if ok:
        compile_agent_sql([sql], catalog)
    else:
        with pytest.raises(CompileError, match="takes its values from categories.name"):
            compile_agent_sql([sql], catalog)
