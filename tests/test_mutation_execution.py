"""Prepared mutations, grouping and receipts at the website action boundary."""

from types import SimpleNamespace
import duckdb
import pyarrow as pa
import pytest
from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.contracts import ExecutionError, MutationBatch, ExecutionContext, TypedRelation
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.mutation import (
    prepare_mutation,
    execute_mutation as execute_mutation_result,
)
from sqlact.sql.contracts import ExecutionResult


def execute_mutation(*args, **kwargs):
    return execute_mutation_result(*args, **kwargs).relation.data.to_pylist()


def test_shopping_user_updates_read_real_profile_and_keep_where_and_old_values():
    from sqlact.sql.config_loader import load_exploration_config
    from sqlact.sql.endpoint_executor import parse_rows
    from sqlact.sql.read_planner import plan_read
    from sqlact.sql.relational import replay_read, typed_candidates

    catalog = Catalog(load_exploration_config("table_specs/shopping_config.json"))
    html = """<div class="block-dashboard-info"><div class="box-information">
      <div class="box-content"><p>Pat Example<br/>pat@example.test<br/></p></div>
      </div></div><div class="box-shipping-address"><address>Old shipping</address></div>
      <div class="box-billing-address"><address>Old billing</address></div>"""
    rows = parse_rows(html, catalog.tables["users"]["endpoint_read"])
    assert rows == [
        {
            "name": "Pat Example",
            "shipping_address": "Old shipping",
            "billing_address": "Old billing",
        }
    ]
    conn = duckdb.connect()

    def read_profile(table, query):
        plan = plan_read(table, query, catalog, conn)
        candidates = typed_candidates(conn, rows, table, catalog, plan.required_columns)
        return replay_read(conn, plan, candidates)

    for name, expected in [("Pat Example", 1), ("Someone Else", 0)]:
        sql = f"UPDATE users SET billing_address = shipping_address WHERE name='{name}'"
        step = compile_agent_sql([sql], catalog)[0].steps[-1]
        batch = prepare_mutation(step, conn, catalog, read_profile)
        records = list(batch.records())
        assert len(records) == expected
        if expected:
            target, values = records[0]
            assert target["name"] == "Pat Example"
            assert values == {"billing_address": "Old shipping"}
    conn.close()


def config():
    return {
        "schema": "CREATE TABLE items(id INTEGER PRIMARY KEY,price INTEGER,stock INTEGER,page_url VARCHAR)",
        "tables": {
            "items": {
                "columns": ["id", "price", "stock", "page_url"],
                "start_url": "http://site/items",
                "endpoint_read": {},
                "insert": {"start_url": "{page_url}"},
                "update": {"start_url": "{page_url}"},
                "delete": {"start_url": "{page_url}"},
            }
        },
    }


def batch():
    return MutationBatch(
        "UPDATE",
        "items",
        pa.table(
            {
                "old_id": [1, 2],
                "old_url": ["http://site/1", "http://site/2"],
                "new_price": [15, 25],
                "new_stock": [7, 2],
            }
        ),
        target_columns={"id": "old_id", "page_url": "old_url"},
        value_columns={"price": "new_price", "stock": "new_stock"},
    )


def test_empty_prepared_selection_does_not_write():
    b = batch()
    b.rows = b.rows.slice(0, 0)
    assert execute_mutation(b, Catalog(config()), EndpointSession("http://site", None), None) == []


def test_update_scalar_subquery_is_evaluated_before_action():
    cfg = config()
    cat = Catalog(cfg)
    conn = duckdb.connect()
    conn.execute("CREATE TABLE computed AS SELECT 99 AS price")
    import sqlglot

    node = sqlglot.parse_one(
        "UPDATE items SET price=(SELECT price FROM computed) WHERE id=1", read="duckdb"
    )
    prepared = prepare_mutation(
        SimpleNamespace(ast=node, op="update", table="items"),
        conn,
        cat,
        lambda *_: TypedRelation(
            pa.table(
                {"id": [1], "price": [10], "stock": [4], "page_url": ["http://site/1"]}
            )
        ),
    )
    assert list(prepared.records())[0][1] == {"price": 99}


@pytest.mark.parametrize(
    "sql,old_value_read",
    [
        # stock inside the subquery is computed's own column, not the target's.
        ("UPDATE items SET price=(SELECT stock FROM computed) WHERE id=1", False),
        ("UPDATE items SET price=1 WHERE page_url IN (SELECT page_url FROM computed WHERE stock > 0)", False),
        # computed has no stock column: SQL binds it to the target row (correlated).
        ("UPDATE items SET price=(SELECT max(amount) FROM extra WHERE amount < stock) WHERE id=1", True),
        ("UPDATE items SET price=(SELECT stock FROM computed) + stock WHERE id=1", True),
    ],
)
def test_update_reads_old_values_only_for_target_columns_not_subquery_columns(sql, old_value_read):
    cat = Catalog(config())
    conn = duckdb.connect()
    conn.execute("CREATE TABLE computed AS SELECT 7 AS stock, 'http://site/1' AS page_url")
    conn.execute("CREATE TABLE extra AS SELECT 3 AS amount")
    import sqlglot

    queries = []

    def read(table, query):
        queries.append(query)
        return TypedRelation(
            pa.table({"id": [1], "price": [10], "stock": [4], "page_url": ["http://site/1"]})
        )

    node = sqlglot.parse_one(sql, read="duckdb")
    prepare_mutation(SimpleNamespace(ast=node, op="update", table="items"), conn, cat, read)
    selected = {column.name for column in queries[0].expressions}
    assert ("stock" in selected) is old_value_read


def test_mutation_invalidates_read_cache_and_navigation(monkeypatch):
    session = EndpointSession("http://site", None)
    session._page_cache["http://site/items"] = "old"
    session.last_listing = ("http://site/items", 1)
    cfg = config()
    cfg["tables"]["items"]["update"]["script"] = "items.update"
    confirmed = [{"status": "confirmed", "target_index": i} for i in (0, 1)]
    monkeypatch.setattr("sqlact.sql.table_scripts.run_write_script", lambda *a, **k: (confirmed, [], [], None))
    execute_mutation(batch(), Catalog(cfg), session, None, ExecutionContext())
    assert session._page_cache == {} and session.last_listing is None


def relative_batch(first):
    b = batch()
    b.rows = b.rows.set_column(b.rows.schema.get_field_index("old_url"), "old_url", pa.array([first, "http://site/2"]))
    return b


def test_a_write_takes_a_page_address_without_the_site_part(monkeypatch):
    cfg = config()
    cfg["tables"]["items"]["update"]["script"] = "items.update"
    seen = []

    def run(batch, spec, session, context, base_url, catalog, env=None):
        seen.append(base_url)
        return [{"status": "confirmed", "target_index": i} for i in (0, 1)], [], [], None

    monkeypatch.setattr("sqlact.sql.table_scripts.run_write_script", run)
    execute_mutation(relative_batch("/1"), Catalog(cfg), EndpointSession("http://site", None), None, ExecutionContext())
    assert seen == ["http://site/1"]


def test_a_write_whose_page_address_is_no_address_is_refused_before_anything_is_sent(monkeypatch):
    cfg = config()
    cfg["tables"]["items"]["update"]["script"] = "items.update"
    monkeypatch.setattr("sqlact.sql.table_scripts.run_write_script", lambda *a, **k: pytest.fail("the script ran"))
    with pytest.raises(ExecutionError, match="needs the page's full address on this website.*'items/1'"):
        execute_mutation(relative_batch("items/1"), Catalog(cfg), EndpointSession("http://site", None), None, ExecutionContext())


def test_a_write_without_a_script_is_refused():
    with pytest.raises(ExecutionError, match="has no write script"):
        execute_mutation(batch(), Catalog(config()), EndpointSession("http://site", None), None, ExecutionContext())


@pytest.mark.parametrize(
    "sql,expected",
    [
        ("INSERT INTO ITEMS(ID,PRICE) VALUES (1,5)", [({}, {"id": 1, "price": 5})]),
        (
            "UPDATE ITEMS SET PRICE=PRICE+5 WHERE ID=1",
            [({"id": 1, "price": 10, "page_url": "http://site/1"}, {"price": 15})],
        ),
    ],
)
def test_mutation_target_column_mapping_obeys_duckdb_case_insensitivity(sql, expected):
    cat = Catalog(config())
    step = compile_agent_sql([sql], cat)[0].steps[-1]
    conn = duckdb.connect()
    source = duckdb.connect()
    source.register(
        "items",
        pa.table(
            {
                "id": [1],
                "price": [10],
                "stock": [4],
                "page_url": ["http://site/1"],
            }
        ),
    )

    def read(table, query):
        return TypedRelation(
            source.execute(query.sql(dialect="duckdb")).fetch_arrow_table()
        )

    prepared = prepare_mutation(step, conn, cat, read)
    assert list(prepared.records()) == expected


def test_insert_select_with_identical_constants_maps_columns_by_position():
    """Two equal unaliased constants share an output name."""
    cat = Catalog(config())
    sql = "INSERT INTO ITEMS(ID, PRICE, STOCK) SELECT id, 7, 7 FROM items WHERE id = 1"
    step = compile_agent_sql([sql], cat)[0].steps[-1]
    conn, source = duckdb.connect(), duckdb.connect()
    source.register(
        "items", pa.table({"id": [1], "price": [10], "stock": [4], "page_url": ["http://site/1"]})
    )

    def read(table, query):
        return TypedRelation(source.execute(query.sql(dialect="duckdb")).fetch_arrow_table())

    prepared = prepare_mutation(step, conn, cat, read)
    assert list(prepared.records()) == [({}, {"id": 1, "price": 7, "stock": 7})]
