"""One planner repair turn after an empty step or a write the website refused (nothing changed)."""

from types import SimpleNamespace

import duckdb
import pyarrow as pa
import pytest

from sqlact.agent import Agent
from sqlact.prompt import PROMPTS
from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext, ExecutionIncomplete, ExecutionResult, TypedRelation
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from sqlact.sql.repair import RepairableEmpty
from sqlact.sql.runtime import Runtime

SHOP = Catalog(load_exploration_config("table_specs/shopping_config.json"))

WRITES = Catalog(
    {
        "schema": """
            CREATE TABLE files(page_url TEXT PRIMARY KEY, path TEXT, content TEXT);
            CREATE TABLE new_files(page_url TEXT, path TEXT, content TEXT);
        """,
        "tables": {
            "files": {"start_url": "{page_url}", "endpoint_read": {}, "update": {}, "entry_keys": ["page_url"],
                      "navigation_keys": []},
            "new_files": {"start_url": "http://site/new", "insert": {}},
        },
    }
)


def orders(*numbers, statuses=None):
    return TypedRelation(
        pa.table(
            {
                "page_url": [f"http://shop/order/{n}" for n in numbers],
                "order_number": list(numbers),
                "status": statuses or ["Complete"] * len(numbers),
            }
        )
    )


def shop_runtime(candidates):
    runtime = Runtime(SHOP, duckdb.connect(), SimpleNamespace(config={}), ExecutionContext())

    def read(table, ast):
        runtime._last_candidates = candidates
        return TypedRelation(candidates.data.slice(0, 0))

    runtime.read = read
    return runtime


EMPTY_SQL = "SELECT page_url FROM orders WHERE status = 'Processing'"


def test_an_empty_step_without_a_near_miss_asks_for_one_repair():
    runtime = shop_runtime(orders("000000178", statuses=["Complete"]))
    with pytest.raises(RepairableEmpty) as failure:
        runtime.execute(compile_agent_sql([EMPTY_SQL], SHOP))
    assert failure.value.kind == "empty_step"
    assert "returned no rows" in failure.value.evidence
    assert "1 input rows -> 0 rows" in failure.value.evidence


def test_after_the_repair_round_an_empty_step_is_the_websites_answer():
    runtime = shop_runtime(orders("000000178", statuses=["Complete"]))
    runtime.repair_empty = False
    assert runtime.execute(compile_agent_sql([EMPTY_SQL], SHOP)).data.num_rows == 0


def test_a_near_miss_still_takes_precedence_over_the_empty_step_trigger():
    runtime = shop_runtime(orders("000000178", "000000179"))
    with pytest.raises(RepairableEmpty) as failure:
        runtime.execute(compile_agent_sql(["SELECT page_url FROM orders WHERE order_number = '00178'"], SHOP))
    assert failure.value.kind == "literal"


def write_runtime(monkeypatch, statuses, prior=()):
    conn = duckdb.connect()
    context = ExecutionContext()
    context.mutation_receipts.extend(prior)
    runtime = Runtime(WRITES, conn, SimpleNamespace(config={}), context)

    def read(table, ast):
        plan = plan_read(table, ast, WRITES, conn)
        candidates = TypedRelation(pa.table({"page_url": ["/a"], "path": [".gitignore"], "content": ["x"]}))
        return replay_read(conn, plan, candidates)

    def mutate(batch, catalog, session, env, ctx, *args):
        receipts = [
            {"status": s, "operation": "INSERT", "target_index": i, "evidence": "A file with this name already exists"}
            for i, s in enumerate(statuses)
        ]
        ctx.mutation_receipts.extend(receipts)   # as the endpoint agent records them
        return ExecutionResult.from_receipts(receipts)

    runtime.read = read
    monkeypatch.setattr("sqlact.sql.runtime.execute_mutation", mutate)
    return runtime


INSERT_SQL = "INSERT INTO new_files(page_url, path, content) VALUES ('/a', '.gitignore', 'node_modules/')"


def test_a_write_the_website_refused_asks_for_one_repair_with_its_reason(monkeypatch):
    runtime = write_runtime(monkeypatch, ["rejected"])
    with pytest.raises(RepairableEmpty) as failure:
        runtime.execute(compile_agent_sql([INSERT_SQL], WRITES))
    assert failure.value.kind == "refused_write"
    assert "A file with this name already exists" in failure.value.evidence


@pytest.mark.parametrize(
    "statuses,prior",
    [
        (["unknown"], ()),                           # the write may have happened
        (["confirmed", "rejected"], ()),             # part of it was written
        (["rejected"], ({"status": "confirmed"},)),  # an earlier write changed the website
    ],
)
def test_a_write_that_may_have_changed_the_website_is_not_repaired(monkeypatch, statuses, prior):
    runtime = write_runtime(monkeypatch, statuses, prior)
    with pytest.raises(ExecutionIncomplete) as failure:
        runtime.execute(compile_agent_sql([INSERT_SQL], WRITES))
    assert not isinstance(failure.value, RepairableEmpty)


def test_a_refused_write_after_the_repair_round_is_reported_as_is(monkeypatch):
    runtime = write_runtime(monkeypatch, ["rejected"])
    runtime.repair_empty = False
    with pytest.raises(ExecutionIncomplete) as failure:
        runtime.execute(compile_agent_sql([INSERT_SQL], WRITES))
    assert not isinstance(failure.value, RepairableEmpty)


class Planner:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt="", history_messages=None, **kwargs):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def repair_agent(planner, receipts=()):
    agent = Agent.__new__(Agent)
    agent.config = load_exploration_config("table_specs/shopping_config.json")
    agent.catalog = SHOP
    agent.context = ExecutionContext()
    agent.context.mutation_receipts.extend(receipts)
    agent.stage_llms = {"repair": planner}
    agent.llm = planner
    agent._planning_history = [("user", "task"), ("assistant", "```sql\nSELECT 1\n```")]
    return agent


EMPTY = RepairableEmpty("empty_step", "empty", "Trigger: step picked returned no rows")
REFUSED = RepairableEmpty("refused_write", "refused", "Trigger: the website refused write step w: already exists")


ORIGINAL = "SELECT page_url FROM orders WHERE status = 'Processing'"


def guarded_agent(planner, original=ORIGINAL, receipts=()):
    agent = repair_agent(planner, receipts)
    agent._executing_plans = compile_agent_sql([original], SHOP)
    return agent


@pytest.mark.parametrize(
    "where,triggers",
    [
        ("name = 'TV'", True),
        ("title IN ('a', 'b')", True),
        ("SEMANTIC_LIKE(name, 'privacy screen protector')", True),
        ("price BETWEEN 1 AND 2", False),
        ("SATISFY(detail, 'says it is versatile')", False),
        ("price IS NULL", False),
    ],
)
def test_only_an_empty_lookup_by_a_named_value_asks_for_a_repair(where, triggers):
    import sqlglot
    from sqlact.sql.repair import looks_up_named_value
    assert looks_up_named_value(sqlglot.parse_one(f"SELECT x FROM t WHERE {where}", read="duckdb")) is triggers


def test_an_empty_numeric_filter_is_left_to_the_answer():
    runtime = shop_runtime(orders("000000178", statuses=["Complete"]))
    sql = "SELECT page_url FROM orders WHERE order_number > '000000200' AND page_url IS NULL"
    assert runtime.execute(compile_agent_sql([sql], SHOP)).data.num_rows == 0
