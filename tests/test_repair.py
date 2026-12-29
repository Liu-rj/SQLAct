"""Planner repair after an empty selection: triggers, evidence and the repair turn."""

from types import SimpleNamespace

import duckdb
import pyarrow as pa
import pytest

from sqlact.agent import Agent
from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext, TypedRelation
from sqlact.sql.repair import RepairableEmpty, is_near, near_misses
from sqlact.sql.runtime import Runtime

CATALOG = Catalog(load_exploration_config("table_specs/shopping_config.json"))


@pytest.mark.parametrize(
    "literal,value,near",
    [
        ("00178", "000000178", True),
        ("Kitchen", "Home & Kitchen", True),
        ("Home Audio Speaker", "Speakers", True),
        ("complete", "Complete", True),
        ("Processing", "Pending", False),
        ("Processing", "Complete", False),
    ],
)
def test_near_identical_values_fold_case_punctuation_zeros_and_plurals(literal, value, near):
    assert is_near(literal, value) is near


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


def test_exact_literal_present_is_not_a_near_miss():
    import sqlglot

    ast = sqlglot.parse_one(
        "SELECT page_url FROM orders WHERE status = 'Canceled' AND order_number = '000000170'",
        read="duckdb",
    )
    inputs = {"orders": orders("000000170", "000000171", statuses=["Canceled", "Complete"])}
    assert near_misses(ast, inputs, duckdb.connect()) == []


def runtime_with_read(candidates):
    runtime = Runtime(CATALOG, duckdb.connect(), SimpleNamespace(config={}), ExecutionContext())

    def read(table, ast):
        runtime._last_candidates = candidates
        return TypedRelation(candidates.data.slice(0, 0))

    runtime.read = read
    return runtime


def test_padded_identifier_mismatch_triggers_repair_with_real_values():
    runtime = runtime_with_read(orders("000000178", "000000179"))
    plans = compile_agent_sql(
        [
            "WITH selected_order AS (SELECT page_url FROM orders WHERE order_number = '00178') "
            "SELECT page_url FROM selected_order"
        ],
        CATALOG,
    )
    with pytest.raises(RepairableEmpty) as failure:
        runtime.execute(plans)
    assert failure.value.kind == "literal"
    assert "'000000178'" in str(failure.value)
    evidence = failure.value.evidence
    assert "selected_order (web read of orders): 2 input rows -> 0 rows" in evidence
    assert "closest order_number values: '000000178'" in evidence


def test_confirmed_empty_selection_runs_the_plan_to_completion():
    runtime = runtime_with_read(orders("000000178", "000000179"))
    runtime.repair_near_misses = False
    plans = compile_agent_sql(
        [
            "WITH selected_order AS (SELECT page_url FROM orders WHERE order_number = '00178') "
            "SELECT COUNT(*) AS n FROM selected_order"
        ],
        CATALOG,
    )
    assert runtime.execute(plans).data.to_pylist() == [{"n": 0}]


def test_unrelated_empty_result_is_left_to_the_answer_after_the_repair_round():
    # Before it, the empty step asks the planner once (tests/test_empty_and_refused_repair.py).
    runtime = runtime_with_read(orders("000000178", statuses=["Complete"]))
    runtime.repair_empty = False
    plans = compile_agent_sql(
        ["SELECT page_url FROM orders WHERE status = 'Processing'"], CATALOG
    )
    assert runtime.execute(plans).data.num_rows == 0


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
    agent.catalog = CATALOG
    agent.context = ExecutionContext()
    agent.context.mutation_receipts.extend(receipts)
    agent.stage_llms = {"repair": planner}
    agent.llm = planner
    agent._planning_history = [("user", "task"), ("assistant", "```sql\nSELECT 1\n```")]
    return agent


FAILURE = RepairableEmpty("literal", "empty", "Trigger: order_number = '00178' matched nothing")


def categories(*rows):
    return TypedRelation(
        pa.table(
            {
                "page_url": [f"http://shop/c/{i}" for i in range(len(rows))],
                "name": [r[0] for r in rows],
                "full_path": [r[1] for r in rows],
            }
        )
    )


def test_case_folded_literal_near_miss_shows_disambiguating_context():
    import sqlglot

    from sqlact.sql.repair import step_evidence

    ast = sqlglot.parse_one(
        "SELECT name FROM categories WHERE lower(name) = lower('PS4 Accessories')", read="duckdb"
    )
    inputs = {
        "categories": categories(
            ("Accessories", "Video Games > PlayStation 4 > Accessories"),
            ("Accessories", "Video Games > Xbox One > Accessories"),
            ("Bedding", "Home & Kitchen > Bedding"),
        )
    }
    misses = near_misses(ast, inputs, duckdb.connect())
    assert misses and misses[0]["near"] == ["Accessories"]
    step = SimpleNamespace(ast=ast, sql=ast.sql(), name="target_category")
    assert "PlayStation 4" in "\n".join(step_evidence(step, inputs, duckdb.connect()))
    folded = sqlglot.parse_one("SELECT name FROM categories WHERE lower(name) = 'bedding'", read="duckdb")
    assert near_misses(folded, inputs, duckdb.connect()) == []


def test_evidence_names_the_condition_that_removes_every_row_with_real_values():
    """No canceled order falls in the requested month; the status literal is fine."""
    import datetime

    import sqlglot
    from sqlact.sql.repair import step_evidence

    dates = [datetime.datetime(2022, 8, 12), datetime.datetime(2022, 10, 18),
             datetime.datetime(2022, 9, 5), datetime.datetime(2023, 2, 11), datetime.datetime(2022, 3, 2)]
    relation = TypedRelation(pa.table({
        "order_number": ["172", "177", "180", "158", "160"],
        "status": ["Canceled", "Canceled", "Complete", "Canceled", "Canceled"],
        "date": pa.array(dates, pa.timestamp("us")),
    }))
    ast = sqlglot.parse_one(  # dates far from the bound must not come first
        "SELECT order_number FROM orders AS o WHERE o.status = 'Canceled' "
        "AND o.date >= CAST('2022-09-01' AS DATE) AND o.date < CAST('2022-10-01' AS DATE)",
        read="duckdb",
    )
    lines = step_evidence(SimpleNamespace(ast=ast), {"orders": relation}, duckdb.connect())
    text = "\n".join(lines)
    assert "o.status = 'Canceled': 4 rows alone" in text
    assert "matched none" not in text  # the status literal matches rows by itself
    lower = next(line for line in lines if ">= CAST('2022-09-01'" in line)
    assert "all 2 row(s) meeting every other condition fail it" in lower
    assert lower.split("nearest to it: ")[1].startswith("2022-08-12")
    upper = next(line for line in lines if "< CAST('2022-10-01'" in line)
    assert "2022-10-18" in upper.split("nearest to it: ")[1].split(",")[0]


def test_exclusions_are_no_near_miss_literals():
    import duckdb
    import sqlglot

    from sqlact.sql.repair import text_predicates

    ast = sqlglot.parse_one(
        "SELECT * FROM t WHERE name NOT ILIKE '%note%' AND status NOT IN ('Canceled') "
        "AND NOT (kind = 'x') AND category = 'Shoes'", read="duckdb")
    assert [p["column"] for p in text_predicates(ast, duckdb.connect())] == ["category"]


def test_local_sql_failures_are_marked_for_repair():
    import duckdb

    from sqlact.sql.contracts import ExecutionError, LocalSQLError
    from sqlact.sql.relational import execute_relation

    with pytest.raises(LocalSQLError) as raised:
        execute_relation(duckdb.connect(), "SELECT printf('%.1f', 12::INTEGER)")
    assert isinstance(raised.value, ExecutionError)
