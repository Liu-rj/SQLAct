"""The rewrite stage's meaning check: changes it must flag, restructurings it must accept."""

import pytest

from sqlact.agent import Agent
from sqlact.sql.rewrite_guard import rewrite_meaning_changes

SCHEMA = {
    "products": {c: "VARCHAR" for c in ("SKU", "name", "price", "stars", "category", "page_url")},
    "orders": {c: "VARCHAR" for c in ("order_number", "date", "status", "order_product_page_url")},
    "categories": {c: "VARCHAR" for c in ("name", "full_path", "page_url", "depth")},
}


def flags(draft, rewrite):
    return rewrite_meaning_changes([draft], [rewrite], SCHEMA)


@pytest.mark.parametrize(
    "draft, rewrite, needle",
    [
        # A dropped filter (the canceled orders were then counted).
        ("SELECT o.date FROM orders o WHERE o.date >= TIMESTAMP '2022-07-01' AND o.status <> 'Canceled'",
         "WITH e AS (SELECT date FROM orders WHERE date >= TIMESTAMP '2022-07-01 00:00:00') SELECT date FROM e",
         "'Canceled'"),
        # A navigation answer that dropped the price condition.
        ("SELECT p.page_url FROM products p WHERE p.category = 'Shoes' AND p.price < 25",
         "SELECT page_url FROM categories WHERE name = 'Shoes'", "'25'"),
        # An exact name widened by an OR with a semantic match.
        ("SELECT page_url FROM categories WHERE name = 'Nutrition Bars & Drinks'",
         "SELECT page_url FROM categories WHERE name = 'Nutrition Bars & Drinks' "
         "OR semantic_like(name, 'nutrition bars') LIMIT 1", "one alternative"),
        # An alias lost inside a subquery: stars now means the original's own rating.
        ("WITH o AS (SELECT stars FROM products WHERE SKU = 'B1') SELECT p.SKU FROM products p "
         "WHERE EXISTS (SELECT 1 FROM o WHERE p.stars > o.stars)",
         "WITH o AS (SELECT stars FROM products WHERE SKU = 'B1'), e AS (SELECT SKU FROM products "
         "WHERE EXISTS (SELECT 1 FROM o WHERE stars > o.stars)) SELECT SKU FROM e", "compares a column with itself"),
        # A reversed final order.
        ("SELECT name FROM products WHERE category = 'Shoes' ORDER BY price DESC",
         "SELECT name FROM products WHERE category = 'Shoes' ORDER BY price ASC", "reverses"),
    ],
)
def test_meaning_changes_are_flagged(draft, rewrite, needle):
    found = flags(draft, rewrite)
    assert found and any(needle in issue for issue in found), found


@pytest.mark.parametrize(
    "draft, rewrite",
    [
        # Pushed into a CTE, keys passed with IN, a tie-breaker added.
        ("SELECT p.name FROM products p JOIN orders o ON o.order_product_page_url = p.page_url "
         "WHERE o.status <> 'Canceled' AND p.price < 25 ORDER BY p.price DESC",
         "WITH o AS (SELECT order_product_page_url FROM orders WHERE status <> 'Canceled'), "
         "p AS (SELECT name, price FROM products WHERE page_url IN (SELECT order_product_page_url FROM o) "
         "AND price < 25.00) SELECT name FROM p ORDER BY price DESC, name"),
        # A condition that becomes a URL control.
        ("SELECT p.page_url FROM products p WHERE p.category = 'Shoes' AND p.price < 25",
         "SELECT page_url || '?price=0-25' AS page_url FROM categories WHERE name = 'Shoes'"),
        # An IN list written out as an OR of the same column, an order number cast to a number.
        ("SELECT name FROM products WHERE category IN ('Shoes', 'Boots')",
         "SELECT name FROM products WHERE category = 'Shoes' OR category = 'Boots'"),
        ("SELECT date FROM orders WHERE order_number = '000000180'",
         "SELECT date FROM orders WHERE TRY_CAST(order_number AS BIGINT) = 180"),
        # Search-word alternatives rephrased, a range written as BETWEEN, a CASE ranking dropped.
        ("SELECT name FROM products WHERE name ILIKE '%1TB%' OR name ILIKE '%1000GB%'",
         "SELECT name FROM products WHERE semantic_like(name, '1 TB drive')"),
        ("SELECT name FROM products WHERE price >= 20 AND price < 30",
         "SELECT name FROM products WHERE price BETWEEN 20 AND 29.99"),
        ("SELECT name FROM categories WHERE name ILIKE '%light%' ORDER BY CASE WHEN name = 'Lights' THEN 0 ELSE 1 END",
         "SELECT name FROM categories WHERE name ILIKE '%light%'"),
    ],
)
def test_restructuring_that_keeps_the_meaning_passes(draft, rewrite):
    assert flags(draft, rewrite) == []


class ScriptedLLM:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def generate(self, prompt, history_messages=(), system_prompt=None, **kwargs):
        self.calls.append(prompt)
        return self.responses.pop(0)


def rewrite_with(responses):
    agent = Agent.__new__(Agent)
    agent.config = {"schema": "", "tables": {}}
    agent.llm = ScriptedLLM(responses)
    agent._get_schema = lambda: ""
    agent._compile_plans = lambda sqls: ["plan"]
    return agent


DRAFT = "SELECT o.date FROM orders o WHERE o.status <> 'Canceled'"
DROPPED = "SELECT date FROM orders"


def test_a_flagged_rewrite_gets_one_retry_with_the_findings():
    agent = rewrite_with([f"```sql\n{DROPPED}\n```", f"```sql\n{DRAFT}\n```"])
    assert agent._rewrite_sql("objective", "", [DRAFT]) == [DRAFT]
    assert len(agent.llm.calls) == 2 and "'Canceled'" in agent.llm.calls[1]


def test_the_meaning_check_never_fails_a_task_by_itself():
    # The retry changes nothing: the rewrite runs as it would without the check.
    agent = rewrite_with([f"```sql\n{DROPPED}\n```"] * 3)
    assert agent._rewrite_sql("objective", "", [DRAFT]) == [DROPPED]
    assert len(agent.llm.calls) == 2
    # The retry does not compile: the first rewrite runs.
    agent = rewrite_with([f"```sql\n{DROPPED}\n```", "prose", "prose"])
    assert agent._rewrite_sql("objective", "", [DRAFT]) == [DROPPED]
