"""Planning context is shared across generation, rewrite and repair."""

import pytest
from sqlact.agent import Agent
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.compiler import CompileError


class Scripted:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.systems = []

    def generate(self, prompt, history_messages=(), system_prompt=None, cache_conversation=False):
        self.calls.append((prompt, list(history_messages)))
        self.systems.append(system_prompt)
        assert cache_conversation
        return next(self.responses)


def agent(responses):
    a = Agent.__new__(Agent)
    a.config = load_exploration_config("table_specs/shopping_config.json")
    a.llm = Scripted(responses)
    return a


def test_rewrite_reuses_exact_initial_context_and_response():
    initial = "```sql\nSELECT name FROM products WHERE price < 20 AND name ILIKE '%shoe%';\n```"
    final = "```sql\nWITH Picks AS (SELECT name FROM products WHERE price < 20 AND name ILIKE '%shoe%') SELECT name FROM Picks;\n```"
    a = agent([initial, final])
    sqls = a._gen_initial_sql(
        "Find products below 20", "URL: http://example.test/current"
    )
    a._rewrite_sql("Find products below 20", "URL: http://example.test/current", sqls)
    first, _ = a.llm.calls[0]
    rewrite, history = a.llm.calls[1]
    assert history == [("user", first), ("assistant", initial)]
    assert "http://example.test/current" in first
    assert "CREATE TABLE" not in rewrite
    assert "http://example.test/current" not in rewrite
    # The fixed context (instructions, schema) is one system message shared by
    # every planning call; the task and page context follow it.
    assert "DuckDB" in a.llm.systems[0] and "DuckDB" not in first
    assert a.llm.systems[0] == a.llm.systems[1]
    assert first.startswith("**Original User Task:** Find products below 20")


def test_logical_context_has_meaning_and_keys_without_binding_details():
    a = agent([])
    context, _ = a._initial_prompt("query", "page context")
    assert "Entry keys" in context and "Navigation keys" in context
    assert "0-5 scale" in context
    assert "without submitting" in context
    assert "Navigation base URL" in context
    assert "product_list_order={sort}" in context
    assert "param_bindings" not in context
    assert "Endpoint read template" not in context
    assert "CSS" not in context
    assert "SQLite" not in context


@pytest.mark.parametrize(
    "config_path", ["table_specs/shopping_config.json", "table_specs/webarena_config.json"]
)
def test_shopping_efficiency_notes_reach_rewrite_through_planning_history(config_path):
    initial = "```sql\nSELECT page_url FROM categories WHERE name='Shoes';\n```"
    a = agent([initial, initial])
    a.config = load_exploration_config(config_path)
    sqls = a._gen_initial_sql("Browse the shoes category", "page context")
    a._rewrite_sql("Browse the shoes category", "page context", sqls)
    rewrite_context = a.llm.systems[1]
    shopping = load_exploration_config("table_specs/shopping_config.json")
    for table in shopping["tables"]:
        notes = a.config["tables"][table]["logical"]["efficiency_notes"]
        assert notes
        assert notes == shopping["tables"][table]["logical"]["efficiency_notes"]
        assert all(f"Efficiency: {note}" in rewrite_context for note in notes)
        navigation = a.config["tables"][table]["logical"].get("navigation_notes", [])
        assert navigation == shopping["tables"][table]["logical"].get("navigation_notes", [])
        assert all(f"Navigation: {note}" in rewrite_context for note in navigation)
    assert "product_list_order={sort}" in rewrite_context
    assert "param_bindings" not in rewrite_context
    assert "Endpoint read template" not in rewrite_context


def test_invalid_rewrite_retries_with_binding_feedback():
    a = agent(
        [
            "```sql\nSELECT nonexistent FROM products WHERE name='A'\n```",
            "```sql\nSELECT name FROM products WHERE name='A'\n```",
        ]
    )
    sqls = a._rewrite_sql("query", "", ["SELECT name FROM products WHERE name='A'"])
    assert len(a.llm.calls) == 2
    assert "nonexistent" in a.llm.calls[1][0]
    assert a.llm.calls[1][1][-1][0] == "assistant"
    assert sqls == ["SELECT name FROM products WHERE name='A'"]


def test_rewrite_exhaustion_cannot_produce_an_executable_plan():
    a = agent(["```sql\nSELECT invalid FROM products\n```"] * 3)
    with pytest.raises(CompileError):
        a._rewrite_sql("query", "", ["SELECT name FROM products WHERE name='A'"])
    assert not hasattr(a, "_validated_plans")


def test_insert_source_error_reaches_rewrite_before_execution():
    invalid = """INSERT INTO wishlist(page_url,product_name)
        SELECT page_url,name FROM (
            SELECT page_url,name FROM products WHERE name='A product'
        ) chosen"""
    repaired = """WITH Chosen AS (
        SELECT page_url,name FROM products WHERE name='A product'
    ) INSERT INTO wishlist(page_url,product_name) SELECT page_url,name FROM Chosen"""
    a = agent([f"```sql\n{invalid}\n```", f"```sql\n{repaired}\n```"])
    assert a._rewrite_sql("Add A product to my wishlist", "", [invalid]) == [repaired]
    assert len(a.llm.calls) == 2
    assert "one direct Web table" in a.llm.calls[1][0]
    assert [s.route for s in a._validated_plans[0].steps] == ["web_select", "web_insert"]


def test_supplied_product_url_scope_is_repaired_before_any_search():
    bad = "SELECT page_url,name,price FROM products WHERE page_url='http://site/item'"
    good = "SELECT page_url,name,price FROM product_details WHERE page_url='http://site/item'"
    a = agent([f"```sql\n{bad}\n```", f"```sql\n{good}\n```"])
    assert a._rewrite_sql("Compare the supplied product pages", "", [bad]) == [good]
    assert "declared read scope" in a.llm.calls[1][0]
    assert "product_details" in a.llm.calls[1][0]
    assert a._validated_plans[0].steps[0].table == "product_details"


def test_mistyped_open_page_url_is_restored_before_compilation():
    from sqlact.agent import Agent
    from sqlact.sql.contracts import ExecutionContext

    tab = ("http://shop.test/tall-pink-taper-candles-4-piece-gradient-candles-two-color-taper-"
           "candles-candlesticks.html")
    other = "http://shop.test/white-candles-4-pack.html"
    a = Agent.__new__(Agent)
    a.context = ExecutionContext()
    a._page_urls = [tab, other]
    a._page_context_text = f"Page 1\nURL: {tab}\n\nPage 2\nURL: {other}\nlink 'x' http://shop.test/linked-candles-4-piece.html"
    typo = tab.replace("taper-candles-candlesticks", "taper-candlesticks")
    sql = (f"SELECT * FROM product_details WHERE page_url IN ('{typo}', '{other}', "
           "'http://shop.test/linked-candles-4-piece.html', 'http://shop.test/white-candles-4-pack.html?p=2', "
           "'http://shop.test/other.html', '%candles%')")
    fixed = a._repair_page_urls(sql)
    assert fixed == sql.replace(typo, tab)
    assert [e["written"] for e in a.context.trace if e["phase"] == "page_url_repaired"] == [typo]
    a._page_urls = []
    assert a._repair_page_urls(sql) == sql
