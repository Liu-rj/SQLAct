"""Offline tests for the active AST compile boundary."""

import pytest

from sqlact.sql.compiler import CompileError, compile_agent_sql


CONFIG = {
    "tables": {
        "projects": {
            "columns": ["page_url", "project_path"],
            "endpoint_read": {},
        },
        "issues": {
            "columns": ["issue_page_url", "project_page_url", "title", "updated_at"],
            "insert": {"goal": "open new issue form"},
            "endpoint_read": {},
            # no update block, no delete block
        },
        "admin_reviews": {
            "columns": ["review_page_url", "product_name", "detail", "rating"],
            "endpoint_read": {},
        },
    }
}


def _plan(sql: str):
    return compile_agent_sql([sql], CONFIG)


def test_comment_like_literal_is_preserved():
    plans = _plan("SELECT 'hello--world' AS v")
    (plan,) = plans
    (step,) = plan.steps
    assert step.route == "duckdb"
    assert "hello--world" in step.sql


def test_web_read_routes_and_wildcard_expands():
    plans = _plan("SELECT * FROM projects")
    (step,) = plans[0].steps
    assert step.route == "web_select"
    assert step.table == "projects"
    assert "page_url" in step.sql and "project_path" in step.sql
    assert "*" not in step.sql.split("FROM")[0]


def test_count_star_is_not_misread_as_wildcard():
    plans = _plan("SELECT COUNT(*) FROM issues")
    (step,) = plans[0].steps
    assert step.route == "web_select"
    assert "COUNT(*)" in step.sql.upper()


def test_recursive_cte_stays_whole_and_local():
    plans = _plan(
        "WITH RECURSIVE MonthSeries(month_start, month_num) AS ("
        "SELECT CAST('2022-05-01' AS DATE) AS month_start, 5 AS month_num "
        "UNION ALL "
        "SELECT month_start + INTERVAL 1 MONTH, month_num + 1 "
        "FROM MonthSeries WHERE month_num < 12) "
        "SELECT * FROM MonthSeries"
    )
    (plan,) = plans
    names = [s.name for s in plan.steps]
    assert names == ["final_sql"]
    assert plan.steps[0].route == "duckdb"
    assert plan.steps[0].sql.upper().startswith("WITH RECURSIVE")


def test_web_step_referencing_web_table_of_another_step_is_rejected():
    with pytest.raises(CompileError):
        _plan(
            "WITH P AS (SELECT page_url FROM projects) "
            "SELECT * FROM issues JOIN projects ON issues.project_page_url = projects.page_url"
        )


def test_unknown_relation_is_rejected():
    with pytest.raises(CompileError):
        _plan("SELECT * FROM no_such_table")


def test_insert_without_write_block_is_rejected():
    with pytest.raises(CompileError):
        _plan("INSERT INTO projects (page_url, project_path) VALUES ('u', 'p')")


def test_insert_with_write_block_routes_web():
    plans = _plan("INSERT INTO issues (issue_page_url, title) VALUES ('u', 't')")
    (step,) = plans[0].steps
    assert step.route == "web_insert"
    assert step.table == "issues"


def test_update_without_write_block_is_rejected_not_duckdb():
    with pytest.raises(CompileError):
        _plan("UPDATE issues SET title = 'x' WHERE issue_page_url = 'u'")


def test_delete_without_delete_block_is_rejected_not_duckdb():
    with pytest.raises(CompileError):
        _plan("DELETE FROM issues WHERE issue_page_url = 'u'")


def test_cte_name_conflicting_with_web_table_is_rejected():
    with pytest.raises(CompileError):
        _plan("WITH projects AS (SELECT 1 AS page_url) SELECT * FROM projects")


def test_bool_structure_is_left_for_execution():
    plans = _plan(
        "SELECT detail FROM admin_reviews "
        "WHERE detail = 'yes' OR product_name = 'yes' AND rating = 'yes'"
    )
    (step,) = plans[0].steps
    upper = step.sql.upper()
    assert " OR " in upper and " AND " in upper


def test_multi_statement_blocks_become_separate_plans():
    plans = _plan("SELECT 1 AS a; SELECT 2 AS b;")
    assert len(plans) == 2


def test_empty_input_is_rejected():
    with pytest.raises(CompileError):
        compile_agent_sql([""], CONFIG)
