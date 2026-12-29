"""The SQLAct loop (sqlact/sqlact.py): the planner sees each action's outcome and ends the task with its answer."""

from types import SimpleNamespace
from unittest.mock import patch

import duckdb
import pyarrow as pa
import pytest

from sqlact import sqlact
from sqlact.agent import Agent
from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.contracts import ExecutionContext, ExecutionResult, IncompleteRead, MutationBatch, TypedRelation
from sqlact.sql.runtime import Runtime
from runner_utils.llm_config import LLMConfig

CONFIG = {
    "schema": "CREATE TABLE products(name VARCHAR, price DOUBLE); CREATE TABLE notes(page_url TEXT, body TEXT); "
              "CREATE TABLE pages(name VARCHAR, page_url TEXT);",
    "tables": {
        "products": {"columns": ["name", "price"], "start_url": "http://shop.example", "endpoint_read": {}},
        "pages": {"columns": ["name", "page_url"], "start_url": "http://shop.example", "endpoint_read": {}},
        "notes": {"start_url": "http://shop.example/notes", "insert": {}},
    },
}


class Env:
    def __init__(self):
        self.actions, self.terminal_answer = [], None

    def get_url(self):
        return "http://shop.example/"

    def get_page_contexts(self):
        return [{"url": "http://shop.example/", "title": "Shop", "is_current": True, "axtree": ""}]

    def step(self, action):
        self.actions.append(action)
        return {"done": action.startswith("stop")}

    def stop_with_answer(self, answer):
        self.terminal_answer = answer


class Planner:
    """The loop's turns come from `replies` in order; the answer step (used only when turns run out) says 'fallback'."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []
        self.settings = LLMConfig(thinking="enabled", reasoning_effort="low")

    def generate(self, prompt, system_prompt=None, **kwargs):
        if (system_prompt or "").startswith("You are given a web task and the raw result"):
            return "fallback"
        self.prompts.append(prompt)
        return self.replies.pop(0)


def agent_with(planner, first_sql, turns=4):
    agent = Agent.__new__(Agent)
    agent.config = CONFIG
    agent.conn = duckdb.connect()
    agent.llm = planner
    agent.stage_llms = {"repair": planner, "answer": planner}
    agent.sqlact_turns = turns
    agent._gen_initial_sql = lambda objective, page: [first_sql]
    agent._rewrite_sql = lambda objective, page, sqls: sqls
    return agent


def products(*rows):
    return TypedRelation(pa.table({"name": [r[0] for r in rows], "price": [float(r[1]) for r in rows]}))


def stop(env):
    return next(a for a in env.actions if a.startswith("stop"))


FIRST = "SELECT name, price FROM products WHERE price < 10"


def test_a_clean_result_is_shown_and_the_planner_answers():
    planner = Planner("<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product under 10", env)
    assert stop(env) == "stop [Pen]"
    assert "1 row; columns: name, price" in planner.prompts[0] and "Pen" in planner.prompts[0]
    assert "Answer rules" in planner.prompts[0]              # the answer step's rules come with the first outcome
    assert [e["kind"] for e in agent.context.trace if e["phase"] == "sqlact_outcome"] == ["result"]


def test_the_planner_may_look_first_and_then_send_the_task_sql():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, "SELECT name FROM products"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2), ("Ink", 4))) as read:
        agent.act("cheapest product under 5", env)
    assert stop(env) == "stop [Pen]" and read.call_count == 2
    assert "Answer rules" in planner.prompts[0] and "Answer rules" not in planner.prompts[1]


def test_result_returns_the_full_result_as_it_is():
    planner = Planner("[RESULT]")
    agent, env = agent_with(planner, FIRST), Env()
    rows = [(f"item{i} " + "x" * 600, i) for i in range(30)]   # longer than the answer step's input budget
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(*rows)):
        agent.act("list the products under 10", env)
    answer = stop(env)
    assert "item29" in answer and "x" * 600 in answer           # all 30 rows in full, though 20 were shown, cut
    assert "item29" not in planner.prompts[0] and "[... 10 more rows not shown]" in planner.prompts[0]
    assert "more characters not shown" in planner.prompts[0]


def test_result_on_a_one_column_list_gives_one_value_per_line():
    planner = Planner("[RESULT]")
    agent, env = agent_with(planner, "SELECT name FROM products WHERE price < 10"), Env()
    names = TypedRelation(pa.table({"name": ["Pen", "Ink"]}))
    with patch("sqlact.sql.runtime.Runtime.read", return_value=names):
        agent.act("list the products under 10, each in a separate line", env)
    assert stop(env) == "stop [Pen\nInk]"                     # the values only, not "{name: Pen}"
    planner = Planner("[RESULT]")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2), ("Ink", 4.5))):
        agent.act("list the products under 10 with their prices", env)
    assert stop(env) == "stop [{name: Pen, price: 2}\n{name: Ink, price: 4.5}]"   # several columns keep the row form


def test_a_short_result_is_shown_whole_and_a_few_long_records_keep_their_text():
    planner = Planner("<answer>ok</answer>", "<answer>ok</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(*[(f"item{i}", i) for i in range(30)])):
        agent.act("list the products under 10", env)
    assert "item29" in planner.prompts[0] and "not shown" not in planner.prompts[0]
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("readme " + "y" * 20000, 1))):
        agent.act("what does the readme say", env)
    assert "y" * 20000 in planner.prompts[1]                      # one long record: read in full, as the answer step did


def test_a_failed_read_goes_back_to_the_planner_with_its_reason():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 20</sql>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    outcomes = [IncompleteRead("The read of table products failed. Its read script stopped: GET /x: HTTP 404"),
                products(("Pen", 2))]

    def read(self, table, ast):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch("sqlact.sql.runtime.Runtime.read", read):
        agent.act("cheapest product", env)
    assert stop(env) == "stop [Pen]"
    assert "HTTP 404" in planner.prompts[0] and "could not serve your SQL" in planner.prompts[0]
    # After a failed read the SQL has to change: the rules wait for the first outcome of SQL that ran.
    assert "Answer rules" not in planner.prompts[0] and "Answer rules" in planner.prompts[1]


def test_the_planner_may_answer_after_a_failure():
    planner = Planner("<answer>N/A</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", side_effect=IncompleteRead("The read of table products failed: gone")):
        agent.act("cheapest product", env)
    assert stop(env) == "stop [N/A]"


def test_when_the_turns_run_out_the_answer_step_writes_the_answer():
    again = "<sql>SELECT name FROM products</sql>"
    planner = Planner(again, again)
    agent, env = agent_with(planner, FIRST, turns=3), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 3 and len(planner.prompts) == 2    # three actions, two planner turns after the first
    assert stop(env) == "stop [fallback]"


def test_a_failure_on_the_last_turn_ends_the_task_as_not_done():
    planner = Planner("<sql>SELECT name FROM products</sql>")
    agent, env = agent_with(planner, FIRST, turns=2), Env()
    with patch("sqlact.sql.runtime.Runtime.read", side_effect=IncompleteRead("The read of table products failed: gone")):
        agent.act("cheapest product", env)
    assert env.terminal_answer == "N/A"


def test_an_unusable_reply_is_asked_for_again():
    planner = Planner("I think the answer is Pen.", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product", env)
    assert stop(env) == "stop [Pen]" and "cannot be run" in planner.prompts[1]


# ------------------------------------------------------------------ writes are sent once across actions

def write_runtime(calls):
    catalog = Catalog(CONFIG)
    runtime = Runtime(catalog, duckdb.connect(), SimpleNamespace(config={}), ExecutionContext())

    def prepare(step, *args):
        return MutationBatch("INSERT", step.table, pa.table({"body": ["hello"]}), value_columns={"body": "body"})

    def execute(batch, catalog, session, env, context, *args):
        calls.append(batch.rows.num_rows)
        receipts = [{"status": "confirmed", "operation": "INSERT", "target_index": i, "landing_url": "http://shop.example/n/1"}
                    for i in range(batch.rows.num_rows)]
        context.mutation_receipts.extend(receipts)
        return ExecutionResult.from_receipts(receipts)

    return runtime, catalog, prepare, execute


def test_a_confirmed_write_is_not_sent_again_by_a_later_action():
    calls = []
    runtime, catalog, prepare, execute = write_runtime(calls)
    plans = compile_agent_sql(["INSERT INTO notes(page_url, body) VALUES ('http://shop.example/p', 'hello')"], catalog)
    with patch("sqlact.sql.runtime.prepare_mutation", prepare), patch("sqlact.sql.runtime.execute_mutation", execute):
        first = runtime.execute(plans).data.to_pylist()
        runtime.reset()                                   # the next action
        second = runtime.execute(plans).data.to_pylist()
    assert calls == [1]                                   # sent once
    assert [r["status"] for r in first] == [r["status"] for r in second] == ["confirmed"]
    assert any(e["phase"] == "write_already_confirmed" for e in runtime.context.trace)


def test_a_write_with_no_input_rows_is_reported_as_an_empty_write():
    from sqlact.sql.repair import RepairableEmpty

    calls = []
    runtime, catalog, prepare, execute = write_runtime(calls)

    def prepare_nothing(step, *args):
        return MutationBatch("INSERT", step.table, pa.table({"body": pa.array([], pa.string())}), value_columns={"body": "body"})

    plans = compile_agent_sql(["INSERT INTO notes(page_url, body) VALUES ('http://shop.example/p', 'hello')"], catalog)
    with patch("sqlact.sql.runtime.prepare_mutation", prepare_nothing), patch("sqlact.sql.runtime.execute_mutation", execute):
        with pytest.raises(RepairableEmpty) as caught:
            runtime.execute(plans)
    assert caught.value.kind == "empty_write" and "no input rows" in str(caught.value)
    assert calls == [0]                                     # the write step ran with nothing to send


def test_the_same_write_twice_in_one_action_is_sent_twice():
    calls = []
    runtime, catalog, prepare, execute = write_runtime(calls)
    sql = "INSERT INTO notes(page_url, body) VALUES ('http://shop.example/p', 'hello')"
    with patch("sqlact.sql.runtime.prepare_mutation", prepare), patch("sqlact.sql.runtime.execute_mutation", execute):
        runtime.execute(compile_agent_sql([sql, sql], catalog))
    assert calls == [1, 1]


def test_a_write_to_what_is_no_page_address_goes_back_to_the_planner_and_nothing_is_sent():
    notes = {"start_url": "http://shop.example/notes", "insert": {"start_url": "{page_url}", "script": "notes.insert"}}
    planner = Planner("<answer>N/A</answer>")
    agent, env = agent_with(planner, "INSERT INTO notes(page_url, body) VALUES ('notes/7', 'hello')"), Env()
    agent.config = {**CONFIG, "tables": {**CONFIG["tables"], "notes": notes}}

    def prepare(step, *args):
        return MutationBatch("INSERT", step.table, pa.table({"page_url": ["notes/7"], "body": ["hello"]}),
                             value_columns={"page_url": "page_url", "body": "body"})

    with patch("sqlact.sql.runtime.prepare_mutation", prepare), \
         patch("sqlact.sql.endpoint_executor.EndpointSession.sync_cookies"), \
         patch("sqlact.sql.endpoint_executor.EndpointSession.sync_to_browser"), \
         patch("sqlact.sql.table_scripts.run_write_script", side_effect=AssertionError("the script ran")):
        agent.act("leave a note", env)
    assert stop(env) == "stop [N/A]"
    assert "needs the page's full address on this website" in planner.prompts[0] and "'notes/7'" in planner.prompts[0]


# ------------------------------------------------------------------ what the table scripts cannot finish is reported

def test_rows_a_write_script_could_not_finish_get_receipts_that_say_why():
    from sqlact.sql.mutation import _stopped_receipts

    context = ExecutionContext()
    batch = MutationBatch("INSERT", "notes", pa.table({"body": ["a", "b"]}))
    records = [({}, {"body": "a"}), ({}, {"body": "b"})]
    stopped = {"reason": "check failed: no forum is named None", "committed": [1]}
    receipts = _stopped_receipts(batch, records, [0, 1], stopped, context)
    assert [r["status"] for r in receipts] == ["rejected", "unknown"]     # row 1's change was already sent
    assert "no forum is named None" in receipts[0]["evidence"] and context.mutation_receipts == receipts


def test_an_unfinished_read_names_the_page_that_shows_no_rows():
    from sqlact.sql.endpoint_reader import EndpointReader

    source = SimpleNamespace(state="empty_unverified", reason="", url="http://shop.example/list",
                             last_html="<html><body><p>No products found</p></body></html>")
    collector = SimpleNamespace(sources=[source], errors=[],
                                summary=lambda: {"state_counts": {"empty_unverified": 1}})
    failure = EndpointReader._unfinished_read(collector, SimpleNamespace(table="products"))
    assert isinstance(failure, IncompleteRead) and failure.unverified_empty
    assert "No products found" in str(failure) and "http://shop.example/list" in str(failure)


# ------------------------------------------------------------------ the turn the planner is on

def test_every_outcome_message_opens_with_the_turn_and_the_last_one_says_so():
    again = "<sql>SELECT name FROM products</sql>"
    planner = Planner(again, again)
    agent, env = agent_with(planner, FIRST, turns=3), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product", env)
    assert planner.prompts[0].startswith("Turn 2 of 3.\n")
    assert planner.prompts[1].startswith("Turn 3 of 3: your last turn.")
    assert "last turn" not in planner.prompts[0]


# ------------------------------------------------------------------ an empty result: both readings, no prior

def test_an_empty_result_carries_the_note_on_its_two_readings_and_a_full_one_does_not():
    from sqlact.prompt import PROMPTS

    planner = Planner("<answer>N/A</answer>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products()):
        agent.act("cheapest product under 10", env)
    assert "empty result: 0 rows" in planner.prompts[0] and PROMPTS["sqlact_empty_note"] in planner.prompts[0]
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product under 10", env)
    assert "can be the right answer" not in planner.prompts[1]


def test_the_empty_step_message_and_the_protocol_state_no_prior():
    from sqlact import sqlact
    from sqlact.prompt import PROMPTS

    agent = agent_with(Planner(), FIRST, turns=10)
    agent.runtime = SimpleNamespace(receipts=[])
    message = sqlact.observe(agent, "empty_step", "Trigger: step target returned no rows", True, turn=2)
    assert message.startswith("Turn 2 of 10.") and "Trigger: step target returned no rows" in message
    assert "Answer rules" in message and "answer N/A" in message      # an answer given now follows the rules
    assert PROMPTS["sqlact_empty_note"] in message and "[RESULT]" in message and "<answer> ... </answer>" in message
    for text in (message, PROMPTS["sqlact_protocol"]):
        assert "often" not in text and "Many tasks" not in text
    assert "empty result" not in PROMPTS["sqlact_protocol"].lower()


# ------------------------------------------------------------------ what the planner sees of a write

def receipt(index, status="confirmed", **over):
    row = {"status": status, "operation": "UPDATE", "target_index": index,
           "target": {"project_page_url": "http://git.example/a/b"}, "values": {"license": "MIT License"},
           "evidence": "Write script checks held",
           "responses": [{"response_id": "e1_r1", "status": 200, "url": "http://git.example/api/v4/projects/1"}],
           "browser": [], "returned_values": {}, "landing_url": "http://git.example/a/b/-/blob/main/LICENSE"}
    return {**row, **over}


def test_a_write_is_shown_as_one_line_without_the_request_log():
    from sqlact import sqlact

    text = sqlact.write_summary([receipt(0)])
    assert text == (
        "The website confirmed 1 of 1 write:\n"
        "  1. UPDATE, confirmed. Record: project_page_url = 'http://git.example/a/b'. Set: license = 'MIT License'. "
        "Now at: http://git.example/a/b/-/blob/main/LICENSE"
    )
    assert "response_id" not in text and "checks held" not in text and "target_index" not in text


def test_a_write_that_was_not_confirmed_keeps_the_websites_reason_and_comes_first():
    from sqlact import sqlact

    refused = receipt(1, status="rejected", evidence="The website answered: Name has already been taken", landing_url=None)
    text = sqlact.write_summary([receipt(0), refused])
    assert text.startswith("The website confirmed 1 of 2 writes (1 rejected):\n  1. UPDATE, rejected.")
    assert "Reason: The website answered: Name has already been taken" in text and text.count("Now at:") == 1


def test_long_written_values_are_cut_new_ids_are_kept_and_many_writes_are_counted():
    from sqlact import sqlact

    created = receipt(0, operation="INSERT", target={}, values={"title": "Bug", "body": "x" * 5000},
                      returned_values={"issue_number": 42}, landing_url="http://git.example/a/b/-/issues/42")
    line = sqlact.write_line(created)
    assert "Values: title = 'Bug', body = '" in line and "more characters]" in line and len(line) < 600
    assert "Returned: issue_number = 42." in line and line.endswith("Now at: http://git.example/a/b/-/issues/42")
    votes = [receipt(i, operation="INSERT", target={}, values={"post_page_url": f"http://r.example/p/{i}", "choice": 1},
                     landing_url=f"http://r.example/p/{i}") for i in range(30)]
    text = sqlact.write_summary(votes)
    assert text.startswith("The website confirmed 30 of 30 writes:") and "[... 10 more confirmed writes not shown]" in text
    assert "Now at:" not in text                                  # the landing page is the value already shown


def test_the_planner_sees_a_writes_result_in_short_and_earlier_writes_once():
    from sqlact import sqlact

    relation = TypedRelation(pa.Table.from_pylist([receipt(0)]))
    assert sqlact.is_write_result(relation) and not sqlact.is_write_result(products(("Pen", 2)))
    earlier = receipt(0, operation="INSERT", target={}, values={"body": "hello"}, landing_url="http://git.example/n/1")
    agent = agent_with(Planner(), FIRST, turns=10)
    agent.runtime = SimpleNamespace(receipts=[earlier, receipt(0)])
    message = sqlact.observe(agent, "result", sqlact.preview(agent, relation), False, turn=3, relation=relation)
    assert "The website confirmed 1 of 1 write:" in message and "response_id" not in message
    assert message.count("license = 'MIT License'") == 1          # not repeated in the list of earlier writes
    assert "confirmed earlier in this task" in message and "body = 'hello'" in message


# ------------------------------------------------------------------ several statements in one action

def test_every_statement_of_an_action_has_its_result_shown():
    planner = Planner("<answer>Pen and Ink</answer>")
    agent, env = agent_with(planner, "SELECT name FROM products WHERE price < 5"), Env()
    agent._gen_initial_sql = lambda objective, page: [
        "SELECT name, price FROM products WHERE price < 5",
        "SELECT name, price FROM products WHERE price > 5",
    ]
    outcomes = [products(("Pen", 2)), products(("Ink", 9))]
    with patch("sqlact.sql.runtime.Runtime.read", lambda self, table, ast: outcomes.pop(0)):
        agent.act("the cheapest and the dearest product", env)
    shown = planner.prompts[0]
    assert "Statement 1 of 2:" in shown and "Statement 2 of 2:" in shown
    assert shown.index("Pen") < shown.index("Statement 2 of 2:") < shown.index("Ink")
    assert [e["statements"] for e in agent.context.trace if e["phase"] == "sqlact_outcome"] == [2]


def test_a_single_statement_is_shown_without_a_statement_heading():
    planner = Planner("<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product under 10", env)
    assert "Statement 1" not in planner.prompts[0]


def test_when_a_later_statement_fails_the_results_before_it_are_shown():
    planner = Planner("<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    agent._gen_initial_sql = lambda objective, page: [
        "SELECT name, price FROM products WHERE price < 5",
        "SELECT name, price FROM products WHERE price > 5",
    ]
    outcomes = [products(("Pen", 2)), IncompleteRead("The read of table products failed: HTTP 404")]

    def read(self, table, ast):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch("sqlact.sql.runtime.Runtime.read", read):
        agent.act("the cheapest and the dearest product", env)
    shown = planner.prompts[0]
    assert "HTTP 404" in shown and "The 1 statement of this action before it ran. Its result:" in shown and "Pen" in shown


def test_the_answer_rules_come_once_with_the_first_outcome_of_sql_that_ran():
    again = "<sql>SELECT name FROM products WHERE price < 20</sql>"
    planner = Planner(again, again, "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    outcomes = [IncompleteRead("The read of table products failed: HTTP 404"),
                IncompleteRead("The read of table products failed: HTTP 404"), products(("Pen", 2))]

    def read(self, table, ast):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch("sqlact.sql.runtime.Runtime.read", read):
        agent.act("cheapest product", env)
    assert ["Answer rules" in prompt for prompt in planner.prompts] == [False, False, True]


# ------------------------------------------------------------------ the final page is the planner's own decision
def urls(*rows):
    return TypedRelation(pa.table({"name": [r[0] for r in rows], "page_url": [r[1] for r in rows]}))


def gotos(env):
    return [a for a in env.actions if a.startswith("goto")]


def decisions(agent):
    return [(e["rule"], e["selected_url"]) for e in agent.context.trace if e["phase"] == "navigation_decision"]


def test_the_planner_names_the_final_page_and_no_separate_step_chooses_it():
    planner = Planner("<answer>Pen</answer>\n<page>http://shop.example/pen.html</page>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    agent.stage_llms["navigation"] = planner
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Pen", "http://shop.example/pen.html"))):
        agent.act("open the cheapest product", env)
    assert stop(env) == "stop [Pen]"                                   # the page is not part of the answer
    assert gotos(env) == ["goto [http://shop.example/pen.html] [0]"]
    assert decisions(agent) == [("named_page", "http://shop.example/pen.html")]
    assert len(planner.prompts) == 1                                    # one planner turn, no model call for the page


def test_a_page_alone_ends_the_task_with_its_address_as_the_answer():
    planner = Planner("<page>http://shop.example/list?price=0-30</page>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Pen", "http://shop.example/pen.html"))):
        agent.act("show me products under 30", env)
    assert stop(env) == "stop [http://shop.example/list?price=0-30]"
    assert gotos(env) == ["goto [http://shop.example/list?price=0-30] [0]"]


def test_an_answer_that_is_nothing_but_one_page_address_is_the_final_page():
    planner = Planner("<answer>http://shop.example/pen.html</answer>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Pen", "http://shop.example/pen.html"))):
        agent.act("show me the cheapest product", env)
    assert gotos(env) == ["goto [http://shop.example/pen.html] [0]"]
    assert decisions(agent) == [("answer_is_page", "http://shop.example/pen.html")]
    planner = Planner("[RESULT]")                                      # the same for a result that is one address
    agent, env = agent_with(planner, "SELECT page_url FROM pages"), Env()
    one = TypedRelation(pa.table({"page_url": ["http://shop.example/pen.html"]}))
    with patch("sqlact.sql.runtime.Runtime.read", return_value=one):
        agent.act("show me the cheapest product", env)
    assert gotos(env) == ["goto [http://shop.example/pen.html] [0]"]


def test_without_a_named_page_the_browser_stays_and_an_address_inside_a_sentence_is_not_a_page():
    planner = Planner("<answer>Pen, see http://shop.example/pen.html</answer>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Pen", "http://shop.example/pen.html"))):
        agent.act("which product is cheapest", env)
    assert gotos(env) == [] and decisions(agent) == [("stay", None)]


def test_a_named_page_on_another_website_is_not_opened():
    planner = Planner("<answer>Pen</answer>\n<page>http://elsewhere.example/pen</page>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Pen", "http://shop.example/pen.html"))):
        agent.act("open the cheapest product", env)
    assert gotos(env) == [] and decisions(agent) == [("stay", None)]
    assert [e.get("rejected_page") for e in agent.context.trace if e["phase"] == "navigation_decision"] == ["http://elsewhere.example/pen"]


def test_after_a_confirmed_write_the_browser_ends_on_the_written_page_whatever_page_is_named():
    import pandas as pd

    receipt = {"status": "confirmed", "operation": "insert", "table": "notes", "target_index": 0, "target": {},
               "values": {"body": "hello"}, "landing_url": "http://shop.example/notes/7"}
    for last_result in (pd.DataFrame([receipt]), pd.DataFrame({"name": ["Pen"]})):   # the write last, or a read after it
        agent, env = agent_with(Planner(), FIRST), Env()
        agent.context = ExecutionContext()
        agent.context.mutation_receipts.append(receipt)
        agent._end_on_page(env, last_result, "noted", "http://shop.example/pen.html")
        assert gotos(env) == ["goto [http://shop.example/notes/7] [0]"]
        assert decisions(agent) == [("write_landing", "http://shop.example/notes/7")]


def test_a_named_page_is_read_out_of_the_text_around_it():
    assert sqlact.split_page("<answer>Pen</answer>\n<page>http://shop.example/a?b=1.</page>") == ("<answer>Pen</answer>", "http://shop.example/a?b=1")
    assert sqlact.split_page("[RESULT]\n<page> http://shop.example/a </page>") == ("[RESULT]", "http://shop.example/a")
    assert sqlact.split_page("<answer>Pen</answer>") == ("<answer>Pen</answer>", None)
    assert sqlact.split_page("<answer>Pen</answer>\n[PAGE] http://shop.example/a")[1] is None       # only the tag names a page
    listing = "http://shop.example/-/issues/?label_name[]=bug&state=opened"          # brackets belong to the address
    assert sqlact.split_page(f"<answer>3 issues</answer>\n<page>{listing}</page>") == ("<answer>3 issues</answer>", listing)
    assert sqlact.split_page(f"<answer>x</answer>\n<page>[list]({listing}).</page>") == ("<answer>x</answer>", listing)
    assert sqlact.split_page("[RESULT]\n<page>**http://shop.example/a(1)**</page>") == ("[RESULT]", "http://shop.example/a(1)")


def test_an_ampersand_written_the_html_way_in_a_named_page_is_a_plain_ampersand():
    # A model may write the address with "&amp;", as in HTML. Opened as it is, the page would miss its parameters.
    planner = Planner("<answer>4 h 10 min</answer>\n<page>http://shop.example/directions?engine=car&amp;from=Boston&amp;to=New%20York</page>")
    agent, env = agent_with(planner, "SELECT name, page_url FROM pages"), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=urls(("Route", "http://shop.example/directions"))):
        agent.act("show the route from Boston to New York", env)
    assert gotos(env) == ["goto [http://shop.example/directions?engine=car&from=Boston&to=New%20York] [0]"]
    assert decisions(agent) == [("named_page", "http://shop.example/directions?engine=car&from=Boston&to=New%20York")]
    # only "&amp;" changes: a parameter whose name starts like an HTML entity (GitLab's not[...], a region) stays
    kept = "http://shop.example/-/issues/?state=opened&not[label_name][]=bug&region=eu&copy=1"
    assert sqlact.split_page(f"<answer>x</answer>\n<page>{kept}</page>")[1] == kept
    assert stop(env) == "stop [4 h 10 min]"                             # the answer text is left as written


def test_sql_sent_with_a_page_line_is_the_tasks_last_action():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>\n[RESULT]\n<page>http://shop.example/pen.html</page>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("show the cheapest product", env)
    assert read.call_count == 2 and len(planner.prompts) == 1          # the SQL ran, and no further turn was taken
    assert stop(env) == "stop [{name: Pen, price: 2}]"                  # its result is the answer, as with [RESULT]
    assert gotos(env) == ["goto [http://shop.example/pen.html] [0]"]
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>\n<page>http://shop.example/pen.html</page>", "<answer>none</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    outcomes = [products(("Pen", 2)), IncompleteRead("The read of table products failed: HTTP 404")]

    def read(self, table, ast):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with patch("sqlact.sql.runtime.Runtime.read", read):
        agent.act("show the cheapest product", env)
    assert stop(env) == "stop [none]" and gotos(env) == []              # that SQL failed: shown as usual, no page


def test_sql_sent_with_the_tasks_end_runs_first_and_a_reported_write_is_not_lost():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>\n<answer>Done: the cheapest is Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 2 and len(planner.prompts) == 1          # the SQL ran before the task ended
    assert stop(env) == "stop [Done: the cheapest is Pen]"
    planner = Planner("<answer>Use this query:</answer>\n<sql>SELECT 1</sql>")       # SQL after <answer>is answer text</answer>
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 1 and stop(env).startswith("stop [Use this query:")
    planner = Planner("<sql>-- nothing more to run</sql>\n<answer>Pen</answer>")      # SQL that cannot run: the end stands
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 1 and stop(env) == "stop [Pen]" and len(planner.prompts) == 1


def test_a_result_says_that_nothing_was_written_and_when_a_change_counts_as_done():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product", env)
    for prompt in planner.prompts:
        assert "Nothing has been written to the website in this task so far." in prompt
        assert "not complete until the website confirms that change: send the SQL that makes it." in prompt
        assert prompt.index("Nothing has been written") < prompt.index("If the task is complete")   # the fact first
    agent = agent_with(Planner(), FIRST)
    agent.context = ExecutionContext()
    agent.runtime = SimpleNamespace(receipts=[{"status": "confirmed", "operation": "insert", "target": {}, "values": {"body": "x"}}])
    shown = sqlact.observe(agent, "result", "1 row; columns: name\nPen", False, turn=3)
    assert "Nothing has been written" not in shown                      # a confirmed write: the line is gone


def test_the_page_rules_come_once_with_the_answer_rules_and_the_protocol_names_the_page_line():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product", env)
    assert ["Final page rules" in p for p in planner.prompts] == [True, False]
    assert planner.prompts[0].index("Answer rules") < planner.prompts[0].index("Final page rules")
    system, _ = agent._initial_prompt("cheapest product", "")
    assert "<page>the page's address</page>" in system and "<sql> ... </sql> block" in system


def test_a_result_names_the_listing_page_its_rows_came_from():
    agent = agent_with(Planner(), FIRST)
    agent.context = ExecutionContext()
    agent.runtime = SimpleNamespace(receipts=[])
    relation = products(("Pen", 2))
    relation.navigation = [{"table": "products", "row_index": 0, "urls": {}, "listing_url": "http://shop.example/list?q=pen"},
                           {"table": "products", "row_index": 1, "urls": {}, "listing_url": "http://shop.example/list?q=pen"}]
    shown = sqlact.observe(agent, "result", sqlact.preview(agent, relation), False, turn=2, relation=relation)
    assert shown.count("Listing page of these rows: http://shop.example/list?q=pen") == 1
    plain = sqlact.observe(agent, "result", sqlact.preview(agent, products(("Pen", 2))), False, turn=2, relation=products(("Pen", 2)))
    assert "Listing page" not in plain
    assert "Listing page of these rows: http://x.example/l" in sqlact.observe(agent, "result", "1 row", False, turn=2, listing=["http://x.example/l"])


# ------------------------------------------------------------------ closed tags: <sql>, <answer>, <page>
def test_a_reply_in_closed_tags_is_read_between_the_tags():
    planner = Planner("<sql>\nSELECT name FROM products WHERE price < 5\n</sql>",
                      "Here it is.\n<answer>Pen</answer>\n<page>http://shop.example/pen.html</page>\nA note that is not the answer.")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("open the cheapest product", env)
    assert read.call_count == 2
    assert stop(env) == "stop [Pen]"                                   # nothing before or after the tags
    assert gotos(env) == ["goto [http://shop.example/pen.html] [0]"]


def test_tags_left_open_are_still_read_and_only_the_tags_end_a_task():
    assert sqlact.split_answer("<answer>Pen\nInk</answer> trailing") == (0, "Pen\nInk")
    assert sqlact.split_answer("so: <answer>Pen") == (4, "Pen")                      # left open: to the end of the reply
    assert sqlact.split_answer("<answer>Pen</answer>") == (0, "Pen") and sqlact.split_answer("<sql>SELECT 1</sql>") is None
    assert sqlact.split_answer("[ANSWER] Pen") is None                                # not one of the tags
    assert sqlact.split_page("<answer>Pen</answer><page>http://shop.example/a?b[]=1</page>") == ("<answer>Pen</answer>", "http://shop.example/a?b[]=1")
    assert sqlact.split_page("<page>http://shop.example/a\n<answer>Pen</answer>") == ("<answer>Pen</answer>", "http://shop.example/a")
    assert sqlact.split_page("<page>\nhttp://shop.example/a\n</page>\n[RESULT]")[1] == "http://shop.example/a"
    blocks = Agent._sql_blocks
    assert blocks("<sql>SELECT 1</sql>\n<sql>\nSELECT a < 2 AND b > 1\n</sql>") == ["SELECT 1", "SELECT a < 2 AND b > 1"]
    assert blocks("<sql>\n```sql\nSELECT 1\n```\n</sql>") == ["SELECT 1"]                 # a fence inside the tag
    assert blocks("<sql>SELECT 1\n<answer>done</answer>") == ["SELECT 1"]                # left open before the end
    assert blocks("```sql\nSELECT 1\n```") == ["SELECT 1"]                               # a bare fence is still SQL


def test_sql_before_the_answer_runs_first_and_sql_inside_the_answer_is_text():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>\n<answer>Posted it</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 2 and stop(env) == "stop [Posted it]" and len(planner.prompts) == 1
    planner = Planner("<answer>Run <sql>SELECT 1</sql> yourself</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))) as read:
        agent.act("cheapest product", env)
    assert read.call_count == 1 and stop(env) == "stop [Run <sql>SELECT 1</sql> yourself]"


def test_the_messages_ask_for_the_closed_tags():
    planner = Planner("<sql>SELECT name FROM products WHERE price < 5</sql>", "<answer>Pen</answer>")
    agent, env = agent_with(planner, FIRST), Env()
    with patch("sqlact.sql.runtime.Runtime.read", return_value=products(("Pen", 2))):
        agent.act("cheapest product", env)
    assert "reply <answer>the answer</answer> (or [RESULT]" in planner.prompts[0]
    assert "<page>address</page>" in planner.prompts[0]
    assert "[ANSWER]" not in planner.prompts[0] and "[PAGE]" not in planner.prompts[0] and "```sql" not in planner.prompts[0]
    system, _ = agent._initial_prompt("cheapest product", "")
    assert "[ANSWER]" not in system and "[PAGE]" not in system and "```sql" not in system
