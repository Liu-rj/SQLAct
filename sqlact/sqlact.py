"""SQLAct: SQL is the agent's action, in a loop.

Each turn the planner sends SQL; the engine runs it on the website and shows the planner what came back: the first
rows of the result, or the failure and its reason (a failed read, an empty lookup, a refused write, a SQL error).
The planner then sends SQL again or ends the task with its answer:

    <sql> ... </sql>          SQL to run, one statement per block
    <answer> ... </answer>    the answer to the task
    [RESULT]                  the full result of the last SQL, as it is (a long list of which only the first rows were shown)
    <page> ... </page>        in the final reply: the page the browser ends on (a task that asks to show a page)

The tags are closed, so each part has a start and an end. A tag the model left open ends with the reply (a page: with
its line). SQL in a ```sql fence without the tag is still read.
    [ACCEPT_EMPTY]      a page without rows that the table config does not describe is an empty result; run on

The first action is the planned and rewritten SQL, as without the loop. The loop is on when agent.sqlact_turns > 1
(the most model turns a task may take, the first plan included); with it off nothing here runs. Every outcome
message opens with the turn the planner now takes, and the last one says so.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .prompt import PROMPTS
from .sql.compiler import CompileError
from .sql.contracts import ExecutionError, LocalSQLError
from .sql.repair import RepairableEmpty

# What the planner is shown of a result, on the answer step's own budgets (agent.MAX_SYNTHESIS_*): the whole
# result when it is short; a few records with long text (a README) with their longest values cut to fit; else the
# first rows with each value cut.
PREVIEW_ROWS = 20
PREVIEW_CELL = 200
WRITE_VALUE = 200      # the longest written value shown in a write's line
WRITE_REASON = 500     # the longest website reason shown for a write that was not confirmed
RESULT = object()      # the planner asked for the last result as it is
# Outcomes after which the SQL has to change (it could not run): the answer rules wait for the next outcome.
SQL_COULD_NOT_RUN = {"failed", "unverified_empty", "sql_error"}


@dataclass
class Reply:
    """What the planner sent in one turn: exactly one of plans / answer / accept_empty. page is the address a final
    reply named for the browser to end on."""
    plans: list | None = None
    sql: list = field(default_factory=list)
    answer: object = None
    accept_empty: bool = False
    page: str | None = None
    last: bool = False     # SQL sent together with the task's end: it runs as the task's last action
    then: object = None    # ... and the task then ends with this answer (text, or RESULT)


PAGE_TAG = re.compile(r"<page>\s*([^\r\n<]*)(?:</page>)?", re.I)   # an address is one line; the close may be missing
ANSWER_TAG = re.compile(r"<answer>(.*?)(?:</answer>|\Z)", re.I | re.S)
SQL_START = re.compile(r"<sql>|```sql", re.I)
RESULT_MARK = re.compile(r"\[RESULT\]|\[NO_CHANGE\]", re.I)   # [NO_CHANGE]: the repair messages' word for "keep the SQL"
ADDRESS = re.compile(r"https?://[^\s<>\"'`]+")


def split_page(response):
    """A reply without the page it names (<page>address</page>), and that page's address (None without one)."""
    found = list(PAGE_TAG.finditer(response))
    if not found:
        return response, None
    last = found[-1]
    address = ADDRESS.search(last.group(1))
    # Inside a tag a model sometimes writes "&" the HTML way ("&amp;"); the address the browser opens has the plain "&".
    address = _trimmed(address.group(0)).replace("&amp;", "&") if address else None
    return (response[: last.start()] + response[last.end():]).strip(), address


def split_answer(response):
    """(where the answer starts in the reply, its text) or None: the text inside <answer> ... </answer>, to the end
    of the reply when the tag is left open."""
    tag = ANSWER_TAG.search(response)
    return (tag.start(), tag.group(1).strip()) if tag else None


def _trimmed(address):
    """An address without the punctuation that only closes the text around it: 'http://x/a?b[]=1).' -> 'http://x/a?b[]=1'."""
    while address and (address[-1] in ".,;*" or (address[-1] == ")" and address.count(")") > address.count("("))
                       or (address[-1] == "]" and address.count("]") > address.count("["))):
        address = address[:-1]
    return address


def listing_pages(agent, relation, limit=3):
    """The listing pages a result's rows came from, with the SQL's order: addresses the browser can end on."""
    if relation is None:
        return []
    from .sql.endpoint_executor import ordered_landing_url

    tables = (getattr(agent, "config", None) or {}).get("tables", {})
    pages = []
    for item in getattr(relation, "navigation", None) or []:
        url = item.get("listing_url")
        if not isinstance(url, str) or not url.strip():
            continue
        spec = tables.get(item.get("table"), {}).get("endpoint_read")
        if spec and item.get("order"):
            url = ordered_landing_url(url, spec, item["order"])
        if url not in pages:
            pages.append(url)
    return pages[:limit]


def preview(agent, relation) -> str:
    """The first rows of a result, with long values cut, and what was left out."""
    from .agent import MAX_SYNTHESIS_INPUT_CHARS, MAX_SYNTHESIS_TEXT_CHARS, MAX_SYNTHESIS_TEXT_ROWS

    frame = relation.dataframe()
    if frame.empty:
        return f"(empty result: 0 rows; columns: {', '.join(map(str, frame.columns))})"
    if is_write_result(relation):
        return write_summary(relation.data.to_pylist())
    head = f"{len(frame)} row{'s' if len(frame) != 1 else ''}; columns: {', '.join(map(str, frame.columns))}"
    whole = agent._format_final_answer(frame)
    if len(whole) <= MAX_SYNTHESIS_INPUT_CHARS:
        return f"{head}\n{whole}"
    if len(frame) <= MAX_SYNTHESIS_TEXT_ROWS:
        cap = agent._cell_cap(
            [len(agent._format_value(v)) for row in frame.to_dict("records") for v in row.values()],
            MAX_SYNTHESIS_TEXT_CHARS,
        )
        return f"{head}\n{agent._format_final_answer(frame, cell_chars=cap)}"
    shown = agent._format_final_answer(frame.head(PREVIEW_ROWS), cell_chars=PREVIEW_CELL)
    rest = len(frame) - PREVIEW_ROWS
    return f"{head}\n{shown}" + (f"\n[... {rest} more rows not shown]" if rest > 0 else "")


def results_text(agent, relations) -> str:
    """What the planner is shown of an action's results: every statement's result, in order."""
    if len(relations) == 1:
        return preview(agent, relations[0])
    return "\n\n".join(
        f"Statement {i} of {len(relations)}:\n{preview(agent, relation)}" for i, relation in enumerate(relations, 1)
    )


def is_write_result(relation) -> bool:
    """A write's result: one receipt row per record the SQL asked to write."""
    return {"status", "operation", "target_index"} <= set(relation.data.column_names)


def _cut(value, cap) -> str:
    text = repr(value) if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    return text if len(text) <= cap else f"{text[:cap]} [... {len(text) - cap} more characters]"


def _pairs(record) -> str:
    return ", ".join(f"{k} = {_cut(v, WRITE_VALUE)}" for k, v in (record or {}).items() if v is not None)


def _write_key(receipt):
    """What a write asked for, to recognise the same write in a result's rows and in the task's receipts."""
    present = lambda record: {k: v for k, v in (record or {}).items() if v is not None}  # noqa: E731
    return json.dumps(
        [receipt.get("operation"), present(receipt.get("target")), present(receipt.get("values"))],
        default=str, sort_keys=True,
    )


def write_line(receipt) -> str:
    """One write as the planner needs it: what was asked, whether the website confirmed it, and where it is now.

    The request log, the browser log and the row's index are left out; a write that was not confirmed keeps the
    website's reason.
    """
    status, target, values = receipt.get("status"), receipt.get("target") or {}, receipt.get("values") or {}
    parts = [f"{receipt.get('operation')}, {status}."]
    if _pairs(target):
        parts.append(f"Record: {_pairs(target)}.")
    if _pairs(values):
        parts.append(f"{'Set' if _pairs(target) else 'Values'}: {_pairs(values)}.")
    if _pairs(receipt.get("returned_values")):
        parts.append(f"Returned: {_pairs(receipt.get('returned_values'))}.")
    landing = receipt.get("landing_url")
    if status == "confirmed" and isinstance(landing, str) and landing.strip():
        if landing.strip() not in {v for v in [*target.values(), *values.values()] if isinstance(v, str)}:
            parts.append(f"Now at: {landing.strip()}")
    if status != "confirmed" and receipt.get("evidence"):
        reason = " ".join(str(receipt["evidence"]).split())
        parts.append("Reason: " + (reason if len(reason) <= WRITE_REASON else reason[:WRITE_REASON] + " [...]"))
    return " ".join(parts)


def write_summary(receipts) -> str:
    """A write's result: how many the website confirmed, then one line per write (every write that was not
    confirmed, and the first confirmed ones)."""
    confirmed = [r for r in receipts if r.get("status") == "confirmed"]
    other = [r for r in receipts if r.get("status") != "confirmed"]
    head = f"The website confirmed {len(confirmed)} of {len(receipts)} write{'s' if len(receipts) != 1 else ''}"
    if other:
        counts = {}
        for r in other:
            counts[r.get("status")] = counts.get(r.get("status"), 0) + 1
        head += " (" + ", ".join(f"{n} {status}" for status, n in counts.items()) + ")"
    shown = other + confirmed[:PREVIEW_ROWS]
    lines = [f"  {i}. {write_line(r)}" for i, r in enumerate(shown, 1)]
    rest = len(confirmed) - PREVIEW_ROWS
    return "\n".join([head + ":", *lines, *([f"  [... {rest} more confirmed writes not shown]"] if rest > 0 else [])])


def steps(runtime) -> str:
    """One line per executed step: where it read and how many rows it gave."""
    lines = []
    for entry in runtime.step_log:
        source = f"web read of {entry['table']}" if entry["route"] == "web_select" else entry["route"]
        lines.append(f"  - {entry['name']} ({source}): {entry['rows']} rows")
    return "\n".join(lines)


def writes(runtime, shown=()) -> str:
    """The writes the website has confirmed so far in this task, except those the result just shown lists."""
    listed = {_write_key(r) for r in shown}
    done = [r for r in runtime.receipts if r.get("status") == "confirmed" and _write_key(r) not in listed]
    if not done:
        return ""
    lines = [f"  - {write_line(r)}" for r in done[:PREVIEW_ROWS]]
    if len(done) > PREVIEW_ROWS:
        lines.append(f"  [... {len(done) - PREVIEW_ROWS} more not shown]")
    return "Writes the website confirmed earlier in this task (never send these again):\n" + "\n".join(lines)


def observe(agent, kind, text, first, turn=0, relation=None, relations=(), listing=None) -> str:
    """The message that shows the planner one action's outcome. turn is the turn the planner now takes.
    relation is the action's result when it ran to its end; relations are the results of all its statements.
    listing is the result's listing pages when the caller knows them without the relation (a replay).

    A result names the listing page its rows came from, and says so while the task has written nothing.
    The answer rules and the final-page rules come with the task's first outcome whose SQL ran (a result, an empty lookup, a write the
    website refused): the planner may end the task there. After a read that failed or a SQL error the SQL has to
    change, so the rules wait for the next outcome (first stays set; see run).
    """
    relations = list(relations) or ([relation] if relation is not None else [])
    shown = [row for r in relations if is_write_result(r) for row in r.data.to_pylist()]
    if kind == "result":
        pages = listing_pages(agent, relation) if listing is None else list(listing)
        text += "".join("\n" + PROMPTS["sqlact_listing"].replace("{url}", url) for url in pages)
        written = any(r.get("status") == "confirmed" for r in agent.runtime.receipts)
        message = PROMPTS["sqlact_result"].replace("{state}", "" if written else PROMPTS["sqlact_no_write"]).replace("{result}", text)
        if relation is not None and relation.data.num_rows == 0:
            message += "\n" + PROMPTS["sqlact_empty_note"] + "\n"
    elif kind == "empty_step":
        message = PROMPTS["sqlact_empty_step"].replace("{evidence}", text).replace("{note}", PROMPTS["sqlact_empty_note"])
    elif kind == "unverified_empty":
        message = PROMPTS["sqlact_unverified_empty"].replace("{evidence}", text)
    elif kind == "failed":
        message = PROMPTS["sqlact_failed"].replace("{evidence}", text)
    else:  # the engine's other triggers: a near-miss literal, an empty or refused write, a SQL error
        template = PROMPTS["sql_error_repair"] if kind == "sql_error" else PROMPTS.get(f"{kind}_repair", PROMPTS["sql_repair"])
        message = template.replace("{evidence}", text) + "\n" + PROMPTS["sqlact_after_failure"]
    if first and kind not in SQL_COULD_NOT_RUN:
        message = message.rstrip("\n") + "\n\n" + PROMPTS["sqlact_answer_rules"].replace("{rules}", agent._answer_rules())
        message += "\n" + PROMPTS["sqlact_page_rules"]
    if turn:
        limit = agent.sqlact_turns
        header = PROMPTS["sqlact_last_turn" if turn >= limit else "sqlact_turn"]
        message = header.replace("{turn}", str(turn)).replace("{turns}", str(limit)) + "\n\n" + message
    done = writes(agent.runtime, shown)
    return message + ("\n\n" + done if done else "")


def next_action(agent, message) -> Reply:
    """One planner turn: show the outcome, read the reply. A reply that cannot be used is asked for again (three tries)."""
    context = agent.context
    history = list(getattr(agent, "_planning_history", []))
    prompt = message
    for attempt in range(3):
        response = agent._stage_llm("repair").generate(
            prompt=prompt, system_prompt=getattr(agent, "_planning_system", None),
            history_messages=history, cache_conversation=True,
        )
        history.extend([("user", prompt), ("assistant", response)])
        agent._planning_history = history
        response, page = split_page(response)      # the page a final reply names
        fenced = SQL_START.search(response)
        answer, result = split_answer(response), RESULT_MARK.search(response)
        ending = None
        if answer is not None:
            ending = Reply(answer=answer[1], page=page)
        elif result:
            ending = Reply(answer=RESULT, page=page)
        elif page:
            ending = Reply(answer=page, page=page)   # a page alone ends the task: its address is the answer
        # SQL followed by the task's end in one reply (SQL, then the answer, [RESULT] or a page): the SQL is the
        # task's last action. It runs first; a write must not be lost because its report came with it. SQL written
        # after the answer began is part of the answer's text.
        ends_at = answer[0] if answer is not None else result.start() if result else None
        closes = fenced is not None and (ends_at > fenced.start() if ends_at is not None else page is not None)
        if answer is not None and not closes:
            return ending
        if "[AMBIGUOUS_OR_UNFEASIBLE_REQUEST]" in response:
            return Reply(answer="N/A")
        if not fenced and "[ACCEPT_EMPTY]" in response:
            return Reply(accept_empty=True)
        if not fenced and ending is not None:
            return ending
        sqls = []
        try:
            sqls = agent._sql_blocks(response)
            plans = agent._compile_plans(sqls)
        except CompileError as exc:
            if closes and ending is not None:
                return ending                      # that SQL cannot run (a comment, a placeholder): the end stands
            print(f"Rejected action (attempt {attempt + 1}): {exc}")
            context.record("sqlact_rejected", attempt=attempt + 1, error=str(exc))
            prompt = PROMPTS["sqlact_retry"].replace("{error}", str(exc))
            continue
        for sql in sqls:
            print(f"Next SQL:\n```sql\n{sql}\n```")
        if closes:
            then = ending.answer if answer is not None else RESULT       # with [RESULT] or a page alone: its result
            return Reply(plans=plans, sql=sqls, page=page, last=True, then=then)
        return Reply(plans=plans, sql=sqls)
    raise CompileError("The planner sent no usable action in three tries")


def run(agent, plans):
    """Run the loop from the first planned action. Returns (relation, plans, answer, page).

    relation and plans belong to the last SQL that ran to completion (None when none did). answer is the planner's
    text, RESULT for the last result as it is, or None when the turns ran out with a result on the table (the
    caller's answer step then writes the answer, as without the loop). page is the address the planner's final
    reply named for the browser to end on, or None.
    """
    context, runtime = agent.context, agent.runtime
    limit = agent.sqlact_turns
    turn, last, first, stand, stand_page, closing = 1, None, True, False, None, None
    while True:
        if turn >= limit:
            # The last allowed action runs to completion: its result stands, empty or not.
            runtime.repair_near_misses = runtime.repair_empty = False
        failure = None
        try:
            relation = runtime.execute(plans)
            last = (relation, plans)
            if stand:
                return relation, plans, None, stand_page
            if closing is not None:
                # The planner sent this SQL together with the task's end: it was the task's last action, and the
                # task ends as that reply said, without another turn.
                context.record("sqlact_outcome", turn=turn, kind="result", statements=0, last_action=True)
                return relation, plans, closing[0], closing[1]
            kind, text = "result", results_text(agent, list(getattr(runtime, "statement_results", None) or [relation]))
            if any(entry["rows"] == 0 for entry in runtime.step_log):
                text += "\nSteps:\n" + steps(runtime)
        except RepairableEmpty as exc:
            failure, kind, text = exc, exc.kind, exc.evidence
        except LocalSQLError as exc:
            failure, kind, text = exc, "sql_error", str(exc)
        except ExecutionError as exc:
            if "deadline" in str(exc).casefold() or any(r.get("status") == "unknown" for r in runtime.receipts):
                raise   # out of time, or a write whose effect is not known: nothing more to try
            failure = exc
            kind = "unverified_empty" if getattr(exc, "unverified_empty", False) else "failed"
            text = str(exc)[:1500] + ("\nSteps that ran before it:\n" + steps(runtime) if runtime.step_log else "")
        done = list(getattr(runtime, "statement_results", None) or [])
        if failure is not None and done:
            # A later statement of the action failed: the statements before it ran, and their results are shown.
            text += (
                f"\n\nThe {len(done)} statement{'s' if len(done) != 1 else ''} of this action before it ran. "
                f"{'Their results' if len(done) != 1 else 'Its result'}:\n{results_text(agent, done)}"
            )
        context.record("sqlact_outcome", turn=turn, kind=kind, statements=len(done))
        if turn >= limit:
            if failure is not None:
                raise failure
            return relation, plans, None, None
        turn += 1
        print(f"Outcome shown to the planner ({kind}):\n{text}")
        shown = relation if failure is None else None
        reply = next_action(agent, observe(agent, kind, text, first, turn, shown, done))
        first = first and kind in SQL_COULD_NOT_RUN      # the rules have been shown once the SQL ran
        context.record(
            "sqlact_turn", turn=turn,
            reply="sql" if reply.plans else "accept_empty" if reply.accept_empty
            else "result" if reply.answer is RESULT else "answer",
        )
        if reply.accept_empty:
            runtime.reader.trust_empty = True
        elif reply.answer is RESULT:
            if failure is None:
                return relation, plans, RESULT, reply.page
            if kind in ("literal", "empty_step"):
                # The planner stands by its SQL: the empty lookup is the website's answer, so the SQL runs on
                # and the answer step writes the answer for its result (N/A, 0 or an empty list).
                runtime.repair_near_misses = runtime.repair_empty = False
                stand, stand_page = True, reply.page
            else:
                raise failure
        elif reply.answer is not None:
            done = (relation, plans) if failure is None else (last or (None, plans))
            return (*done, reply.answer, reply.page)
        else:
            plans = reply.plans
        closing = (reply.then, reply.page) if (reply.plans and reply.last) else None   # its failure is shown as usual
        runtime.reset()
