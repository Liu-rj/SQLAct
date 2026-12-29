"""The agent: the first plan and its rewrite, then the SQLAct loop (sqlact/sqlact.py) around the SQL runtime."""

import decimal
import difflib
import json
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import duckdb
import numpy as np
import pandas as pd
import sqlglot

from .prompt import PROMPTS
from .llm import LLM
from .sql.catalog import Catalog
from .sql.compiler import compile_agent_sql, CompileError, DIALECT
from .sql.config_loader import load_exploration_config, get_user_context
from .sql.contracts import (
    ExecutionContext,
    ExecutionIncomplete,
    IncompleteRead,
    UnsupportedRead,
)
from .sql.rewrite_guard import rewrite_meaning_changes
from .sql.write_limits import check_rewrite_keeps_write_limits
from .sql.udf import SemanticBackend, register_semantic_functions
from .env import MaxStepsExceededError, TrajectoryTerminatedError
from runner_utils.llm_config import AGENT_STAGES, LLMConfig

MAX_SYNTHESIS_INPUT_CHARS = 12_000
# A result of at most this many rows is a few records (a README, a description),
# not a listing: the answer step reads it even past MAX_SYNTHESIS_INPUT_CHARS,
# with its longest cells cut so that the cells fit in MAX_SYNTHESIS_TEXT_CHARS
# (otherwise the whole text is returned as the answer).
MAX_SYNTHESIS_TEXT_ROWS = 5
MAX_SYNTHESIS_TEXT_CHARS = 60_000

# A number printed with binary-float noise, such as 96.40000000000002 or
# 45.279999999999994 (SQL that builds text with CAST(... AS VARCHAR)): six or more
# repeated 0s or 9s, then one to three trailing digits, ending the number.
_FLOAT_NOISE = re.compile(r"(?<![\w.])\d+\.\d*?(?:0{6,}|9{6,})\d{1,3}(?!\w|\.\d)")


class Agent:
    # SQLAct (sqlact/sqlact.py): the most turns a task may take, the first plan included.
    sqlact_turns = 10

    def __init__(
        self,
        model: str,
        exploration_config_path: str | None = None,
        llm_config: LLMConfig | None = None,
        stage_configs: dict[str, LLMConfig] | None = None,
        sqlact_turns: int = 10,
    ):
        if not exploration_config_path:
            raise ValueError("Agent requires an exploration_config_path")
        if stage_configs is None or set(stage_configs) != set(AGENT_STAGES):
            raise ValueError(
                "Agent requires explicit configuration for every LLM stage"
            )
        self.llm = LLM(model=model, settings=llm_config)
        self.stage_llms = {
            name: LLM(settings.model, settings=settings, stage=name)
            for name, settings in stage_configs.items()
        }
        self.config = load_exploration_config(exploration_config_path)
        self.catalog = Catalog(self.config)
        self.conn = duckdb.connect()
        self.context = ExecutionContext()
        self.semantic = SemanticBackend(self._stage_llm("semantic"), self.context)
        register_semantic_functions(self.conn, self.semantic)
        self._planning_history = []
        self.sqlact_turns = max(1, int(sqlact_turns))

    def _stage_llm(self, name):
        return getattr(self, "stage_llms", {}).get(name, self.llm)

    def _get_catalog(self):
        if not hasattr(self, "catalog"):
            self.catalog = Catalog(self.config)
        return self.catalog

    def _get_schema(self):
        return self._get_catalog().logical_view()

    @staticmethod
    def _format_page_contexts(contexts):
        return "\n\n".join(
            f"Page {index}\nURL: {page.get('url', '')}\nTitle: {page.get('title', '')}\n"
            f"Current page: {'yes' if page.get('is_current') else 'no'}\nAccessibility tree:\n{page.get('axtree', '')}"
            for index, page in enumerate(contexts, 1)
        )

    def _initial_prompt(self, objective, page_context):
        """Planning prompt as (fixed system message, task message).

        The fixed part (instructions, schema, user context) is the same for every
        task and goes out as a cached system message.
        """
        fixed = PROMPTS["gen_initial_sql_system"].format(
            database_schema=self._get_schema(),
            user_context=get_user_context(self.config),
        )
        fixed += "\n" + PROMPTS["sqlact_protocol"].replace("{turns}", str(self.sqlact_turns))
        prompt = PROMPTS["gen_initial_sql_task"].format(user_task=objective, page_context=page_context)
        if getattr(getattr(self, "context", None), "read_only", False):
            prompt += "\nThis run is read-only. Express the requested information or draft text with SELECT; do not issue website mutations.\n"
        return fixed, prompt

    @staticmethod
    def _sql_blocks(response):
        text = str(response)
        # The reply format: each statement in its own <sql> ... </sql> block. A block the model left open ends where
        # the task's end begins (<answer>, <page>, [RESULT]) or with the reply; a fence written inside a block is
        # dropped.
        tagged = re.findall(r"<sql>(.*?)(?:</sql>|(?=<answer>|<page>|\[RESULT\])|\Z)", text, re.I | re.S)
        if tagged:
            blocks = []
            for block in tagged:
                inner = re.findall(r"```(?:sql)?[ \t]*\n(.*?)```", block, re.I | re.S)
                blocks.extend(inner or [block])
            blocks = [block.strip() for block in blocks if block.strip()]
            if blocks:
                return blocks
        # Fallback for a reply without <sql> tags: fenced ```sql blocks. A block ends at a fence on its own line, so a
        # ``` inside the SQL (a string or regex literal) does not cut it short. Single-line blocks, or a reply that
        # mixes styles (a block start caught inside a block), are matched up to the next fence.
        blocks = re.findall(r"```sql[ \t]*\n(.*?)^[ \t]*```[ \t]*$", text, re.I | re.S | re.M)
        if not blocks or any(re.search(r"^[ \t]*```sql", block, re.I | re.M) for block in blocks):
            blocks = re.findall(r"```sql\s*(.*?)```", text, re.I | re.S)
        if not blocks:
            raise CompileError("response contained no <sql> ... </sql> block; put each SQL statement in its own block")
        return [block.strip() for block in blocks if block.strip()]

    def _gen_initial_sql(self, objective, page_context):
        system, prompt = self._initial_prompt(objective, page_context)
        self._planning_system = system
        history = []
        for attempt in range(3):
            response = self._stage_llm("initial_sql").generate(
                prompt=prompt, system_prompt=system, history_messages=history,
                cache_conversation=True,
            )
            history.extend([("user", prompt), ("assistant", response)])
            self._planning_history = list(history)
            if "[AMBIGUOUS_OR_UNFEASIBLE_REQUEST]" in response:
                self._decline_reason = response
                return []
            try:
                sqls = self._sql_blocks(response)
                for sql in sqls:
                    print(f"Generated SQL:\n```sql\n{sql}\n```")
                return sqls
            except CompileError as exc:
                prompt = str(exc)
        raise CompileError("Initial SQL generation exhausted retries")

    def _rewrite_sql(self, objective, page_context, sqls):
        history = list(getattr(self, "_planning_history", []))
        system = getattr(self, "_planning_system", None)
        if not history:
            system, task = self._initial_prompt(objective, page_context)
            self._planning_system = system
            history = [
                ("user", task),
                ("assistant", "\n".join("<sql>\n" + sql + "\n</sql>" for sql in sqls)),
            ]
        prompt = PROMPTS["sql_rewrite"]
        error = None
        # The latest rewrite that compiled but loosened a write's LIMIT. If no attempt
        # keeps the limit, it runs as it would without the check, so the check never
        # fails a task by itself.
        loosened = None
        # The first compiled rewrite that changed the draft's meaning. It gets one
        # more attempt with the findings; if that does no better it runs, so this
        # check never fails a task by itself either.
        flagged = None
        for attempt in range(3):
            response = self._stage_llm("rewrite").generate(
                prompt=prompt, system_prompt=system, history_messages=history,
                cache_conversation=True,
            )
            history.extend([("user", prompt), ("assistant", response)])
            rewritten = []
            try:
                rewritten = self._sql_blocks(response)
                plans = self._compile_plans(rewritten)
                try:
                    check_rewrite_keeps_write_limits(sqls, rewritten)
                except CompileError:
                    loosened = (rewritten, plans, list(history))
                    raise
                issues = rewrite_meaning_changes(sqls, rewritten, self._guard_schema())
                if issues:
                    context = getattr(self, "context", None)
                    if context:
                        context.record("rewrite_meaning_changed", attempt=attempt + 1, issues=issues)
                    findings = "\n".join(f"- {issue}" for issue in issues)
                    print(f"Rewrite changes the draft's meaning (attempt {attempt + 1}):\n{findings}")
                    if flagged is None:
                        flagged = (rewritten, plans, list(history), issues)
                        prompt = PROMPTS["sql_rewrite_meaning"].replace("{issues}", findings)
                        continue
                    if len(issues) > len(flagged[3]):
                        rewritten, plans, history = flagged[0], flagged[1], flagged[2]
                self._validated_plans = plans
                for sql in rewritten:
                    print(f"Transformed SQL:\n```sql\n{sql}\n```")
                self._planning_history = history
                return rewritten
            except CompileError as exc:
                error = exc
                print(f"Rejected rewrite (attempt {attempt + 1}): {exc}")
                for sql in rewritten:
                    print(f"```sql\n{sql}\n```")
                context = getattr(self, "context", None)
                if context:
                    context.record("rewrite_rejected", attempt=attempt + 1, error=str(exc))
                prompt = (
                    "Compilation failed. Preserve the original task and repair the SQL.\n"
                    + str(exc)
                )
        if flagged:
            rewritten, self._validated_plans, self._planning_history, _ = flagged
            print("The retry after the meaning check did not compile; using the first rewrite.")
            for sql in rewritten:
                print(f"Transformed SQL:\n```sql\n{sql}\n```")
            return rewritten
        if loosened:
            rewritten, self._validated_plans, self._planning_history = loosened
            print("No rewrite kept the write LIMIT; using the last one that compiled.")
            for sql in rewritten:
                print(f"Transformed SQL:\n```sql\n{sql}\n```")
            return rewritten
        raise CompileError(f"Rewrite validation exhausted retries: {error}")

    def _guard_schema(self):
        """Column names per Web table, for the rewrite check's column resolution."""
        schema = getattr(self, "_rewrite_guard_schema", None)
        if schema is None:
            try:
                catalog = self._get_catalog()
                schema = {
                    table: {column: "VARCHAR" for column in catalog.column_types(table)}
                    for table in catalog.tables
                }
            except Exception:
                schema = {}
            self._rewrite_guard_schema = schema
        return schema

    def _repair_page_urls(self, sql):
        """Correct an open page's URL that the planner mistyped while copying it.

        A quoted URL that appears nowhere in the page context but nearly equals
        an open page's URL (same origin and query, path at least 90% similar)
        is a transcription slip, so it is replaced by that page's exact URL.
        """
        pages = getattr(self, "_page_urls", None) or []
        text = getattr(self, "_page_context_text", "")

        def fix(match):
            literal = match.group(1).replace("''", "'")
            if not literal.startswith(("http://", "https://")) or literal in pages or literal in text:
                return match.group(0)
            written = urlsplit(literal)
            best, score = None, 0.0
            for url in pages:
                page = urlsplit(url)
                if (page.scheme, page.netloc, page.query) != (written.scheme, written.netloc, written.query):
                    continue
                ratio = difflib.SequenceMatcher(None, written.path, page.path).ratio()
                if ratio > score:
                    best, score = url, ratio
            if best is None or score < 0.9:
                return match.group(0)
            context = getattr(self, "context", None)
            if context is not None:
                context.record("page_url_repaired", written=literal, page_url=best)
            return "'" + best.replace("'", "''") + "'"

        return re.sub(r"'((?:[^']|'')*)'", fix, sql) if pages else sql

    def _compile_plans(self, sqls):
        sqls = [self._repair_page_urls(sql) for sql in sqls]
        plans = compile_agent_sql(sqls, self._get_catalog())
        if getattr(getattr(self, "context", None), "read_only", False) and any(
            step.route in ("web_insert", "web_update", "web_delete")
            for plan in plans
            for step in plan.steps
        ):
            raise CompileError("This is a read-only task; return a SELECT plan")
        return plans

    @staticmethod
    def _confirmed_write_landing(result):
        """The one landing URL of a write-receipt result whose receipts are all confirmed, else None."""
        if not {"status", "operation", "landing_url"} <= set(result.columns) or result.empty:
            return None
        if (result["status"] != "confirmed").any():
            return None
        urls = {u.strip() for u in result["landing_url"] if isinstance(u, str) and u.strip()}
        return urls.pop() if len(urls) == 1 else None

    def _goto_final(self, env, url, current_url):
        context = getattr(self, "context", None)
        if url is None or url == current_url:
            return False
        if context:
            context.record("navigation_start", url=url)
        try:
            if callable(getattr(env, "navigate_final", None)):
                env.navigate_final(url)
            else:
                env.step(f"goto [{url}] [0]")
        except Exception as exc:
            # The SQL answer stands without the landing page; a failed goto must
            # not discard it.
            if context:
                context.record(
                    "navigation_error", url=url, error=f"{type(exc).__name__}: {exc}"[:500]
                )
            return False
        if context:
            context.record("navigation_complete", url=url)
        return True

    def _wrote_page_state(self) -> bool:
        """Whether a write this task made keeps its state in the open page."""
        catalog = getattr(self, "catalog", None)
        if catalog is None and hasattr(self, "config"):
            catalog = self._get_catalog()
        tables = catalog.tables if catalog is not None else {}
        for event in getattr(getattr(self, "context", None), "trace", []):
            if event.get("phase") != "mutation_start":
                continue
            spec = tables.get(event.get("table"), {}).get(str(event.get("operation", "")).lower(), {})
            if spec.get("stays_on_page"):
                return True
        return False

    @staticmethod
    def _format_final_answer(result, cell_chars=None) -> str:
        """Serialize a final result without truncation or line wrapping.

        Multi-row results serialize as one "{col: value, ...}" line per row
        with raw, unescaped values so long verbatim text (review sentences,
        descriptions) stays contiguous and quote characters survive:
        pandas to_string wraps wide tables across physical lines, and JSON
        escaping rewrites embedded double quotes — both silently break
        verbatim matching against the raw evidence.

        cell_chars, when given, cuts each longer value to that many
        characters followed by a marker that says how much was left out
        (only for the answer step's input; the answer itself is never cut).
        """
        def value(v):
            text = Agent._format_value(v)
            if cell_chars is not None and len(text) > cell_chars:
                text = f"{text[:cell_chars]} [... {len(text) - cell_chars} more characters not shown]"
            return text

        if isinstance(result, pd.DataFrame):
            if result.shape == (1, 1):
                return value(result.iloc[0, 0])
            return "\n".join(
                "{" + ", ".join(f"{k}: {value(v)}" for k, v in record.items()) + "}"
                for record in result.to_dict("records")
            )
        return str(result)

    @staticmethod
    def _format_value(value) -> str:
        """Render binary-float sums such as 32.410000000000004 as 32.41.

        Rounding to 9 decimals removes representation noise only; computed
        values like 359.546 keep their precision. Numbers inside text cells
        get the same cleaning (_clean_float_noise).
        """
        if isinstance(value, float) and math.isfinite(value):
            if value.is_integer():
                return str(int(value))
            return format(round(value, 9), "f").rstrip("0").rstrip(".")
        return Agent._clean_float_noise(str(value))

    @staticmethod
    def _clean_float_noise(text: str) -> str:
        """Round numbers that carry binary-float noise inside text, e.g. "[96.40000000000002, 64.12]".

        Only a number of 16 or more significant digits is noise: any decimal
        of at most 15 significant digits survives a round trip through a
        double unchanged, so shorter numbers (prices like 0.10, 1.0000001)
        are exactly what the website or the SQL wrote. Integers, IDs and
        SKUs have no decimal point and are never touched.
        """
        def clean(match):
            number = match.group(0)
            if len(number.replace(".", "").lstrip("0")) < 16:
                return number
            return Agent._format_value(float(number))

        return _FLOAT_NOISE.sub(clean, text)

    @staticmethod
    def _cell_cap(lengths, budget):
        """The longest cell that keeps the cells within budget characters, or None when all fit.

        Shorter cells stay whole; the long ones share what is left equally.
        """
        remaining, count = budget, len(lengths)
        for length in sorted(lengths):
            share = remaining // count
            if length > share:
                return share
            remaining -= length
            count -= 1
        return None

    @staticmethod
    def _is_numeric_scalar(result) -> bool:
        if not isinstance(result, pd.DataFrame) or result.shape != (1, 1):
            return False
        value = result.iloc[0, 0]
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, decimal.Decimal, np.integer, np.floating)
        ):
            return False
        return not pd.isna(value)

    def _answer_catalog_lines(self):
        try:
            return self._get_catalog().logical_view().splitlines()
        except Exception:
            return []

    def _answer_site_facts(self) -> str:
        """The catalog's site notes, the same for every task of a run.

        They go into the answer step's fixed system prompt, so they are cached
        with it; the answer step reads them when it decides which reading of
        the task a result column answers (what a status or an amount includes).
        """
        if not hasattr(self, "_answer_site_facts_text"):
            lines = self._answer_catalog_lines()
            text = ""
            if "Site notes:" in lines:
                start = lines.index("Site notes:") + 1
                end = next(
                    (k for k in range(start, len(lines)) if lines[k].startswith("CREATE TABLE")),
                    len(lines),
                )
                text = "\n".join(lines[start:end])
            self._answer_site_facts_text = text
        return self._answer_site_facts_text

    def _answer_table_facts(self, sql_text: str) -> str:
        """The catalog notes of the tables the executed SQL reads."""
        try:
            names = {
                table.name
                for statement in sqlglot.parse(sql_text or "", read=DIALECT)
                if statement is not None
                for table in statement.find_all(sqlglot.exp.Table)
            }
        except Exception:
            return ""
        blocks, current = [], None
        for line in self._answer_catalog_lines():
            match = re.match(r"^Table (\w+):", line)
            if match:
                current = match.group(1) if match.group(1) in names else None
            elif re.match(r"^\S", line):
                current = None
            if current:
                blocks.append(line)
        return "\n".join(blocks)

    @staticmethod
    def _answer_rules() -> str:
        """The answer prompt's rules, repeated in the task message after the result.

        There they stand next to the task. The fixed system prompt keeps them as
        well, so its cached prefix is unchanged.
        """
        text = PROMPTS["final_answer"]
        return text[text.index("Rules:\n") + len("Rules:\n"):].rstrip()

    def _synthesize_answer(self, objective: str, result, sql_text: str = "") -> str:
        """Produce the final task-facing answer text.

        The LLM writes the requested answer; raw rows are saved in the outcome artifact. Empty results
        synthesize to N/A when the queried entity appears absent, and to 0
        for amount/count measurements over an empty set.
        """
        if not isinstance(result, pd.DataFrame):
            return self._clean_float_noise(str(result))

        mechanical = self._format_final_answer(result)
        # An aggregate over no rows (e.g. SUM of nothing) yields only NULLs;
        # the empty-result rule (0 for amounts, else N/A) applies to it.
        empty = result.empty or bool(result.isna().to_numpy().all())
        if self._is_numeric_scalar(result):
            # A single computed number is already the answer; prose synthesis
            # only risks reformatting it (for example 0 as "$0.0").
            return mechanical
        payload = "(empty result)" if empty else mechanical
        if not empty and len(mechanical) > MAX_SYNTHESIS_INPUT_CHARS:
            if len(result) > MAX_SYNTHESIS_TEXT_ROWS:
                # Sending a complete large listing through a prose model adds
                # latency and can exceed provider context limits.  The mechanical
                # form is already lossless and is the answer for extraction/list
                # tasks, so return it directly.
                return mechanical
            # A few records with long text: the answer is usually a part of
            # it (a command in a README), so the answer step reads the rows,
            # their longest cells cut to fit when they are longer still.
            cap = self._cell_cap(
                [len(self._format_value(v)) for row in result.to_dict("records") for v in row.values()],
                MAX_SYNTHESIS_TEXT_CHARS,
            )
            payload = self._format_final_answer(result, cell_chars=cap)
        site = self._answer_site_facts()
        system_prompt = PROMPTS["final_answer"] + (
            f"Facts about the website the result comes from:\n{site}\n\n" if site else ""
        )
        facts = self._answer_table_facts(sql_text)
        prompt = (
            f"Task: {objective}\n"
            f"Executed query:\n{sql_text or '(none)'}\n"
            + (f"Catalog facts the query was written against:\n{facts}\n" if facts else "")
            + f"Result:\n{payload}\n\n"
            + f"Rules (repeated from the instructions):\n{self._answer_rules()}\n\n"
            "Final answer:"
        )
        try:
            synthesized = self._stage_llm("answer").generate(
                prompt=prompt, system_prompt=system_prompt
            ).strip()
        except Exception:
            synthesized = ""

        if not synthesized:
            return "N/A" if empty else mechanical
        # Numbers in the answer get the same cleaning as the result's cells.
        synthesized = self._clean_float_noise(synthesized)
        if empty:
            return synthesized
        if synthesized.strip().casefold() == mechanical.strip().casefold():
            return synthesized
        return synthesized

    def _persist_outcome(self, env, status, result=None, error=None):
        context = getattr(self, "context", ExecutionContext())
        runtime = getattr(self, "runtime", None)
        outcome = {
            "status": status,
            "error": error,
            "trace": context.trace,
            "mutation_receipts": runtime.receipts if runtime else [],
            "result_rows": result.to_dict("records")
            if isinstance(result, pd.DataFrame)
            else result,
        }
        context.outcome = outcome
        env.agent_outcome = outcome
        artifact = getattr(env, "artifact_dir", None)
        if artifact and not getattr(env, "defer_artifacts", False):
            destination = Path(artifact).parent / "agent_outcome.json"
            destination.write_text(
                json.dumps(outcome, ensure_ascii=False, indent=2, default=str)
            )

    def act(self, objective: str, env) -> Any:
        try:
            return self._act(objective, env)
        except (Exception, MaxStepsExceededError, TrajectoryTerminatedError) as exc:
            receipts = getattr(getattr(self, "runtime", None), "receipts", [])
            state = (
                "incomplete"
                if isinstance(exc, ExecutionIncomplete)
                else "mutation_unknown"
                if any(r["status"] == "unknown" for r in receipts)
                else "incomplete"
                if isinstance(exc, (IncompleteRead, MaxStepsExceededError))
                else "unsupported"
                if isinstance(exc, UnsupportedRead)
                else "failed"
            )
            self._persist_outcome(
                env, state, result=getattr(self, "_sql_result", None), error=str(exc)
            )
            env.stop_with_answer("N/A")
            return f"Execution failed: {exc}"

    def save_artifacts(self, env):
        """Save final output after the runner has frozen agent latency."""
        artifact = getattr(env, "artifact_dir", None)
        if not artifact:
            return
        destination = Path(artifact).parent
        if hasattr(env, "save_artifacts"):
            env.save_artifacts()
        outcome = getattr(env, "agent_outcome", None)
        if outcome is not None:
            (destination / "agent_outcome.json").write_text(
                json.dumps(outcome, ensure_ascii=False, indent=2, default=str))
        (destination / "execution_trace.jsonl").write_text("".join(
            json.dumps(event, ensure_ascii=False, default=str) + "\n"
            for event in self.context.trace))
        relation = getattr(self, "_final_relation", None)
        if relation is not None:
            import pyarrow as pa
            with pa.OSFile(str(destination / "sql_result.arrow"), "wb") as sink:
                with pa.ipc.new_file(sink, relation.data.schema) as writer:
                    writer.write_table(relation.data)

    def _act_in_turns(self, objective, env, plans, artifact):
        """SQLAct: the planner sees each action's outcome and ends the task with its answer (sqlact/sqlact.py)."""
        from . import sqlact

        relation, plans, answer, page = sqlact.run(self, plans)
        result = relation.dataframe() if relation is not None else pd.DataFrame()
        if relation is not None:
            self._final_relation, self._result_navigation = relation, relation.navigation
            if artifact and not getattr(env, "defer_artifacts", False):
                import pyarrow as pa

                with pa.OSFile(str(Path(artifact).parent / "sql_result.arrow"), "wb") as sink:
                    with pa.ipc.new_file(sink, relation.data.schema) as writer:
                        writer.write_table(relation.data)
        self._sql_result = result
        self.context.record("sql_complete", rows=len(result))
        sql_text = "\n\n".join(p.sql for p in plans)
        if answer is None:
            # The turns ran out with a result on the table: the answer step writes the answer, as without the loop.
            answer = self._synthesize_answer(objective, result, sql_text)
        else:
            if answer is sqlact.RESULT:
                if result.empty:
                    answer = "N/A"
                elif result.shape[1] == 1:
                    # A one-column result is a list: one value per line, without the column's name.
                    answer = "\n".join(self._format_value(v) for v in result.iloc[:, 0])
                else:
                    answer = self._format_final_answer(result)
            answer = self._clean_float_noise(str(answer))
        self._end_on_page(env, result, answer, page)
        self._persist_outcome(env, "success", result=result)
        env.step(f"stop [{answer}]")
        return answer

    def _site_address(self, url) -> bool:
        """Whether url is a page address on one of the task's websites (the config's sites and the start pages)."""
        if not isinstance(url, str) or not re.fullmatch(r"https?://\S+", url):
            return False
        config = getattr(self, "config", None) or {}
        base = config.get("base_url")
        known = [*(base if isinstance(base, (list, tuple)) else [base]),
                 *[table.get("start_url") for table in (config.get("tables") or {}).values()],
                 *getattr(self, "_page_urls", [])]
        hosts = {urlsplit(v).netloc.lower() for v in known if isinstance(v, str) and v.startswith(("http://", "https://"))}
        return urlsplit(url).netloc.lower() in hosts

    def _end_on_page(self, env, result, answer, named):
        """SQLAct: the page the browser ends on, decided without a model call.

        A task that wrote ends on the page its write landed on, as before. Otherwise the browser goes to the page
        the planner's final reply named (<page>), or to the page its answer is when the answer is nothing but one
        page address; without either it stays where it is.
        """
        get_url = getattr(env, "get_url", None)
        current = get_url() if callable(get_url) else ""
        context = getattr(self, "context", None)

        def decide(rule, url, **more):
            if context:
                context.record("navigation_decision", rule=rule, selected_url=url, current_url=current, **more)
            return self._goto_final(env, url, current)

        landing = self._last_write_landing()
        if landing and self._confirmed_write_landing(result) is None:
            # The task wrote something and then read: it still ends on the page its write landed on.
            return decide("write_landing", landing)
        if self._wrote_page_state():
            # A form draft lives in the open page; navigating would discard it.
            return False
        landing = self._confirmed_write_landing(result)
        if landing:
            return decide("write_landing", landing)
        if named and self._site_address(named):
            return decide("named_page", named)
        only = str(answer).strip().strip("`<>").strip()
        if self._site_address(only):
            return decide("answer_is_page", only, **({"rejected_page": named} if named else {}))
        return decide("stay", None, **({"rejected_page": named} if named else {}))

    def _last_write_landing(self):
        """The landing page of the task's last confirmed write, if it has one."""
        for receipt in reversed(self.context.mutation_receipts):
            url = receipt.get("landing_url")
            if receipt.get("status") == "confirmed" and isinstance(url, str) and url.strip():
                return url.strip()
        return None

    def _act(self, objective, env):
        from .sql.runtime import Runtime

        if not hasattr(self, "context"):
            self.context = ExecutionContext()
        self.context.deadline = getattr(env, "task_deadline", None)
        self.context.read_only = bool(getattr(env, "read_only", False))

        def before_evaluation():
            if self.context.outcome is None:
                self._persist_outcome(
                    env,
                    "incomplete",
                    error="Browser terminated before SQL runtime completion",
                )

        env.before_evaluation = before_evaluation
        artifact = getattr(env, "artifact_dir", None)
        if artifact and not getattr(env, "defer_artifacts", False):
            self.context.trace_path = str(
                Path(artifact).parent / "execution_trace.jsonl"
            )
        if hasattr(self.llm, "context"):
            self.llm.context = self.context
        for llm in getattr(self, "stage_llms", {}).values():
            llm.context = self.context
        contexts = env.get_page_contexts()
        page_context = self._format_page_contexts(contexts)
        self._page_urls = [page["url"] for page in contexts if page.get("url")]
        self._page_context_text = page_context
        initial = self._gen_initial_sql(objective, page_context)
        if not initial:
            self._persist_outcome(
                env,
                "unsupported",
                error=getattr(self, "_decline_reason", "No feasible SQL"),
            )
            env.stop_with_answer("N/A")
            return "There is no feasible answer."
        rewritten = self._rewrite_sql(objective, page_context, initial)
        plans = getattr(self, "_validated_plans", None) or self._compile_plans(rewritten)
        self.runtime = Runtime(
            self._get_catalog(),
            self.conn,
            env,
            self.context,
            objective=objective,
        )
        return self._act_in_turns(objective, env, plans, artifact)
