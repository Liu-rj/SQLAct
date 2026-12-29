"""Schedule validated SQL using common read, relation and mutation boundaries."""

from __future__ import annotations

import json

from sqlglot import exp

from .compiler import physical_tables
from .contracts import (
    ExecutionError,
    ExecutionIncomplete,
    ExecutionResult,
    IncompleteRead,
)
from .endpoint_executor import EndpointSession
from .endpoint_reader import EndpointReader
from .mutation import prepare_mutation, execute_mutation
from .read_planner import plan_read
from .relational import execute_local, replay_read
from .repair import RepairableEmpty, evidence_text, looks_up_named_value, near_misses


class Runtime:
    def __init__(
        self,
        catalog,
        conn,
        env,
        context,
        *,
        objective="",
    ):
        self.catalog = catalog
        self.conn = conn
        self.env = env
        self.context = context
        self.objective = objective
        self.reader = EndpointReader(context)
        fallback = catalog.config.get("base_url") or next(
            (
                x.get("start_url", "")
                for x in catalog.tables.values()
                if x.get("start_url", "").startswith("http")
            ),
            "",
        )
        self.session = EndpointSession.from_env(env, fallback)
        self.session.context = context
        self.session.navigation_resolver = self.resolve_navigation
        self.receipts = context.mutation_receipts
        # Off once the agent stands by its SQL after a look-up that found nothing.
        self.repair_near_misses = True
        # A step that returns no rows, or a write the website refused without changing anything, is shown to the
        # agent with the evidence (RepairableEmpty "empty_step" / "refused_write"). Off once the agent stands by
        # its SQL, and on a task's last turn: the result then stands, empty or not.
        self.repair_empty = True
        # Rows the website has confirmed as written in this task, by the action that wrote them: (table,
        # operation, target, values) -> (receipt, action). A later action that asks for the same row again does
        # not send it (SQLAct runs several actions per task); repeats inside one action are the plan's own.
        self.written = {}
        self.action = -1
        self.reset()

    def reset(self):
        """Forget relations before re-executing revised SQL.

        The HTTP session (and its response cache) is kept, so unchanged reads
        are replayed without fetching pages again.
        """
        self.action += 1
        self.relations = {}
        # The result of each statement this action has completed, in order (SQLAct shows the planner every one).
        self.statement_results = []
        self.insert_outcomes = {}
        self.step_log = []
        self.step_inputs = {}
        self.steps = {}
        self._last_candidates = None

    def resolve_navigation(self, source, value):
        query = (
            exp.select(source["column"], source.get("url_column", "page_url"))
            .from_(source["table"])
            .where(
                exp.EQ(this=exp.column(source["column"]), expression=exp.convert(value))
            )
        )
        previous = self.session.navigation_source
        previous_inputs = self.session.navigation_inputs
        try:
            relation = self.read(source["table"], query)
            return list(
                dict.fromkeys(
                    v
                    for v in relation.data.column(
                        source.get("url_column", "page_url")
                    ).to_pylist()
                    if v
                )
            )
        finally:
            self.session.navigation_source = previous
            self.session.navigation_inputs = previous_inputs

    def read(self, table, ast):
        self.context.remaining()
        self.session.sync_cookies(self.env)
        self.context.record("read_start", table=table)
        plan = plan_read(table, ast, self.catalog, self.conn)
        self.session.navigation_source = (
            self.catalog.tables[table].get("endpoint_read") or {}
        ).get("navigation_source")
        self.session.navigation_inputs = None
        if self.session.navigation_source:
            inputs = []
            for subquery in ast.find_all(exp.Subquery):
                refs = physical_tables(subquery.this)
                if refs and all(
                    ref.name.casefold() in {name.casefold() for name in self.relations}
                    for ref in refs
                ):
                    inputs.extend(
                        execute_local(
                            self.conn, subquery.this, self.relations
                        ).navigation
                    )
            scoped_rows = [
                item for item in inputs if item.get("urls") and item.get("row")
            ]
            if scoped_rows:
                self.session.navigation_inputs = scoped_rows
        outcome = self.reader.execute_read(plan, self.catalog, self.conn, self.session)
        if outcome.status != "complete":
            raise IncompleteRead(str(outcome.diagnostics))
        self._last_candidates = outcome.relation
        relation = replay_read(self.conn, plan, outcome.relation)
        self.session.remember_relation_navigation(relation.navigation)
        self.context.record("read_complete", table=table, rows=relation.data.num_rows)
        return relation

    def execute(self, plans):
        if self.context.read_only and any(
            step.route in ("web_insert", "web_update", "web_delete")
            for plan in plans
            for step in plan.steps
        ):
            raise ExecutionError("A read-only run cannot execute SQL mutations")
        result = None
        for plan in plans:
            # SQL CTE scope ends at each statement. Keep relation metadata for
            # navigation but never silently let a following statement bind it.
            registered = []
            try:
                for step in plan.steps:
                    self.context.remaining()
                    print(f"[{step.name}] route={step.route}\n{step.sql}")
                    self.context.record("step_start", name=step.name, route=step.route)
                    if step.route == "web_select":
                        self._last_candidates = None
                        result = self.read(step.table, step.ast)
                        inputs = (
                            {step.table: self._last_candidates}
                            if self._last_candidates is not None
                            else {}
                        )
                    elif step.route == "duckdb":
                        result = execute_local(self.conn, step.ast, self.relations)
                        self.session.remember_relation_navigation(result.navigation)
                        inputs = {
                            name: self.relations[name]
                            for ref in physical_tables(step.ast)
                            for name in self.relations
                            if name.casefold() == ref.name.casefold()
                        }
                    else:
                        cfg = self.catalog.tables[step.table][step.op]
                        source = cfg.get("from")
                        if (
                            step.op == "insert"
                            and source in self.insert_outcomes
                            and not self.insert_outcomes[source]
                        ):
                            outcome = ExecutionResult.from_receipts([])
                        else:
                            batch = prepare_mutation(
                                step, self.conn, self.catalog, self.read
                            )
                            outcome = self._write_once(batch, step)
                        receipts = outcome.relation.data.to_pylist()
                        if not receipts:
                            # Every task write intends an effect; an empty input
                            # means upstream selection found nothing, which must
                            # not be reported as a successful write.
                            counts = {
                                name: self.relations[name].data.num_rows
                                for name in registered
                            }
                            self.context.record(
                                "mutation_empty", name=step.name, upstream_rows=counts
                            )
                            message = (
                                f"Write step {step.name} has no input rows; nothing "
                                f"was written. Upstream step rows: {counts}"
                            )
                            raise RepairableEmpty(
                                "empty_write",
                                message,
                                self._evidence(
                                    f"write step {step.name} received no input rows; "
                                    "nothing was written"
                                ),
                            )
                        if step.op == "insert":
                            self.insert_outcomes[step.table] = self.insert_outcomes.get(
                                step.table, False
                            ) or any(r["status"] == "confirmed" for r in receipts)
                        failed = [r for r in receipts if r["status"] != "confirmed"]
                        if outcome.status != "complete" or failed:
                            if self.repair_empty and self._nothing_written():
                                # The website refused every write so far and nothing changed (e.g. "A file
                                # with this name already exists"): the planner may revise the plan once.
                                refusals = "; ".join(
                                    dict.fromkeys(
                                        str(r.get("evidence") or "")[:300]
                                        for r in failed
                                        if r["status"] == "rejected"
                                    )
                                )
                                trigger = (
                                    f"the website refused write step {step.name} "
                                    f"({step.op.upper()} on {step.table}) and nothing was "
                                    f"changed: {refusals}"
                                )
                                self.context.record("refused_write", name=step.name)
                                raise RepairableEmpty(
                                    "refused_write", trigger, self._evidence(trigger)
                                )
                            raise ExecutionIncomplete(
                                f"Mutation {outcome.status}: {failed}"
                            )
                        result = outcome.relation
                        continue
                    self.relations[step.name] = result
                    if step.name != "final_sql":
                        self.conn.register(step.name, result.data)
                        registered.append(step.name)
                    self.context.record(
                        "step_complete", name=step.name, rows=result.data.num_rows
                    )
                    self._log_step(step, inputs, result)
                    if result.data.num_rows == 0 and not self.receipts and self.repair_near_misses:
                        misses = near_misses(step.ast, inputs, self.conn)
                        if misses:
                            miss = misses[0]
                            trigger = (
                                f"step {step.name} returned no rows: {miss['sql']} "
                                f"matches no row exactly, but similar values exist "
                                f"({', '.join(repr(v) for v in miss['near'])})"
                            )
                            self.context.record(
                                "literal_near_miss", name=step.name, misses=misses
                            )
                            raise RepairableEmpty(
                                "literal", trigger, self._evidence(trigger)
                            )
                        if self.repair_empty and looks_up_named_value(step.ast):
                            trigger = f"step {step.name} returned no rows"
                            self.context.record("empty_step", name=step.name)
                            raise RepairableEmpty(
                                "empty_step", trigger, self._evidence(trigger)
                            )
                self.statement_results.append(result)
            finally:
                for name in registered:
                    self.conn.unregister(name)
        if result is None:
            raise ExecutionError("No execution result")
        return result

    def _write_once(self, batch, step):
        """Send a write's rows, except rows the website already confirmed in this task (their receipts stand)."""
        from .mutation import _sub_batch

        def key(record):
            return json.dumps([batch.table, batch.operation, record[0], record[1]], sort_keys=True, default=str)

        records = list(batch.records())
        earlier = {
            i: self.written[key(r)][0]
            for i, r in enumerate(records)
            if key(r) in self.written and self.written[key(r)][1] < self.action
        }
        todo = [i for i in range(len(records)) if i not in earlier]
        if earlier:
            self.context.record("write_already_confirmed", name=step.name, rows=sorted(earlier))
        outcome = None
        if todo or not earlier:
            # Also a write with no input rows: it returns no receipts, and the caller reports that nothing was written.
            outcome = execute_mutation(
                _sub_batch(batch, todo) if earlier else batch,
                self.catalog, self.session, self.env, self.context,
            )
            for position, receipt in enumerate(outcome.relation.data.to_pylist()):
                index = receipt.get("target_index")
                index = todo[index if isinstance(index, int) and 0 <= index < len(todo) else min(position, len(todo) - 1)]
                if receipt.get("status") == "confirmed":
                    self.written[key(records[index])] = (receipt, self.action)
        if not earlier:
            return outcome
        # Rows confirmed earlier keep their receipts; the rest come from this run.
        receipts = [dict(receipt, target_index=i) for i, receipt in earlier.items()]
        for receipt in outcome.relation.data.to_pylist() if outcome is not None else []:
            receipts.append(dict(receipt, target_index=todo[receipt["target_index"]]))
        return ExecutionResult.from_receipts(sorted(receipts, key=lambda r: r["target_index"]))

    def _nothing_written(self) -> bool:
        """True when the website refused every write receipt so far (none confirmed, none of unknown effect)."""
        statuses = {r.get("status") for r in self.receipts}
        return "rejected" in statuses and statuses <= {"rejected", "not_attempted"}

    def _log_step(self, step, inputs, result):
        self.steps[step.name] = step
        self.step_inputs[step.name] = inputs
        self.step_log.append(
            {
                "name": step.name,
                "route": step.route,
                "table": step.table,
                "input_rows": sum(r.data.num_rows for r in inputs.values()),
                "rows": result.data.num_rows,
            }
        )

    def _evidence(self, trigger):
        """Describe executed steps and the first one that emptied the pipeline."""
        first = next(
            (e for e in self.step_log if e["rows"] == 0 and e["input_rows"] > 0),
            next((e for e in self.step_log if e["rows"] == 0), None),
        )
        step = self.steps.get(first["name"]) if first else None
        inputs = self.step_inputs.get(first["name"], {}) if first else {}
        return evidence_text(trigger, self.step_log, step, inputs, self.conn)
