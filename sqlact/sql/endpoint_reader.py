"""Web reads through a table's config, without a model: its read script, or its declared pages collected to the end.

A read that cannot be completed is reported as it stopped (IncompleteRead with the page and the reason); the agent
sees that report in its next turn and writes SQL again.
"""

from __future__ import annotations

from .contracts import ExecutionContext, ExecutionResult, IncompleteRead
from .endpoint_tools import EndpointTools


class EndpointReader:
    # The prepared sources paginate to exhaustion or a proven bound: this many pages at most.
    PAGE_BUDGET = 500
    # Set once the agent has accepted a page without rows as an empty result ([ACCEPT_EMPTY]).
    trust_empty = False

    def __init__(self, context=None):
        self.context = context or ExecutionContext()

    @staticmethod
    def _unfinished_read(collector, plan):
        """Why a declarative read could not finish, as the failure the planner is shown."""
        from bs4 import BeautifulSoup

        states = collector.summary()["state_counts"]
        first = next((s for s in collector.sources if s.state != "complete"), None)
        failure = IncompleteRead("")
        if collector.errors or first is None:
            detail = "; ".join(str(e) for e in collector.errors)[:400] or "no source could be prepared"
        elif first.state == "empty_unverified" and not any(
            s.state not in ("complete", "empty_unverified") for s in collector.sources
        ):
            text = " ".join(BeautifulSoup(first.last_html or "", "lxml").get_text(" ", strip=True).split())
            detail = (
                f"the page {first.url} shows no rows, and the table's config does not say what an empty "
                "result looks like there, so the engine cannot tell an empty result from a page that did "
                f"not load as expected. The page's text ends: {text[-300:]!r}"
            )
            failure.unverified_empty = True
        else:
            detail = f"{first.url}: {first.state} ({first.reason})"[:400]
        failure.args = (f"The read of table {plan.table} could not be completed ({states}): {detail}",)
        return failure

    @staticmethod
    def _blank_required_fields(collector, plan):
        """Required extracted fields that are NULL on every acquired row."""
        rows = [row for source in collector.sources for row in source.rows]
        if not rows:
            return []
        blank = []
        for column in dict.fromkeys((*plan.required_columns, *plan.identity)):
            rules = [
                source.spec.get("fields", {}).get(column)
                for source in collector.sources
            ]
            # Only selector-extracted fields can drift; constants, declared
            # optional fields and context values are exempt.
            if any(
                not isinstance(rule, dict)
                or "value" in rule
                or "same_as" in rule
                or rule.get("missing_is_null")
                for rule in rules
            ):
                continue
            if all(row.get(column) is None for row in rows):
                blank.append(column)
        return blank

    def _collect_deterministically(self, collector, plan):
        """Publish a read when every source completes cleanly; None when it cannot be completed."""
        if collector.errors or not collector.sources:
            return None
        # A detail fan-out's page count is fixed by the SQL: every prepared source gets its page.
        budget = max(self.PAGE_BUDGET, len(collector.sources))
        while budget > 0 and any(s.state == "pending" for s in collector.sources):
            collector.collect_candidates(max_pages=min(budget, 200))
            budget -= min(budget, 200)

        def handoff(reason):
            self.context.record(
                "deterministic_read_handoff",
                table=plan.table,
                reason=reason,
                state_counts=collector.summary()["state_counts"],
            )

        if self.trust_empty:
            # The planner has accepted this read's empty page as an empty result.
            for source in collector.sources:
                if source.state == "empty_unverified":
                    source.state, source.reason = "complete", "planner_accepted_empty"
        if collector.errors or any(s.state != "complete" for s in collector.sources):
            handoff("unfinished sources")
            return None
        blank = self._blank_required_fields(collector, plan)
        if blank:
            # Every row lacking a declared field suggests that the page no longer matches the table's config.
            handoff(f"required fields extracted as NULL on every row: {blank}")
            return None
        explanation = "Deterministic collection: every source exhausted or reached a proven bound"
        try:
            output = collector.result("complete", explanation)
        except Exception as exc:
            handoff(f"candidate materialization failed: {type(exc).__name__}: {exc}"[:500])
            return None
        collector.tools.finished = True
        self.context.record(
            "execution_result",
            mode="read",
            backend="deterministic",
            table=plan.table,
            status="complete",
            rows=output.relation.data.num_rows,
            evidence=output.evidence,
            explanation=explanation,
        )
        return output

    def execute_read(
        self,
        plan,
        catalog,
        conn,
        session,
    ):
        from .read_acquisition import ReadAcquisition

        cfg = catalog.tables[plan.table]
        entry = next(
            (
                url
                for entries in plan.entries
                for url, _values in entries
                if url.startswith(("http://", "https://"))
            ),
            cfg.get("start_url") or session.base_url,
        )
        if not entry.startswith(("http://", "https://")):
            entry = session.base_url
        if (cfg.get("endpoint_read") or {}).get("script") and plan.branches and plan.limit != 0:
            scripted, why = self._scripted_read(plan, catalog, conn, session, entry)
            if scripted is None:
                raise IncompleteRead(f"The read of table {plan.table} failed. {why}")
            return scripted
        tools = EndpointTools(
            session, self.context, entry, max_requests=1000, mode="read"
        )
        with session.at_origin(entry):
            collector = ReadAcquisition(plan, catalog, conn, session, tools)
            try:
                return self._acquire(collector, plan)
            finally:
                collector.close()

    def _scripted_read(self, plan, catalog, conn, session, entry):
        """(result, None) from the table's read script, or (None, why it stopped)."""
        import pandas as pd

        from .relational import typed_candidates
        from .table_scripts import run_read_script

        try:
            with session.at_origin(entry):
                rows, evidence = run_read_script(
                    plan, catalog.tables[plan.table]["endpoint_read"], session, self.context, entry, catalog
                )
            frame = pd.DataFrame(rows, columns=list(catalog.column_types(plan.table)))
            relation = typed_candidates(conn, frame, plan.table, catalog, plan.required_columns)
        except Exception as exc:  # a failed check, a missing element, transport or a script bug
            reason = f"{type(exc).__name__}: {exc}"[:500]
            self.context.record("read_script_handoff", table=plan.table, error=type(exc).__name__, reason=reason)
            return None, f"Its read script stopped: {reason}"
        explanation = "The table's read script returned its rows"
        self.context.record(
            "execution_result", mode="read", table=plan.table, status="complete",
            rows=relation.data.num_rows, evidence=evidence, explanation=explanation,
        )
        result = ExecutionResult(
            "complete", relation, [{"response_ids": evidence, "completion": "read_script"}],
            [{"explanation": explanation}],
        )
        return result, None

    def _acquire(self, collector, plan):
        if not plan.branches or plan.limit == 0:
            collector.sources, collector.errors = [], []
            return collector.result("complete", "Empty input or LIMIT 0")
        published = self._collect_deterministically(collector, plan)
        if published is None:
            raise self._unfinished_read(collector, plan)
        return published
