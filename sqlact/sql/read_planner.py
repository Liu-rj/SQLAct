"""AST read planning shared by endpoint and browser candidate adapters."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

from .catalog import Catalog
from .contracts import IncompleteRead, LocalSQLError, ReadResult, UnsupportedRead
from .relational import typed_candidates, replay_read


@dataclass
class ReadPlan:
    table: str
    ast: exp.Expression
    required_columns: tuple[str, ...]
    navigation_columns: tuple[str, ...]
    branches: list[list[dict]]
    entries: list[list[tuple[str, dict]]]
    order_terms: list[dict]
    limit: int | None
    offset: int
    identity: tuple[str, ...]
    disjoint_entries: bool = False


def _row_columns(node):
    """Columns of an expression outside its subqueries, which read their own tables."""
    outer = node.copy()
    for subquery in list(outer.find_all(exp.Subquery)):
        subquery.replace(exp.null())
    return list(outer.find_all(exp.Column))


def _value(node, conn, many=False):
    if isinstance(node, exp.Subquery):
        query = node.this.sql(dialect="duckdb")
    elif isinstance(node, exp.Query):
        query = node.sql(dialect="duckdb")
    elif _row_columns(node):
        raise UnsupportedRead("A candidate binding value depends on the current row")
    else:
        query = exp.select(node.copy()).sql(dialect="duckdb")
    result = conn.execute(query).fetchall()
    if result and len(result[0]) != 1:
        raise UnsupportedRead("Scalar binding requires one column")
    if many:
        return [r[0] for r in result]
    if len(result) > 1:
        raise LocalSQLError("Scalar subquery returned more than one row")
    return result[0][0] if result else None


def _literal(value):
    return exp.convert(value).sql(dialect="duckdb")


def _atom(node, conn):
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.In) and isinstance(node.this, exp.Tuple):
        columns = node.this.expressions
        if not all(isinstance(c, exp.Column) for c in columns):
            return None
        if node.args.get("query") is not None:
            query = node.args["query"]
            query = query.this if isinstance(query, exp.Subquery) else query
            rows = conn.execute(query.sql(dialect="duckdb")).fetchall()
        else:
            rows = [
                tuple(_value(value, conn) for value in item.expressions)
                for item in node.expressions
            ]
        if any(len(row) != len(columns) for row in rows):
            raise LocalSQLError("Tuple lookup arity mismatch")
        return {
            "type": "tuple_in",
            "columns": [c.name for c in columns],
            "values": rows,
        }
    if isinstance(node, exp.In) and isinstance(node.this, exp.Column):
        vals = (
            _value(node.args["query"], conn, True)
            if node.args.get("query") is not None
            else [_value(x, conn) for x in node.expressions]
        )
        return {"type": "in_list", "column": node.this.name, "values": vals}
    if isinstance(node, (exp.Like, exp.ILike)) and isinstance(node.this, exp.Column):
        if node.args.get("negate"):
            # sqlglot parses 'col NOT LIKE pat' as Like(negate=True). An exclusion is
            # no search term or site filter; the local replay applies it.
            return None
        try:
            pattern = _value(node.expression, conn)
        except UnsupportedRead:
            return None
        return {
            "type": "pattern",
            "column": node.this.name,
            "operator": "ILIKE" if isinstance(node, exp.ILike) else "LIKE",
            "pattern": pattern,
        }
    operators = {
        exp.EQ: "=",
        exp.NEQ: "!=",
        exp.GT: ">",
        exp.GTE: ">=",
        exp.LT: "<",
        exp.LTE: "<=",
    }
    if type(node) in operators and isinstance(node.this, exp.Column):
        try:
            value = _value(node.expression, conn)
        except UnsupportedRead:
            return None
        return {
            "type": "comparison",
            "left": node.this.name,
            "operator": operators[type(node)],
            "right": _literal(value),
        }
    if isinstance(node, exp.Between) and isinstance(node.this, exp.Column):
        return {
            "type": "between",
            "column": node.this.name,
            "low": _literal(_value(node.args["low"], conn)),
            "high": _literal(_value(node.args["high"], conn)),
        }
    if (
        isinstance(node, exp.Anonymous)
        and node.name.casefold() in ("semantic_like", "satisfy")
        and len(node.expressions) == 2
    ):
        first, second = node.expressions
        if not isinstance(first, exp.Column):
            return None
        try:
            value = _value(second, conn)
        except UnsupportedRead:
            return None
        args = [first.name, _literal(value)]
        return {
            "type": "function_call",
            "name": node.name.casefold(),
            "args": args,
            "raw_args": args,
        }
    return None


def _conjuncts(node):
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


def _boolean_branches(node, maximum=64):
    if isinstance(node, exp.Paren):
        return _boolean_branches(node.this, maximum)
    if isinstance(node, exp.Or):
        branches = _boolean_branches(node.this, maximum) + _boolean_branches(
            node.expression, maximum
        )
    elif isinstance(node, exp.And):
        left, right = (
            _boolean_branches(node.this, maximum),
            _boolean_branches(node.expression, maximum),
        )
        if len(left) * len(right) > maximum:
            return [[node]]
        branches = [a + b for a in left for b in right]
    else:
        return [[node]]
    return branches if len(branches) <= maximum else [[node]]


def _can_bind(cond, spec):
    from .endpoint_executor import _compile_binding, _match_condition

    return any(
        _match_condition(_compile_binding(b), cond) is not None
        for b in spec.get("param_bindings", [])
        if _compile_binding(b)["form"] != "order"
    )


def _never_true(cond) -> bool:
    if cond["type"] == "comparison":
        return cond["right"] == "NULL"
    if cond["type"] == "pattern":
        return cond["pattern"] is None
    if cond["type"] == "between":
        return "NULL" in (cond["low"], cond["high"])
    return False


def plan_read(table, ast, catalog: Catalog, conn) -> ReadPlan:
    ast = ast.copy()
    cfg = catalog.tables[table]
    spec = cfg.get("endpoint_read") or {}
    scope = build_scope(ast)
    available = {c.name.casefold(): c.name for c in catalog.columns[table]}
    required = []
    for col in scope.columns if scope else ast.find_all(exp.Column):
        if col.name.casefold() in available:
            required.append(available[col.name.casefold()])
    if any(isinstance(x, exp.Star) for x in ast.expressions):
        required = list(available.values())
    nav = catalog.navigation_keys(table)
    identity = catalog.identities[table]
    extras = [c for c in nav if c in spec.get("fields", {}) or not spec]
    required = list(dict.fromkeys(required))
    if not required and not extras:
        required = [next(iter(available.values()))]
    where = ast.args.get("where")
    nodes = _boolean_branches(where.this) if where else [[]]
    # Without a stable row identity, OR scans must not merge bags by value.
    if len(nodes) > 1 and not identity:
        nodes = [_conjuncts(where.this)]
    entry_keys = catalog.entry_keys(table)
    branches = []
    entries = []
    for conjunction in nodes:
        atoms = []
        unbound = False
        for node in conjunction:
            cond = _atom(node, conn)
            if cond is None:
                unbound = True
                continue
            for key in ("left", "column"):
                if key in cond:
                    cond[key] = available.get(str(cond[key]).casefold(), cond[key])
            if "columns" in cond:
                cond["columns"] = [
                    available.get(c.casefold(), c) for c in cond["columns"]
                ]
            atoms.append(cond)
        if any(_never_true(cond) for cond in atoms):
            # A comparison with NULL (e.g. an empty scalar subquery) selects no
            # row in this branch, so nothing needs to be fetched for it.
            continue
        expanded = [[]]
        for cond in atoms:
            if cond["type"] == "tuple_in":
                expanded = [
                    b
                    + [
                        {
                            "type": "comparison",
                            "left": column,
                            "operator": "=",
                            "right": _literal(value),
                        }
                        for column, value in zip(cond["columns"], row)
                    ]
                    for b in expanded
                    for row in dict.fromkeys(cond["values"])
                ]
                continue
            if cond["type"] == "in_list":
                values = [v for v in cond["values"] if v is not None]
                if not values:
                    expanded = []
                    break
                sample = {
                    "type": "comparison",
                    "left": cond["column"],
                    "operator": "=",
                    "right": _literal(values[0]),
                }
                if cond["column"] in entry_keys or _can_bind(sample, spec):
                    expanded = [
                        b
                        + [
                            {
                                "type": "comparison",
                                "left": cond["column"],
                                "operator": "=",
                                "right": _literal(v),
                            }
                        ]
                        for b in expanded
                        for v in dict.fromkeys(values)
                    ]
                    continue
            expanded = [b + [cond] for b in expanded]
        for branch in expanded:
            key_values = {}
            for cond in branch:
                if (
                    cond["type"] == "comparison"
                    and cond["operator"] == "="
                    and cond["left"] in entry_keys
                ):
                    key_values[cond["left"]] = _value(
                        sqlglot.parse_one(cond["right"], read="duckdb"), conn
                    )
            if any(key_values.get(key) is None for key in entry_keys):
                raise UnsupportedRead(
                    f"{table}: missing a complete entry-key tuple {entry_keys}"
                )
            url = cfg.get("start_url", "")
            for key, value in key_values.items():
                url = url.replace("{" + key + "}", str(value))
            # Keep a residual marker for early-stop proof, never for fetching.
            if unbound:
                branch = branch + [{"type": "unbound_ast", "expression": "TRUE"}]
            branches.append(branch)
            entries.append([(url, key_values)])
    order = []
    for item in ast.args.get("order").expressions if ast.args.get("order") else []:
        order.append(
            {
                "expression": item.this.sql(dialect="duckdb"),
                "direction": "DESC" if item.args.get("desc") else "ASC",
                "nulls_first": item.args.get("nulls_first"),
            }
        )
    limit = (
        _value(ast.args["limit"].expression, conn) if ast.args.get("limit") else None
    )
    offset = (
        _value(ast.args["offset"].expression, conn) if ast.args.get("offset") else 0
    )
    if limit is not None:
        limit = conn.execute("SELECT CAST(? AS BIGINT)", [limit]).fetchone()[0]
    if offset is not None:
        offset = conn.execute("SELECT CAST(? AS BIGINT)", [offset]).fetchone()[0]
    offset = offset or 0
    return ReadPlan(
        table,
        ast,
        tuple(required),
        tuple(extras),
        branches,
        entries,
        order,
        limit,
        offset,
        identity,
        bool(entry_keys)
        and all(
            all(c.get("left") in entry_keys for c in b if c.get("type") == "comparison")
            for b in branches
        ),
    )


def read_candidates(plan: ReadPlan, catalog, conn, session) -> ReadResult:
    from .endpoint_executor import fetch_candidates

    cfg = catalog.tables[plan.table]
    frames = []
    diagnostics = []
    navigation = []
    columns = list(
        dict.fromkeys(
            (*plan.required_columns, *plan.navigation_columns, *plan.identity)
        )
    )
    all_complete = True
    for number, (conditions, entries) in enumerate(zip(plan.branches, plan.entries)):
        required_bindings = cfg.get("candidate_requires_any", [])
        endpoint_binding_missing = False
        if required_bindings:
            from .endpoint_executor import (
                _classify_conditions,
                _compile_binding,
                _referenced_columns,
            )

            classified = (
                _classify_conditions(
                    cfg.get("endpoint_read") or {},
                    [c for c in conditions if c["type"] != "unbound_ast"],
                )
                if cfg.get("endpoint_read")
                else None
            )
            bound_columns = (
                {
                    _compile_binding(binding).get("column")
                    for _condition, binding, _values in classified[0]
                }
                if classified
                else set()
            )
            endpoint_binding_missing = not bound_columns.intersection(required_bindings)
            predicate_columns = set().union(
                *(
                    _referenced_columns(c)
                    for c in conditions
                    if c["type"] != "unbound_ast"
                )
            )
            if not predicate_columns.intersection(required_bindings):
                all_complete = False
                diagnostics.append(
                    {
                        "branch": number,
                        "completion": "incomplete",
                        "reason": "unsupported_acquisition",
                        "error": f"{plan.table}: this access contract requires one of {required_bindings}; its empty search form is not a full-table scan",
                    }
                )
                continue
        session.read_diagnostics = []
        session.required_fields = set(plan.required_columns) | set(plan.identity)
        session.strict_reads = True
        frame = None
        failure = None
        try:
            if endpoint_binding_missing:
                raise UnsupportedRead(
                    f"Endpoint lacks the required acquisition binding: {required_bindings}"
                )
            strict_cfg = dict(cfg)
            if cfg.get("endpoint_read"):
                strict_cfg["endpoint_read"] = {
                    **cfg["endpoint_read"],
                    "_required_fields": list(
                        dict.fromkeys((*plan.required_columns, *plan.identity))
                    ),
                }
            entry_url = next(
                (
                    url
                    for url, _keys in entries
                    if url.startswith(("http://", "https://"))
                ),
                cfg.get("start_url", ""),
            )
            with session.at_origin(entry_url):
                frame = fetch_candidates(
                    table=plan.table,
                    table_cfg=strict_cfg,
                    columns=columns,
                    conditions=[c for c in conditions if c["type"] != "unbound_ast"],
                    start_url_entries=entries,
                    order_terms=plan.order_terms,
                    scan_limit=None
                    if any(c["type"] == "unbound_ast" for c in conditions)
                    else plan.limit,
                    scan_offset=plan.offset,
                    session=session,
                    conn=conn,
                    sql=plan.ast,
                )
            if any(
                d.get("completion") == "incomplete" for d in session.read_diagnostics
            ):
                raise IncompleteRead(str(session.read_diagnostics))
        except Exception as exc:
            failure = exc
            frame = None
        diagnostics.extend({"branch": number, **d} for d in session.read_diagnostics)
        if frame is None:
            print(
                f"[Read] {plan.table} branch {number}: endpoint unavailable: {failure or 'contract cannot acquire the required fields'}"
            )
            if getattr(session, "context", None):
                session.context.record(
                    "read_adapter_failure",
                    table=plan.table,
                    branch=number,
                    error=str(failure or "unsupported endpoint contract"),
                )
            all_complete = False
            diagnostics.append(
                {
                    "branch": number,
                    "completion": "incomplete",
                    "error": str(failure or "No endpoint candidate path"),
                }
            )
            continue
        elif session.last_listing:
            navigation.append(
                {"table": plan.table, "listing_url": session.last_listing[0]}
            )
        if not frame.empty:
            frames.append(frame)
    frame = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=columns)
    )
    if plan.identity and not frame.empty:
        if not all(key in frame for key in plan.identity) or frame[
            list(plan.identity)
        ].isna().any(axis=None):
            raise IncompleteRead(
                f"{plan.table}: acquisition contains missing row identity values"
            )
        # A single adapter branch may itself fan out to several source URLs
        # or overlapping pages. Identity is independent of that batching.
        frame = frame.drop_duplicates(subset=list(plan.identity), ignore_index=True)
    elif len(frames) > 1:
        if not plan.disjoint_entries:
            raise UnsupportedRead(
                f"{plan.table}: overlapping acquisition branches need a stable row identity"
            )
    relation = typed_candidates(conn, frame, plan.table, catalog, plan.required_columns)
    relation.navigation = navigation
    completion = (
        "incomplete"
        if not all_complete
        else (
            "proven_bound"
            if diagnostics
            and any(d.get("completion") == "proven_bound" for d in diagnostics)
            else "exhausted"
        )
    )
    return ReadResult(relation, completion, diagnostics=diagnostics)


def execute_read(plan, catalog, conn, session):
    candidates = read_candidates(plan, catalog, conn, session).require_complete()
    return replay_read(conn, plan, candidates)
