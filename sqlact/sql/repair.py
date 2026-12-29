"""Execution evidence for one planner repair turn after an empty selection.

Two signals justify asking the planner to revise its SQL:

* an empty write input: every task write intends an effect, so a write whose
  selection is empty means upstream SQL did not match the website's data;
* a near-miss literal: a step returned no rows, no candidate equals one of its
  text literals exactly, but a candidate matches it token-wise (for example
  '00178' vs '000000178', or 'Kitchen' vs 'Home & Kitchen').

The evidence is computed mechanically from rows the runtime already holds.
"""

from __future__ import annotations

import difflib
import re

from sqlglot import exp

from .contracts import ExecutionIncomplete

MAX_VALUE_CHARS = 120
MAX_VALUES = 6
MAX_EVIDENCE_CHARS = 4000


class RepairableEmpty(ExecutionIncomplete):
    """An empty selection that a planner repair turn may correct."""

    def __init__(self, kind: str, message: str, evidence: str):
        super().__init__(message)
        self.kind = kind
        self.evidence = evidence


def _tokens(value) -> frozenset[str]:
    tokens = set()
    for token in re.findall(r"[^\W_]+", str(value).casefold()):
        if token.isdigit():
            token = token.lstrip("0") or "0"
        elif len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        tokens.add(token)
    return frozenset(tokens)


def is_near(literal, value) -> bool:
    """Token containment either way, after case, punctuation, zero and plural folding."""
    left, right = _tokens(literal), _tokens(value)
    return bool(left and right) and (left <= right or right <= left)


def _similarity(literal, value) -> float:
    left, right = str(literal).casefold(), str(value).casefold()
    tokens_left, tokens_right = _tokens(literal), _tokens(value)
    overlap = (
        len(tokens_left & tokens_right) / len(tokens_left | tokens_right)
        if tokens_left | tokens_right
        else 0.0
    )
    return max(overlap, difflib.SequenceMatcher(None, left, right).ratio())


def closest(literal, values, limit=MAX_VALUES) -> list[str]:
    distinct = list(dict.fromkeys(str(v) for v in values if v is not None))
    distinct.sort(key=lambda v: -_similarity(literal, v))
    return distinct[:limit]


def _clip(value) -> str:
    text = str(value)
    return text if len(text) <= MAX_VALUE_CHARS else text[:MAX_VALUE_CHARS] + "…"


def _column_values(inputs: dict, column: str):
    """Values of a column across the step's input relations (case-insensitive)."""
    for relation in inputs.values():
        for name in relation.data.column_names:
            if name.casefold() == column.casefold():
                return relation.data.column(name).to_pylist()
    return None


def _scalar_values(node, conn) -> list | None:
    if isinstance(node, exp.Literal) and node.is_string:
        return [node.this]
    if isinstance(node, (exp.Subquery, exp.Select)):
        query = node.this if isinstance(node, exp.Subquery) else node
        try:
            return [row[0] for row in conn.execute(query.sql(dialect="duckdb")).fetchall()]
        except Exception:
            return None
    return None


CASE_FOLDING = (exp.Lower, exp.Upper)


def _unwrap(node):
    """Strip parentheses, TRIM and case folding; report whether case was folded."""
    folded = False
    while isinstance(node, (exp.Paren, exp.Trim, *CASE_FOLDING)):
        folded |= isinstance(node, CASE_FOLDING)
        node = node.this
    return node, folded


def _under_not(node, top) -> bool:
    """Whether a NOT between the WHERE clause and node negates node."""
    parent = node.parent
    while parent is not None and parent is not top:
        if isinstance(parent, exp.Not):
            return True
        parent = parent.parent
    return False


def text_predicates(ast, conn) -> list[dict]:
    """Literal text comparisons in a step's WHERE: =, IN, LIKE and ILIKE."""
    where = ast.args.get("where") if isinstance(ast, exp.Select) else None
    found = []
    if where is None:
        return found
    for node in where.find_all(exp.EQ, exp.In, exp.Like, exp.ILike):
        if node.args.get("negate") or _under_not(node, where):
            # An exclusion ('NOT LIKE', 'NOT IN') names values the rows must not
            # have, so matching no row is no near miss.
            continue
        (column, folded), values = _unwrap(node.this), None
        if isinstance(node, exp.EQ):
            other, other_folded = _unwrap(node.expression)
            if not isinstance(column, exp.Column):
                column, folded, other, other_folded = other, other_folded, column, folded
            folded |= other_folded
            if isinstance(column, exp.Column):
                values = _scalar_values(other, conn)
        elif isinstance(node, exp.In) and isinstance(column, exp.Column):
            if node.args.get("query"):
                values = _scalar_values(node.args["query"], conn)
            else:
                literals = [_unwrap(e)[0] for e in node.expressions]
                values = [e.this for e in literals if isinstance(e, exp.Literal) and e.is_string]
        elif isinstance(column, exp.Column):
            pattern, _ = _unwrap(node.expression)
            if isinstance(pattern, exp.Literal):
                values = [pattern.this]
            folded |= isinstance(node, exp.ILike)
        if not isinstance(column, exp.Column) or not values:
            continue
        found.append(
            {
                "column": column.name,
                "operator": type(node).__name__.upper(),
                "values": [v for v in values if isinstance(v, str)],
                "case_insensitive": folded,
                "sql": node.sql(dialect="duckdb"),
            }
        )
    return [p for p in found if p["values"]]


def near_misses(ast, inputs: dict, conn) -> list[dict]:
    """Equality literals that match no candidate exactly but one token-wise."""
    misses = []
    for predicate in text_predicates(ast, conn):
        if predicate["operator"] not in ("EQ", "IN"):
            continue
        values = _column_values(inputs, predicate["column"])
        if not values:
            continue
        present = {str(v) for v in values if v is not None}
        fold = predicate["case_insensitive"]
        exact = {v.casefold() for v in present} if fold else present
        for literal in predicate["values"]:
            if (literal.casefold() if fold else literal) in exact:
                continue
            near = [v for v in dict.fromkeys(present) if is_near(literal, v)]
            if near:
                misses.append({**predicate, "literal": literal, "near": closest(literal, near)})
    return misses


def looks_up_named_value(ast) -> bool:
    """True when a step's WHERE picks rows by a text value the plan names: a column compared with a
    string literal (=, <>, IN, LIKE, ILIKE) or a SEMANTIC_LIKE match. Such a step is empty most often
    because the plan used another name, scope or table than the website, so it earns one repair turn;
    an empty numeric, aggregate (HAVING) or row-judgment (SATISFY) filter is usually the true answer."""
    where = ast.args.get("where") if isinstance(ast, exp.Select) else None
    if where is None:
        return False
    for node in where.find_all(exp.EQ, exp.NEQ, exp.In, exp.Like, exp.ILike, exp.Anonymous):
        if isinstance(node, exp.Anonymous):
            if node.name.casefold() == "semantic_like":
                return True
            continue
        if any(isinstance(lit, exp.Literal) and lit.is_string for lit in node.find_all(exp.Literal)):
            return True
    return False


def _semantic_predicates(ast) -> list[tuple[str, str, str]]:
    where = ast.args.get("where") if isinstance(ast, exp.Select) else None
    found = []
    for func in where.find_all(exp.Anonymous) if where is not None else []:
        args = func.expressions
        if (
            func.name.casefold() in ("semantic_like", "satisfy")
            and len(args) == 2
            and isinstance(args[0], exp.Column)
            and isinstance(args[1], exp.Literal)
        ):
            found.append((func.name.lower(), args[0].name, args[1].this))
    return found


def _with_context(inputs: dict, column: str, value) -> str:
    """A value plus up to two short sibling text fields of a row that holds it."""
    for relation in inputs.values():
        names = relation.data.column_names
        match = next((n for n in names if n.casefold() == column.casefold()), None)
        if match is None:
            continue
        for row in relation.data.to_pylist():
            if str(row.get(match)) != str(value):
                continue
            extra = [
                f"{k}: {_clip(v)}"
                for k, v in row.items()
                if k != match
                and isinstance(v, str)
                and v
                and len(v) <= MAX_VALUE_CHARS
                and not v.startswith(("http://", "https://"))
            ][:2]
            return repr(_clip(value)) + (f" ({'; '.join(extra)})" if extra else "")
    return repr(_clip(value))


def _conjuncts(node) -> list:
    """Top-level AND operands of a WHERE condition."""
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    return [node]


def _is_semantic(node) -> bool:
    return any(
        f.name.casefold() in ("semantic_like", "satisfy") for f in node.find_all(exp.Anonymous)
    )


def _bound(node, conn):
    """The constant side of a comparison, evaluated (e.g. a date), else None."""
    for side in (node.args.get("expression"), node.this):
        if side is not None and not list(side.find_all(exp.Column)):
            try:
                return conn.execute("SELECT " + side.sql(dialect="duckdb")).fetchone()[0]
            except Exception:
                return None
    return None


def _nearest(values, bound, literal_text):
    """Distinct values ordered by distance to a numeric/date bound, else by text similarity."""
    import datetime

    distinct = list(dict.fromkeys(v for v in values if v is not None))
    if type(bound) is datetime.date and any(isinstance(v, datetime.datetime) for v in distinct):
        bound = datetime.datetime.combine(bound, datetime.time())
    try:
        distinct.sort(key=lambda v: abs(v - bound))
    except TypeError:
        return closest(literal_text, distinct)
    return [str(v) for v in distinct[:MAX_VALUES]]


def condition_evidence(step, inputs: dict, conn) -> tuple[list[str], set[str]] | None:
    """Check each top-level condition of an empty one-input step on its own rows.

    Returns evidence lines and the SQL of conditions that keep no row alone, or
    None when the step cannot be checked this way (joins, several inputs).
    Semantic conditions are not re-run: they would need new model calls.
    """
    import uuid

    ast = step.ast
    where = ast.args.get("where") if isinstance(ast, exp.Select) else None
    source = ast.args.get("from_") or ast.args.get("from")
    table = source.this if source is not None else None
    if where is None or len(inputs) != 1 or ast.args.get("joins") or not isinstance(table, exp.Table):
        return None
    (relation,) = inputs.values()
    total = relation.data.num_rows
    conditions = [c for c in _conjuncts(where.this) if not _is_semantic(c)]
    if not conditions:
        return None
    private = "__evidence_" + uuid.uuid4().hex
    conn.register(private, relation.data)
    alias = table.alias_or_name

    def rows(conds, select="count(*)"):
        condition = " AND ".join(f"({c.sql(dialect='duckdb')})" for c in conds) or "TRUE"
        return conn.execute(
            f'SELECT {select} FROM "{private}" AS "{alias}" WHERE {condition}'
        ).fetchall()

    lines = [
        f"  Conditions checked one at a time on the {total} input rows"
        " (semantic conditions are not re-run):"
    ]
    alone_empty = set()
    try:
        for condition in conditions:
            sql = condition.sql(dialect="duckdb")
            try:
                alone = rows([condition])[0][0]
                others = [c for c in conditions if c is not condition]
                passing = rows(others)[0][0] if others else total
            except Exception:
                continue
            if alone == 0:
                alone_empty.add(sql)
            line = f"    {sql}: {alone} rows alone"
            if passing and rows(others + [condition])[0][0] == 0 and others:
                columns = list(dict.fromkeys(c.sql(dialect="duckdb") for c in condition.find_all(exp.Column)))
                if len(columns) == 1:
                    values = [r[0] for r in rows(others, f"DISTINCT {columns[0]}")]
                    near = _nearest(values, _bound(condition, conn), sql)
                    line += (
                        f"; all {passing} row(s) meeting every other condition fail it"
                        f" (their {columns[0]} values nearest to it: {', '.join(near)})"
                    )
            lines.append(line)
    finally:
        conn.unregister(private)
    return (lines, alone_empty) if len(lines) > 1 else None


def step_evidence(step, inputs: dict, conn) -> list[str]:
    """Explain which conditions of an empty step removed its rows, with real values."""
    total = sum(r.data.num_rows for r in inputs.values())
    checked = condition_evidence(step, inputs, conn)
    lines = list(checked[0]) if checked else []
    for predicate in text_predicates(step.ast, conn):
        if checked and not any(predicate["sql"] in c for c in checked[1]):
            continue  # it keeps rows by itself; the per-condition lines cover it
        values = _column_values(inputs, predicate["column"])
        if values is None:
            continue
        for literal in predicate["values"][:3]:
            pattern = literal.strip("%").replace("%", " ")
            shown = ", ".join(
                _with_context(inputs, predicate["column"], v) for v in closest(pattern, values)
            )
            lines.append(
                f"  {predicate['sql']} matched none of {total} input rows for "
                f"{literal!r}; closest {predicate['column']} values: {shown}"
            )
    for name, column, text in _semantic_predicates(step.ast):
        values = _column_values(inputs, column)
        if values is None:
            continue
        shown = ", ".join(repr(_clip(v)) for v in closest(text, values, 8))
        lines.append(
            f"  {name}({column}, {text!r}) accepted none of {len(set(map(str, values)))} "
            f"distinct {column} values; most similar rejected values: {shown}"
        )
    if not lines:
        for name, relation in inputs.items():
            sample = relation.data.slice(0, 3).to_pylist()
            rows = "; ".join(
                "{" + ", ".join(f"{k}: {_clip(v)}" for k, v in row.items()) + "}"
                for row in sample
            )
            lines.append(f"  input {name} ({relation.data.num_rows} rows), e.g. {rows}")
    return lines


def evidence_text(trigger: str, step_log: list[dict], first_empty, inputs, conn) -> str:
    lines = [f"Trigger: {trigger}", "Executed steps:"]
    for entry in step_log:
        source = f"web read of {entry['table']}" if entry["route"] == "web_select" else entry["route"]
        lines.append(
            f"  - {entry['name']} ({source}): {entry['input_rows']} input rows -> "
            f"{entry['rows']} rows"
        )
    if first_empty is not None:
        lines.append(f"First step that returned no rows: {first_empty.name}")
        sql = first_empty.sql if len(first_empty.sql) <= 600 else first_empty.sql[:600] + "…"
        lines.append(f"  SQL: {sql}")
        lines.extend(step_evidence(first_empty, inputs, conn))
    text = "\n".join(lines)
    return text if len(text) <= MAX_EVIDENCE_CHARS else text[:MAX_EVIDENCE_CHARS] + "\n…"
