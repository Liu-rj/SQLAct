"""Meaning check of the SQL rewrite stage against the planner's draft.

The rewrite may change how a plan reads the website and what that costs, not
which rows, order or values the answer has. The checks are deliberately
narrow, so that legitimate restructuring (CTEs, pushed-down filters, keys passed
between reads, URLs built from conditions) passes:

- a required draft condition (not one alternative of an OR) comparing a
  column with a literal whose value the rewrite no longer has anywhere (not in
  a condition, a VALUES list or a URL it builds);
- a required draft condition that the rewrite makes one alternative of an OR
  whose other alternative tests something the draft does not;
- a rewrite comparison of a column with itself (an unqualified column inside a
  subquery binds to the subquery's own table first);
- a final ordering the rewrite reverses. (A dropped final ORDER BY is not
  flagged: a navigation answer legitimately moves the order into its URL.)

A flagged rewrite gets one more attempt with the findings; the check never
fails a task by itself (agent.Agent._rewrite_sql).
"""

from __future__ import annotations

import re

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify

_COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)
_RANGES = (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between)
_WRAPPERS = (exp.Paren, exp.Lower, exp.Upper, exp.Trim, exp.Cast, exp.TryCast)
_MIDNIGHT = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[ T]00:00(?::00(?:\.0+)?)?)?$")


def _parse(sqls):
    statements = []
    for sql in sqls:
        try:
            statements.extend(s for s in sqlglot.parse(sql, read="duckdb") if s is not None)
        except Exception:
            continue  # the compiler accepted the SQL; an unparsable statement is not checked
    return statements


def _unwrap(node):
    while isinstance(node, _WRAPPERS):
        node = node.this
    return node


def _number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return str(int(value)) if value == int(value) else repr(value)


def _value(node):
    """A literal's value as text, numbers normalized ('25.0' -> '25'), or None."""
    node = _unwrap(node)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        return _number("-" + node.this.this)
    if isinstance(node, exp.Literal):
        return node.this if node.is_string else _number(node.this)
    return None


def _in_filter(node):
    """Whether node is a filter predicate (WHERE, HAVING, JOIN ON, QUALIFY), not a
    comparison computed inside a CASE, a projection or an ORDER BY."""
    parent = node.parent
    while parent is not None:
        if isinstance(parent, (exp.Case, exp.If)):
            return False
        if isinstance(parent, (exp.Where, exp.Having, exp.Join, exp.Qualify)):
            return True
        if isinstance(parent, (exp.Select, exp.Ordered, exp.Order)):
            return False
        parent = parent.parent
    return False


def _conditions(statements, filters_only=True):
    """[(column, values, node, is_range)] for every column-vs-literal predicate."""
    found = []
    for statement in statements:
        for node in statement.find_all(*_COMPARISONS, exp.Like, exp.ILike, exp.In, exp.Between):
            if filters_only and not _in_filter(node):
                continue
            if isinstance(node, exp.In):
                if node.args.get("query") is not None:
                    continue
                column, values = _unwrap(node.this), [_value(v) for v in node.expressions]
            elif isinstance(node, exp.Between):
                column = _unwrap(node.this)
                values = [_value(node.args.get("low")), _value(node.args.get("high"))]
            else:
                left, right = _unwrap(node.this), _unwrap(node.expression)
                if not isinstance(left, exp.Column):
                    left, right = right, left
                column, values = left, [_value(right)]
            if isinstance(column, exp.Column) and values and None not in values:
                found.append((column.name.casefold(), values, node, isinstance(node, _RANGES)))
    return found


def _literals(statements):
    strings, numbers = [], set()
    for statement in statements:
        for literal in statement.find_all(exp.Literal):
            if literal.is_string:
                strings.append(literal.this.casefold())
                number = _number(literal.this)
            else:
                number = _number(literal.this)
                if isinstance(literal.parent, exp.Neg):
                    numbers.add(_number("-" + literal.this))
            if number is not None:
                numbers.add(number)
    return strings, numbers


def _kept(value, like, strings, numbers):
    """Whether the rewrite still has a draft literal anywhere (VALUES, URLs included)."""
    number = _number(value)
    if number is not None:
        if number in numbers:
            return True
        token = re.compile(rf"(?<![\d.]){re.escape(number)}(?:\.0+)?(?![\d])")
        return any(token.search(s) for s in strings)
    text = value.casefold()
    midnight = _MIDNIGHT.match(text)
    if midnight:
        text = midnight.group(1)
    fragments = [f for f in re.split(r"[%_]+", text) if f] if like else [text]
    return all(any(fragment in s for s in strings) for fragment in fragments)


def _under_or(node):
    """The nearest OR above node within its own predicate, or None."""
    parent = node.parent
    while parent is not None and not isinstance(parent, (exp.Where, exp.Having, exp.Join, exp.Select)):
        if isinstance(parent, exp.Or):
            return parent
        parent = parent.parent
    return None


def _alternatives(node):
    if isinstance(node, exp.Paren):
        return _alternatives(node.this)
    if isinstance(node, exp.Or):
        return _alternatives(node.this) + _alternatives(node.expression)
    return [node]


def _known_alternative(node, column, draft_keys):
    """An OR alternative the draft already had: literal tests of the same column
    (an IN list written out), or one carrying a draft condition (merged branches)."""
    found = _conditions([exp.select("1").where(_unwrap(node).copy())])
    if any((name, tuple(values)) in draft_keys for name, values, *_ in found):
        return True
    every = list(_unwrap(node).find_all(*_COMPARISONS, exp.Like, exp.ILike, exp.In, exp.Between))
    return bool(found) and len(found) == len(every) and all(name == column for name, *_ in found)


def _self_comparisons(statements, schema):
    found = []
    for statement in statements:
        try:
            qualified = qualify(
                statement.copy(), schema=schema, dialect="duckdb",
                validate_qualify_columns=False, identify=False,
            )
        except Exception:
            continue
        for node in qualified.find_all(*_COMPARISONS):
            left, right = node.this, node.expression
            if (
                isinstance(left, exp.Column)
                and isinstance(right, exp.Column)
                and left.table
                and left.table == right.table
                and left.name == right.name
            ):
                found.append(node.sql(dialect="duckdb"))
    return found


def _final_order(statements):
    last = statements[-1] if statements else None
    if not isinstance(last, exp.Select):
        return None, None
    return last.args.get("order"), last.args.get("limit")


def _first_key(order):
    item = order.expressions[0]
    column = _unwrap(item.this)
    return (column.name.casefold() if isinstance(column, exp.Column) else None), bool(item.args.get("desc"))


def rewrite_meaning_changes(drafts, rewrites, schema=None) -> list[str]:
    """Findings where the rewritten SQL no longer means what the draft means."""
    draft, rewrite = _parse(drafts), _parse(rewrites)
    if not draft or not rewrite:
        return []
    issues = []
    strings, numbers = _literals(rewrite)
    rewritten = _conditions(rewrite)
    # A range may be rewritten in another form (BETWEEN, a month string, a URL's
    # price control): it counts as kept while any filter still tests the column.
    ranged = {
        column.name.casefold()
        for statement in rewrite
        for column in statement.find_all(exp.Column)
        if _in_filter(column)
    }
    drafted = _conditions(draft)
    draft_keys = {(column, tuple(values)) for column, values, *_ in drafted}
    for column, values, node, is_range in drafted:
        if _under_or(node) is not None:
            continue  # one alternative among several (often search-word variants)
        like = isinstance(node, (exp.Like, exp.ILike))
        missing = [v for v in values if not _kept(v, like, strings, numbers)]
        if missing and not (is_range and column in ranged):
            issues.append(
                f"The draft's condition `{node.sql(dialect='duckdb')}` is missing: the rewrite has no "
                f"{', '.join(repr(v) for v in missing)} anywhere."
            )
            continue
        for column2, values2, node2, _ in rewritten:
            if column2 != column or values2 != values or type(node2) is not type(node):
                continue
            disjunction = _under_or(node2)
            if disjunction is not None and not all(
                _known_alternative(alternative, column, draft_keys)
                for alternative in _alternatives(disjunction)
            ):
                issues.append(
                    f"The draft requires `{node.sql(dialect='duckdb')}`; the rewrite makes it one "
                    f"alternative of `{disjunction.sql(dialect='duckdb')}`, which also admits rows it excludes."
                )
                break
    before = set(_self_comparisons(draft, schema or {}))
    for comparison in _self_comparisons(rewrite, schema or {}):
        if comparison not in before:
            issues.append(
                f"`{comparison}` compares a column with itself: an unqualified column inside a subquery "
                "refers to the subquery's own table before an outer one."
            )
    order, limit = _final_order(draft)
    if order is not None and not (limit is not None and _value(limit.expression) == "1"):
        new_order, _ = _final_order(rewrite)
        if new_order is not None:
            (column, descending), (column2, descending2) = _first_key(order), _first_key(new_order)
            if column and column == column2 and descending != descending2:
                issues.append(
                    f"The draft orders its final result by `{order.sql(dialect='duckdb')}`; the rewrite "
                    f"reverses it (`{new_order.sql(dialect='duckdb')}`)."
                )
    return list(dict.fromkeys(issues))
