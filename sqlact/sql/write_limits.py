"""A rewrite keeps the row limits the planner put on its writes.

The rewrite stage restructures the planner's first SQL (for example, moving a
write's source into a CTE). When the first SQL bounds the rows a write takes
with LIMIT, the rewrite must keep a bound at least as tight; otherwise one
restructured INSERT can act on every matching row instead of one.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from .compiler import DIALECT, CompileError


def _int_limit(query):
    limit = query.args.get("limit")
    value = limit.expression if limit else None
    if isinstance(value, exp.Literal) and value.is_int:
        return int(value.this)
    return None


def _tighter(a, b):
    return b if a is None else a if b is None else min(a, b)


def _with_ctes(node, ctes):
    """ctes extended by node's own WITH (a recursive WITH bounds nothing)."""
    with_ = node.args.get("with_")
    if with_ is None:
        return ctes
    ctes = dict(ctes)
    for cte in with_.expressions:
        ctes[cte.alias.casefold()] = None if with_.args.get("recursive") else cte.this
    return ctes


def _relation_bound(relation, ctes, seen):
    if isinstance(relation, exp.Subquery):
        return _row_bound(relation, ctes, seen)
    if isinstance(relation, exp.Table) and not relation.db:
        name = relation.name.casefold()
        if ctes.get(name) is not None and name not in seen:
            return _row_bound(ctes[name], ctes, seen | {name})
    return None


def _row_bound(query, ctes, seen=frozenset()):
    """An upper bound on the rows query yields, or None when it has none."""
    if isinstance(query, exp.Subquery):
        return _tighter(_row_bound(query.this, ctes, seen), _int_limit(query))
    if isinstance(query, exp.Values):
        return len(query.expressions)
    if isinstance(query, (exp.Union, exp.Intersect, exp.Except)):
        ctes = _with_ctes(query, ctes)
        left = _row_bound(query.left, ctes, seen)
        right = _row_bound(query.right, ctes, seen)
        if isinstance(query, exp.Union):
            total = None if left is None or right is None else left + right
        elif isinstance(query, exp.Intersect):
            total = _tighter(left, right)
        else:
            total = left
        return _tighter(total, _int_limit(query))
    if not isinstance(query, exp.Select):
        return None
    ctes = _with_ctes(query, ctes)
    bound = _int_limit(query)
    projections = query.expressions
    if not query.args.get("group") and any(
        agg.find_ancestor(exp.Window, exp.Subquery, exp.Select) is query
        for projection in projections
        for agg in projection.find_all(exp.AggFunc)
    ):
        bound = _tighter(bound, 1)
    source = query.args.get("from_")
    joins = query.args.get("joins") or []
    expands = any(projection.find(exp.Unnest, exp.Explode) for projection in projections)
    if source is not None and not expands and not any(join.side.upper() == "FULL" for join in joins):
        # A join yields at most the product of its inputs (an empty outer side keeps a row).
        product = 1
        for relation in [source.this, *(join.this for join in joins)]:
            relation_bound = _relation_bound(relation, ctes, seen)
            if relation_bound is None:
                product = None
                break
            product *= max(relation_bound, 1) if joins else relation_bound
        bound = _tighter(bound, product)
    return _tighter(bound, _key_bound(query.args.get("where"), ctes, seen))


def _key_bound(where, ctes, seen=frozenset(), scalar_keys=False):
    """The bound a WHERE puts on the key values it selects: `key IN (bounded query)`,
    and with scalar_keys also `key = (scalar query)`, ANDed at the top level. A rewrite
    commonly moves the first SQL's LIMIT onto the query that picks the key.

    `= (scalar query)` binds one key value, which bounds an UPDATE or DELETE (the
    values it takes are its key values) but not a SELECT: `forum = (SELECT ...)`
    keeps every post of that forum. Bounding such a SELECT at one row would
    reject faithful rewrites that read many rows per key."""
    if where is None:
        return None
    bound = None
    terms = where.this.flatten() if isinstance(where.this, exp.And) else [where.this]
    for term in terms:
        if isinstance(term, exp.In) and term.args.get("query") is not None:
            bound = _tighter(bound, _row_bound(term.args["query"], ctes, seen))
        elif (
            scalar_keys
            and isinstance(term, exp.EQ)
            and any(isinstance(side, exp.Subquery) for side in (term.this, term.expression))
        ):
            bound = _tighter(bound, 1)
    return bound


def _target(stmt):
    table = stmt.this.this if isinstance(stmt.this, exp.Schema) else stmt.this
    return table.name.casefold() if isinstance(table, exp.Table) else None


def _write_bound(stmt):
    """The bound on the rows (INSERT) or key values (UPDATE/DELETE) a write takes."""
    ctes = _with_ctes(stmt, {})
    if isinstance(stmt, exp.Insert):
        source = stmt.expression
        return _row_bound(source, ctes) if source is not None else None
    bound = _key_bound(stmt.args.get("where"), ctes, scalar_keys=True)
    source = stmt.args.get("from_")
    if isinstance(stmt, exp.Update) and source is not None and not stmt.args.get("joins"):
        bound = _tighter(bound, _relation_bound(source.this, ctes, frozenset()))
    return bound


def _writes(sqls):
    """{(operation, target): [(has_limit, bound), ...]} over the write statements."""
    writes = {}
    for sql in sqls:
        for stmt in sqlglot.parse(sql or "", read=DIALECT):
            if isinstance(stmt, (exp.Insert, exp.Update, exp.Delete)) and _target(stmt):
                key = (stmt.key.upper(), _target(stmt))
                writes.setdefault(key, []).append((stmt.find(exp.Limit) is not None, _write_bound(stmt)))
    return writes


def check_rewrite_keeps_write_limits(original, rewritten):
    """Raise CompileError when the rewrite loosens a row limit of the original's writes.

    Writes pair by operation and target table. A pair is checked only when every
    original write on that target has a LIMIT that bounds its input; the rewrite's
    writes on that target must then all be bounded, by no more rows in total.
    """
    try:
        before, after = _writes(original), _writes(rewritten)
    except sqlglot.errors.ParseError:
        return  # compilation reports unparsable SQL
    for (operation, target), drafts in before.items():
        if not all(has_limit and bound is not None for has_limit, bound in drafts):
            continue
        if (operation, target) not in after:
            continue
        allowed = sum(bound for _has_limit, bound in drafts)
        bounds = [bound for _has_limit, bound in after[(operation, target)]]
        if any(bound is None for bound in bounds) or sum(bounds) > allowed:
            taken = "an unbounded number of rows" if None in bounds else f"up to {sum(bounds)} rows"
            raise CompileError(
                f"The rewrite loosened a row limit: the original {operation} on {target} takes at most "
                f"{allowed} row(s) (its LIMIT), but the rewritten {operation} takes {taken}. Keep the "
                "original LIMIT on the rows this write uses (on the write's SELECT or on the CTE it reads)."
            )
