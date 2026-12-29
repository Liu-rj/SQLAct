"""Scope-aware SQL compilation; the only runtime routing boundary."""

from __future__ import annotations

from dataclasses import dataclass
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope, traverse_scope

from .catalog import Catalog, identifier

DIALECT = "duckdb"


class CompileError(ValueError):
    pass


@dataclass
class CompiledStep:
    name: str
    sql: str
    route: str
    table: str | None
    op: str
    references: tuple[str, ...] = ()
    ast: exp.Expression | None = None
    output_schema: tuple[tuple[str, str], ...] = ()


@dataclass
class ValidatedPlan:
    steps: list[CompiledStep]
    sql: str = ""


def physical_tables(node: exp.Expression) -> list[exp.Table]:
    """References not owned by a nested WITH/derived-table scope."""
    refs = []
    for scope in traverse_scope(node):
        for _name, (_node, source) in scope.selected_sources.items():
            if isinstance(source, exp.Table):
                refs.append(source)
    return refs


def plain_row_select(node):
    """A single-source, unordered projection with no global/set computation."""
    if not isinstance(node, exp.Select):
        return False
    source = node.args.get("from_")
    if not source or not isinstance(source.this, exp.Table):
        return False
    if any(
        node.args.get(k)
        for k in ("with_", "order", "distinct", "group", "having", "qualify", "joins")
    ):
        return False
    if any(
        any(star.args.values())
        for projection in node.expressions
        for star in projection.find_all(exp.Star)
    ):
        # REPLACE can hide UNNEST or another cardinality-changing expression.
        return False
    return not any(query is not node for query in node.find_all(exp.Query)) and all(
        isinstance(
            p.this if isinstance(p, exp.Alias) else p,
            (exp.Column, exp.Star, exp.Literal, exp.Null),
        )
        for p in node.expressions
    )


def _propagate_projection_bounds(steps):
    """Preserve an outer LIMIT at singly consumed, plain CTE boundaries.

    Final SQL remains authoritative. Never push through an additional filter,
    sorting, aggregation, joins, recursion or a CTE shared by other consumers.
    """
    producers = {
        s.name.casefold(): s
        for s in steps
        if s.name != "final_sql" and s.op == "cte_select"
    }
    uses = {name: 0 for name in producers}
    for step in steps:
        for ref in step.ast.find_all(exp.Table):
            if ref.name.casefold() in uses:
                uses[ref.name.casefold()] += 1

    def integer_bound(node, key, default=None):
        value = node.args.get(key)
        value = value.expression if value else None
        if value is None:
            return default
        if isinstance(value, exp.Literal) and value.is_int:
            number = int(value.this)
            return number if number >= 0 else None
        return None

    for step in reversed(steps):
        query = step.ast.expression if isinstance(step.ast, exp.Insert) else step.ast
        if not plain_row_select(query) or query.args.get("where"):
            continue
        limit = integer_bound(query, "limit")
        offset = integer_bound(query, "offset", 0)
        if limit is None or offset is None:
            continue
        name = query.args["from_"].this.name.casefold()
        producer = producers.get(name)
        if not producer or uses[name] != 1 or not plain_row_select(producer.ast):
            continue
        old_limit = integer_bound(producer.ast, "limit", limit + offset)
        if old_limit is None:
            continue
        producer.ast.set(
            "limit",
            exp.Limit(expression=exp.Literal.number(min(old_limit, limit + offset))),
        )
        producer.sql = producer.ast.sql(dialect=DIALECT)


def _expand_wildcards(node, table, catalog):
    out = node.copy()
    if not isinstance(out, exp.Select):
        return out
    source = out.args.get("from_")
    alias = (
        source.this.alias_or_name
        if source and isinstance(source.this, exp.Table)
        else table
    )
    projection = []
    for item in out.expressions:
        if isinstance(item, exp.Star):
            if any(item.args.values()):
                raise CompileError(
                    "Web SELECT * modifiers are not supported; list the required columns"
                )
            projection.extend(
                exp.column(c.name, table=alias) for c in catalog.columns[table]
            )
        elif isinstance(item, exp.Column) and isinstance(item.this, exp.Star):
            if item.table.casefold() != alias.casefold():
                raise CompileError(f"Unknown wildcard qualifier {item.table}")
            projection.extend(
                exp.column(c.name, table=alias) for c in catalog.columns[table]
            )
        else:
            projection.append(item)
    out.set("expressions", projection)
    return out


def _read_step(name, node, catalog, op):
    refs = physical_tables(node)
    web = list(
        dict.fromkeys(
            catalog.resolve(ref.name) for ref in refs if catalog.resolve(ref.name)
        )
    )
    if not web:
        return CompiledStep(
            name, node.sql(dialect=DIALECT), "duckdb", None, op, ast=node
        )
    if len(web) != 1 or not isinstance(node, exp.Select):
        raise CompileError(
            f"{name}: materialize each Web source separately before joins/set operations"
        )
    table = web[0]
    source = node.args.get("from_")
    if (
        not source
        or not isinstance(source.this, exp.Table)
        or catalog.resolve(source.this.name) != table
    ):
        raise CompileError(
            f"{name}: Web read must have one direct Web table as its source"
        )
    if node.args.get("joins"):
        raise CompileError(
            f"{name}: joins belong in a local CTE over materialized Web reads"
        )
    if sum(catalog.resolve(ref.name) is not None for ref in refs) != 1:
        raise CompileError(f"{name}: nested Web reads must be materialized first")
    cfg = catalog.tables[table]
    if not catalog.readable(table):
        raise CompileError(f"{table} is not readable: it has no read contract")
    read_scope = set(cfg.get("candidate_requires_any", []))
    if read_scope:
        scope = build_scope(node)
        where = node.args.get("where")
        scoped_columns = {id(column) for column in scope.columns} if scope else set()
        constrained = (
            {
                column.name.casefold()
                for column in where.find_all(exp.Column)
                if id(column) in scoped_columns
            }
            if where
            else set()
        )
        if not constrained.intersection(c.casefold() for c in read_scope):
            referenced = (
                {column.name.casefold() for column in scope.columns} if scope else set()
            )
            alternatives = [
                name
                for name, config in catalog.tables.items()
                if name != table
                and catalog.readable(name)
                and catalog.entry_keys(name)
                and {key.casefold() for key in catalog.entry_keys(name)} <= constrained
                and referenced
                <= {column.name.casefold() for column in catalog.columns[name]}
            ]
            raise CompileError(
                f"{table}: declared read scope requires a predicate on one of {sorted(read_scope)}. "
                "For already supplied item URLs, use an appropriate URL-keyed detail relation; "
                "do not invent a search constraint or enumerate an unsupported full table. "
                + (
                    f"Compatible URL-keyed sources: {alternatives}."
                    if alternatives
                    else ""
                )
            )

    def bound_keys(predicate):
        if isinstance(predicate, exp.Paren):
            return bound_keys(predicate.this)
        if isinstance(predicate, exp.And):
            return bound_keys(predicate.this) | bound_keys(predicate.expression)
        if isinstance(predicate, exp.Or):
            return bound_keys(predicate.this) & bound_keys(predicate.expression)
        if isinstance(predicate, (exp.EQ, exp.In)):
            left = predicate.this
            if isinstance(left, exp.Column):
                return {left.name.casefold()}
            if isinstance(left, exp.Tuple):
                return {
                    c.name.casefold()
                    for c in left.expressions
                    if isinstance(c, exp.Column)
                }
        return set()

    where = node.args.get("where")
    missing = {key.casefold() for key in catalog.entry_keys(table)} - (
        bound_keys(where.this) if where else set()
    )
    if missing:
        raise CompileError(
            f"{table}: every read branch requires entry keys {sorted(missing)}"
        )
    node = _expand_wildcards(node, table, catalog)
    return CompiledStep(
        name,
        node.sql(dialect=DIALECT),
        "web_select",
        table,
        op,
        tuple(ref.name for ref in refs),
        node,
    )


def _target(node, catalog):
    target = node.this.this if isinstance(node.this, exp.Schema) else node.this
    if not isinstance(target, exp.Table):
        raise CompileError("DML must target a declared table")
    table = catalog.resolve(target.name)
    if table is None:
        raise CompileError(f"Unknown mutation target {target.name}")
    return table


def _dml_step(node, catalog, ctes=None):
    operation = {exp.Insert: "insert", exp.Update: "update", exp.Delete: "delete"}[
        type(node)
    ]
    table = _target(node, catalog)
    cfg = catalog.tables[table]
    if operation not in cfg:
        raise CompileError(
            f"{operation.upper()} on {table} has no {operation} contract"
        )
    if operation in ("update", "delete") and any(
        catalog.resolve(ref.name) for ref in physical_tables(node)
    ):
        raise CompileError(
            "Materialize Web tables used in DML subqueries/FROM into preceding CTEs"
        )
    source_contract = cfg[operation].get("from") if operation == "insert" else None
    if source_contract:

        def origins(query, seen=()):
            out = set()
            for ref in physical_tables(query):
                name = ref.name.casefold()
                if name in (ctes or {}) and name not in seen:
                    out.update(origins(ctes[name], (*seen, name)))
                else:
                    out.add(name)
            return out

        found = origins(node.expression) if isinstance(node.expression, exp.Query) else set()
        if found != {source_contract.casefold()}:
            others = sorted(found - {source_contract.casefold()})
            raise CompileError(
                f"{table}: INSERT must consume rows FROM {source_contract} only"
                + (f"; it also references {others}" if others else "")
                + ". Do not guard it with conditions on other relations: when a"
                f" preceding {source_contract} INSERT selects no rows, execution"
                " stops before this statement. Write it as its own statement:"
                f" INSERT INTO {table} SELECT * FROM {source_contract};"
            )
    if node.args.get("returning"):
        raise CompileError(
            "Web DML RETURNING requires a configured server result contract; omit user RETURNING"
        )
    if isinstance(node, exp.Insert) and node.args.get("conflict"):
        raise CompileError(
            "Web INSERT ON CONFLICT is not supported by the mutation contract"
        )
    if isinstance(node, exp.Insert):
        source = node.expression
        if isinstance(source, exp.Query):
            # INSERT sources obey the same acquisition boundary as SELECT.
            # In particular, a nested Web read must not reach runtime as a
            # request to read the first table in a larger local query graph.
            source_step = _read_step(
                "INSERT source for " + table, source, catalog, "insert_select"
            )
            node.set("expression", source_step.ast)
        elif source is not None and any(
            catalog.resolve(ref.name) for ref in source.find_all(exp.Table)
        ):
            raise CompileError(
                "Materialize Web reads in INSERT VALUES into preceding CTEs"
            )
    writable = cfg[operation].get("columns")
    if writable and not source_contract:
        if isinstance(node, exp.Insert):
            changed = (
                [c.name for c in node.this.expressions]
                if isinstance(node.this, exp.Schema)
                else [c.name for c in catalog.columns[table]]
            )
            if node.args.get("default"):
                changed = []
            elif isinstance(node.expression, exp.Values):
                changed = [
                    column
                    for index, column in enumerate(changed)
                    if any(
                        index < len(row.expressions)
                        and not (
                            isinstance(row.expressions[index], exp.Var)
                            and row.expressions[index].name.upper() == "DEFAULT"
                        )
                        for row in node.expression.expressions
                    )
                ]
        elif isinstance(node, exp.Update):
            changed = [assignment.this.name for assignment in node.expressions]
        else:
            changed = []
        # Entry columns identify a destination and are valid INSERT inputs.
        allowed = {x.casefold() for x in writable} | {
            x.casefold() for x in catalog.entry_keys(table)
        }
        unknown = [x for x in changed if x.casefold() not in allowed]
        if unknown:
            raise CompileError(f"{table}: {operation} cannot write columns {unknown}")
    return CompiledStep(
        "write_" + table,
        node.sql(dialect=DIALECT),
        "web_" + operation,
        table,
        operation,
        ast=node,
    )


def _normalize_insert_with(stmt):
    """Expose source-level WITH using the same scope as WITH ... INSERT.

    DuckDB accepts both placements. Disjoint outer/source CTE lists can be
    combined in dependency order; shadowing requires distinct names from
    rewrite rather than changing which relation a reference resolves to.
    """
    if not isinstance(stmt, exp.Insert) or stmt.expression is None:
        return stmt
    inner = stmt.expression.args.get("with_")
    if inner is None:
        return stmt
    stmt = stmt.copy()
    inner = stmt.expression.args["with_"]
    outer = stmt.args.get("with_")
    if outer is not None:
        outer_names = {cte.alias.casefold() for cte in outer.expressions}
        if any(cte.alias.casefold() in outer_names for cte in inner.expressions):
            raise CompileError(
                "INSERT source CTE shadows an outer CTE; use distinct CTE names "
                "before materializing Web dependencies"
            )
        combined = exp.With(
            expressions=[*outer.expressions, *inner.expressions],
            recursive=bool(outer.args.get("recursive") or inner.args.get("recursive")),
        )
    else:
        combined = inner
    stmt.expression.set("with_", None)
    stmt.set("with_", combined)
    return stmt


def _check_column_sources(steps, catalog):
    """Predicates on a column declared in column_from must take values from its source.

    products.category, for example, accepts only exact names read from
    categories.name; a literal or LIKE would bypass that lookup.
    """
    lineage = {}
    for step in steps:
        tables = {step.table} if step.route == "web_select" else set()
        for ref in physical_tables(step.ast):
            tables |= lineage.get(ref.name.casefold(), set())
            if catalog.resolve(ref.name):
                tables.add(catalog.resolve(ref.name))
        lineage[step.name.casefold()] = tables
        if step.route != "web_select":
            continue
        sources = catalog.tables[step.table].get("column_from") or {}
        where = step.ast.args.get("where")
        if not sources or where is None:
            continue
        for column in where.find_all(exp.Column):
            source = next((s for c, s in sources.items() if c.casefold() == column.name.casefold()), None)
            if source is None:
                continue
            node = column.parent
            while isinstance(node, (exp.Paren, exp.Trim, exp.Lower, exp.Upper, exp.Cast)):
                node = node.parent
            if isinstance(node, exp.Is):
                continue  # IS [NOT] NULL binds no value
            value = None
            if isinstance(node, exp.In):
                value = node.args.get("query")
            elif isinstance(node, exp.EQ):
                inside = any(c is column for c in node.this.find_all(exp.Column))
                other = node.expression if inside else node.this
                value = other if isinstance(other, (exp.Subquery, exp.Select)) else None
            source_table = source.split(".")[0]
            reads = set()
            for ref in physical_tables(value) if value is not None else []:
                reads |= lineage.get(ref.name.casefold(), set())
                if catalog.resolve(ref.name):
                    reads.add(catalog.resolve(ref.name))
            if source_table not in reads:
                raise CompileError(
                    f"{step.name}: {step.table}.{column.name} takes its values from {source}. "
                    f"Read {source_table} first (match a named or approximate value there, for "
                    f"example with semantic_like on {source}) and bind {column.name} IN "
                    f"(SELECT {source.split('.')[1]} FROM <that CTE>); do not compare it with a "
                    "literal or a text/semantic match."
                )


def _compile_statement(stmt, catalog):
    stmt = _normalize_insert_with(stmt)
    if not isinstance(stmt, (exp.Query, exp.Insert, exp.Update, exp.Delete)):
        raise CompileError(f"Unsupported SQL statement {type(stmt).__name__}")
    if stmt.args.get("into"):
        raise CompileError("SELECT INTO is unsupported; use a CTE")
    for source in stmt.find_all(exp.Table):
        if isinstance(source.this, exp.Func):
            function = (
                source.this.name
                if isinstance(source.this, exp.Anonymous)
                else source.this.sql_name()
            )
            if function.casefold() not in {"range", "generate_series", "unnest"}:
                raise CompileError(
                    f"External table function {function} is not a logical catalog source"
                )
    for cte in stmt.find_all(exp.CTE):
        if catalog.resolve(cte.alias):
            raise CompileError(f"CTE {cte.alias} conflicts with a Web table")
    steps = []
    with_ = stmt.args.get("with_")
    is_dml = isinstance(stmt, (exp.Insert, exp.Update, exp.Delete))
    # Preserve wholly local SQL, including nested and recursive WITH graphs.
    web_refs = [r for r in physical_tables(stmt) if catalog.resolve(r.name)]
    if not is_dml and not web_refs:
        steps.append(_read_step("final_sql", stmt.copy(), catalog, "final_select"))
    else:
        if with_:
            for cte in with_.expressions:
                body = cte.this.copy()
                refs = physical_tables(body)
                recursive = any(r.name.casefold() == cte.alias.casefold() for r in refs)
                if recursive:
                    if not with_.args.get("recursive"):
                        raise CompileError(
                            f"Non-recursive CTE {cte.alias} references itself"
                        )
                    if any(catalog.resolve(r.name) for r in refs):
                        raise CompileError(
                            "Recursive Web I/O is unsupported; materialize its inputs first"
                        )
                if recursive or not any(catalog.resolve(r.name) for r in refs):
                    local = exp.select("*").from_(exp.to_table(cte.alias))
                    local.set(
                        "with_", exp.With(expressions=[cte.copy()], recursive=recursive)
                    )
                    alias_columns = cte.args["alias"].args.get("columns") or []
                    if not recursive and not alias_columns:
                        local = body
                    step = _read_step(cte.alias, local, catalog, "cte_select")
                else:
                    step = _read_step(cte.alias, body, catalog, "cte_select")
                    # A CTE column alias list changes its exposed schema.
                    alias_columns = cte.args["alias"].args.get("columns") or []
                    if alias_columns:
                        raise CompileError(
                            "Web CTE column lists require explicit SELECT aliases"
                        )
                steps.append(step)
        final = stmt.copy()
        final.set("with_", None)
        ctes = (
            {cte.alias.casefold(): cte.this for cte in with_.expressions}
            if with_
            else {}
        )
        steps.append(
            _dml_step(final, catalog, ctes)
            if is_dml
            else _read_step("final_sql", final, catalog, "final_select")
        )
    _check_column_sources(steps, catalog)
    # Bind both the original statement and every executable boundary on empty
    # typed tables. Real semantic functions and adapters are never used here.
    conn = catalog.schema_connection()
    try:
        validation = stmt
        if isinstance(stmt, exp.Insert) and catalog.tables[_target(stmt, catalog)][
            "insert"
        ].get("from"):
            validation = stmt.expression.copy()
            if stmt.args.get("with_"):
                validation.set("with_", stmt.args["with_"].copy())
        conn.execute("EXPLAIN " + validation.sql(dialect=DIALECT))
        for step in steps:
            if step.route in ("web_insert", "web_update", "web_delete"):
                if step.route == "web_insert" and catalog.tables[step.table][
                    "insert"
                ].get("from"):
                    conn.execute("EXPLAIN " + step.ast.expression.sql(dialect=DIALECT))
                else:
                    conn.execute("EXPLAIN " + step.sql)
                continue
            schema = conn.execute("DESCRIBE " + step.sql).fetchall()
            step.output_schema = tuple((row[0], row[1]) for row in schema)
            if step.name != "final_sql":
                conn.execute(
                    f"CREATE TEMP TABLE {identifier(step.name)} AS SELECT * FROM ({step.sql}) q LIMIT 0"
                )
    except Exception as exc:
        raise CompileError(f"SQL binding failed: {exc}") from exc
    finally:
        conn.close()
    _propagate_projection_bounds(steps)
    return ValidatedPlan(steps, stmt.sql(dialect=DIALECT))


def compile_agent_sql(sqls: list[str], config: dict | Catalog) -> list[ValidatedPlan]:
    catalog = config if isinstance(config, Catalog) else Catalog(config)
    plans = []
    try:
        for sql in sqls:
            for stmt in sqlglot.parse(sql or "", read=DIALECT):
                if stmt is not None:
                    plans.append(_compile_statement(stmt, catalog))
    except CompileError:
        raise
    except Exception as exc:
        raise CompileError(f"SQL compilation failed: {exc}") from exc
    if not plans:
        raise CompileError("No executable SQL statement")
    return plans
