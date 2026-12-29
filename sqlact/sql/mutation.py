"""Prepare Web DML using native DuckDB on private, disposable snapshots."""

from __future__ import annotations

import uuid

import pyarrow as pa
from sqlglot import exp

from .catalog import Catalog, identifier
from .compiler import physical_tables
from .contracts import ExecutionError, ExecutionResult, MutationBatch, TypedRelation
from .relational import execute_relation


def _insert_target(node):
    return node.this.this if isinstance(node.this, exp.Schema) else node.this


def _source_columns(select, conn, catalog):
    """Column names (casefolded) that a subquery's FROM and JOIN sources provide,
    or None when a source's columns are unknown."""
    names = set()
    for source in [select.args.get("from_"), *(select.args.get("joins") or [])]:
        if source is None:
            continue
        relation = source.this
        if isinstance(relation, exp.Subquery):
            names.update(name.casefold() for name in relation.this.named_selects)
        elif isinstance(relation, exp.Table) and catalog.resolve(relation.name):
            web = catalog.resolve(relation.name)
            names.update(name.casefold() for name in catalog.column_types(web))
        elif isinstance(relation, exp.Table):
            found = conn.execute(
                "SELECT column_name FROM information_schema.columns"
                " WHERE lower(table_name) = lower(?)",
                [relation.name],
            ).fetchall()
            if not found:
                return None
            names.update(name.casefold() for (name,) in found)
        else:
            return None
    return names


def _bound_in_subquery(col, node, conn, catalog):
    """An unqualified column inside a subquery binds to the innermost scope whose
    sources have it (SQL scoping), so it is not the target's column there."""
    parent = col.parent
    while parent is not None and parent is not node:
        if isinstance(parent, exp.Select):
            names = _source_columns(parent, conn, catalog)
            if names is None:
                return False
            if col.name.casefold() in names:
                return True
        parent = parent.parent
    return False


def _read_query(node, table, catalog, conn):
    cols = catalog.column_types(table)
    canonical = {name.casefold(): name for name in cols}
    target = _insert_target(node)
    alias = target.alias_or_name
    needed = set(catalog.identities[table]) | set(catalog.entry_keys(table))
    operation = "update" if isinstance(node, exp.Update) else "delete"
    spec = catalog.tables[table].get(operation, {})
    import re

    needed.update(
        re.findall(
            r"\{(\w+)\}",
            spec.get("start_url", catalog.tables[table].get("start_url", "")),
        )
    )
    for col in node.find_all(exp.Column):
        name = canonical.get(col.name.casefold())
        if name is not None and (
            (not col.table and not _bound_in_subquery(col, node, conn, catalog))
            or col.table.casefold() in {table.casefold(), alias.casefold()}
        ):
            # Assignment LHS does not require its old value.
            if (
                isinstance(col.parent, exp.EQ)
                and col.parent in node.expressions
                and col is col.parent.this
            ):
                continue
            needed.add(name)
    query = exp.select(
        *(exp.column(c, table=alias) for c in cols if c in needed)
    ).from_(target.copy())
    if not query.expressions:
        query.select(next(iter(cols)), append=True, copy=False)
    if (
        node.args.get("where")
        and not node.args.get("from_")
        and not node.args.get("using")
    ):
        query.set("where", node.args["where"].copy())
    return query


def prepare_mutation(step, conn, catalog: Catalog, read) -> MutationBatch:
    node = step.ast.copy()
    table = step.table
    operation = step.op.upper()
    cfg = catalog.tables[table]
    spec = cfg[step.op]
    types = catalog.column_types(table)
    canonical = {name.casefold(): name for name in types}
    private = "__mutation_" + uuid.uuid4().hex
    token = "__web_row_token"
    old_targets = {}
    source_relations = []
    try:
        if isinstance(node, exp.Insert):
            source = node.expression
            if node.args.get("default"):
                return MutationBatch(
                    operation,
                    table,
                    pa.table({"__input_row": [0]}),
                    omitted_columns=tuple(types),
                )
            if isinstance(source, exp.Query):
                for ref in physical_tables(source):
                    web = catalog.resolve(ref.name)
                    if web:
                        # Source query is a regular Web read or a local graph
                        # over earlier materializations, exactly like SELECT.
                        relation = read(web, source)
                        local = "__insert_source_" + uuid.uuid4().hex
                        data = relation.data
                        if len(set(data.column_names)) < data.num_columns:
                            # INSERT ... SELECT maps columns by position; equal
                            # output names (two identical constants) cannot be
                            # scanned by name, so give them unique ones.
                            data = data.rename_columns(
                                [f"__column_{i}" for i in range(data.num_columns)]
                            )
                        conn.register(local, data)
                        source_relations.append(local)
                        source = exp.select("*").from_(local)
                        break
            if spec.get("from") and not isinstance(node.this, exp.Schema):
                relation = execute_relation(conn, source.sql(dialect="duckdb"))
                return MutationBatch(
                    operation,
                    table,
                    relation.data,
                    value_columns={c: c for c in relation.data.column_names},
                    groups=tuple(catalog.entry_keys(table)),
                )
            columns = (
                [
                    canonical.get(c.name.casefold(), c.name)
                    for c in node.this.expressions
                ]
                if isinstance(node.this, exp.Schema)
                else list(types)
            )
            for col in columns:
                if col not in types:
                    raise ExecutionError(f"{table}: unknown INSERT column {col}")
            presence = []
            has_defaults = isinstance(source, exp.Values) and any(
                isinstance(value, exp.Var) and value.name.upper() == "DEFAULT"
                for row in source.expressions
                for value in row.expressions
            )
            if has_defaults:
                source = source.copy()
                for index, row in enumerate(source.expressions):
                    supplied, expressions = [], []
                    for column, value in zip(columns, row.expressions):
                        if (
                            isinstance(value, exp.Var)
                            and value.name.upper() == "DEFAULT"
                        ):
                            expressions.append(exp.Null())
                        else:
                            supplied.append(column)
                            expressions.append(value)
                    presence.append(tuple(supplied))
                    row.set("expressions", expressions + [exp.Literal.number(index)])
            # DEFAULT is an omission in the website contract. A private NULL
            # placeholder permits local expression binding but is never sent.
            input_columns = columns + (["__input_row"] if has_defaults else [])
            defs = ", ".join(
                f"{identifier(c)} {types.get(c, 'BIGINT')}" for c in input_columns
            )
            conn.execute(f"CREATE TEMP TABLE {identifier(private)} ({defs})")
            node.set(
                "this",
                exp.Schema(
                    this=exp.to_table(private),
                    expressions=[exp.to_identifier(c) for c in input_columns],
                ),
            )
            node.set("expression", source)
            node.set(
                "returning",
                exp.Returning(expressions=[exp.column(c) for c in input_columns]),
            )
            result = execute_relation(conn, node.sql(dialect="duckdb"))
            return MutationBatch(
                operation,
                table,
                result.data,
                value_columns={c: c for c in columns},
                omitted_columns=tuple(c for c in types if c not in columns),
                present_columns=tuple(
                    presence[row["__input_row"]] for row in result.data.to_pylist()
                )
                if has_defaults
                else (),
            )
        query = _read_query(node, table, catalog, conn)
        if catalog.readable(table):
            relation = read(table, query)
        else:
            # Account-scoped constant updates may have no read relation. A
            # WHERE or old-value dependency still needs a truthful read path.
            rhs = (
                [assignment.expression for assignment in node.expressions]
                if isinstance(node, exp.Update)
                else []
            )
            if node.args.get("where") or any(list(x.find_all(exp.Column)) for x in rhs):
                raise ExecutionError(
                    f"{table}: mutation needs old values but the table has no read contract"
                )
            relation = TypedRelation(pa.table({"__singleton": [1]}))
        rows = relation.data.to_pylist()
        # Read-only parent keys are not row identity. Preserve the full original
        # row for adapter target fields, but key mapping uses an internal token.
        for index, row in enumerate(rows):
            old_targets[index] = dict(row)
        defs = ", ".join(
            [f"{identifier(token)} BIGINT"]
            + [f"{identifier(c)} {typ}" for c, typ in types.items()]
        )
        conn.execute(f"CREATE TEMP TABLE {identifier(private)} ({defs})")
        for index, row in enumerate(rows):
            names = [token] + [c for c in types if c in row]
            vals = [index] + [row[c] for c in names[1:]]
            conn.execute(
                f"INSERT INTO {identifier(private)} ({', '.join(map(identifier, names))}) VALUES ({', '.join('?' for _ in names)})",
                vals,
            )
        original = _insert_target(node)
        alias = original.alias_or_name
        replacement = exp.to_table(private)
        replacement.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
        node.set("this", replacement)
        # Unmaterialized Web sources in FROM/subqueries are explicit errors;
        # rewrite must expose their dependencies before preparing a mutation.
        for ref in physical_tables(node):
            if catalog.resolve(ref.name):
                raise ExecutionError(
                    "Materialize Web DML dependencies before mutation preparation"
                )
        changed = (
            [
                canonical[assignment.this.name.casefold()]
                for assignment in node.expressions
            ]
            if isinstance(node, exp.Update)
            else []
        )
        node.set(
            "returning",
            exp.Returning(
                expressions=[exp.column(token)] + [exp.column(c) for c in changed]
            ),
        )
        result = execute_relation(conn, node.sql(dialect="duckdb"))
        output = []
        target_keys = list(
            dict.fromkeys(c for row in old_targets.values() for c in row if c in types)
        )
        for row in result.data.to_pylist():
            old = old_targets[row[token]]
            output.append(
                {
                    **{"__target_" + c: old.get(c) for c in target_keys},
                    **{"__value_" + c: row[c] for c in changed},
                }
            )
        # Construct each array from the typed source/result schema, including
        # the zero-row case, so NULL values do not erase types.
        arrays = {}
        for c in target_keys:
            dtype = relation.data.schema.field(c).type
            arrays["__target_" + c] = pa.array(
                [r["__target_" + c] for r in output], type=dtype
            )
        for c in changed:
            arrays["__value_" + c] = pa.array(
                [r["__value_" + c] for r in output],
                type=result.data.schema.field(c).type,
            )
        return MutationBatch(
            operation,
            table,
            pa.table(arrays),
            target_columns={c: "__target_" + c for c in target_keys},
            value_columns={c: "__value_" + c for c in changed},
        )
    finally:
        conn.execute(f"DROP TABLE IF EXISTS {identifier(private)}")
        for name in source_relations:
            conn.unregister(name)


def _sub_batch(batch, indices):
    """The records of a batch still to be written, in their original order."""
    return MutationBatch(
        batch.operation,
        batch.table,
        batch.rows.take(indices),
        batch.target_columns,
        batch.value_columns,
        batch.omitted_columns,
        batch.groups,
        tuple(batch.present_columns[i] for i in indices) if batch.present_columns else (),
    )


def _stopped_receipts(batch, records, pending, stopped, context):
    """Receipts for the rows a write script could not finish.

    A row whose change was never sent is rejected (nothing changed; the planner may plan again); a row whose
    change was sent but not confirmed is unknown.
    """
    reason = (stopped or {}).get("reason") or "the write script ended without confirming the row"
    committed = set((stopped or {}).get("committed") or [])
    receipts = []
    for index in pending:
        target, values = records[index]
        receipt = {
            "status": "unknown" if index in committed else "rejected",
            "operation": batch.operation,
            "target_index": index,
            "target": target,
            "values": values,
            "evidence": f"The write script stopped: {reason}",
            "responses": [],
            "returned_values": {},
            "landing_url": "",
        }
        receipts.append(receipt)
        context.mutation_receipts.append(receipt)
        context.record("mutation_receipt", **receipt)
    return receipts


def execute_mutation(
    batch,
    catalog,
    session,
    env,
    context=None,
):
    """Run a write through its table's write script; rows the script cannot finish get a receipt that says why."""
    spec = catalog.tables[batch.table][batch.operation.lower()]
    records = list(batch.records())
    if not records:
        return ExecutionResult.from_receipts([])
    if not spec.get("script") or context is None:
        raise ExecutionError(f"{batch.operation} on {batch.table} has no write script")
    session.sync_cookies(env)
    cfg = catalog.tables[batch.table]
    base = spec.get("start_url") or cfg.get("start_url") or session.base_url
    for key, value in (records[0][1] | records[0][0]).items():
        base = base.replace("{" + key + "}", str(value))
    if "{" in base:
        base = session.base_url
    if base.startswith("/"):
        base = session.base_url.rstrip("/") + base    # a page address without the site part, as reads take it
    from .endpoint_tools import origin

    try:
        origin(base)
    except ValueError:
        # Nothing was sent: the planner is told, and can name the page again.
        raise ExecutionError(
            f"{batch.operation} on {batch.table} needs the page's full address on this website, "
            f"as the table's reads return it; got {base[:200]!r}"
        ) from None
    try:
        from .table_scripts import run_write_script

        done, pending, _notes, stopped = run_write_script(batch, spec, session, context, base, catalog, env)
        if pending:
            done = done + _stopped_receipts(batch, records, pending, stopped, context)
        return ExecutionResult.from_receipts(done)
    finally:
        # Receipts are persisted as targets finish, before cookies or later
        # actions can fail.
        session.invalidate()
        session.sync_to_browser(env)
