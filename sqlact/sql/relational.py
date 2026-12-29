"""Typed local relations; DuckDB preserves expression and NULL semantics."""

from __future__ import annotations

import uuid
import pandas as pd
from sqlglot import exp

from .catalog import Catalog, identifier
from .contracts import ExecutionError, LocalSQLError, TypedRelation
from .compiler import physical_tables


def execute_relation(conn, sql: str) -> TypedRelation:
    try:
        return TypedRelation(conn.execute(sql).fetch_arrow_table())
    except Exception as exc:
        raise LocalSQLError(f"Local SQL execution failed: {exc}") from exc


def typed_candidates(
    conn, frame, table: str, catalog: Catalog, required
) -> TypedRelation:
    frame = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    types = catalog.column_types(table)
    canonical = {c.casefold(): c for c in types}
    grouped = {}
    for column in frame.columns:
        name = canonical.get(str(column).casefold(), str(column))
        if name in grouped:
            existing = grouped[name]
            conflict = (
                existing.notna() & frame[column].notna() & (existing != frame[column])
            )
            if conflict.any():
                raise ExecutionError(
                    f"{table}: conflicting case-equivalent column {name}"
                )
            grouped[name] = existing.combine_first(frame[column])
        else:
            grouped[name] = frame[column]
    frame = pd.DataFrame(grouped, index=frame.index)
    missing = [c for c in required if c not in frame.columns]
    if missing and not frame.empty:
        raise ExecutionError(f"{table}: missing required candidate fields {missing}")
    for column in missing:
        frame[column] = pd.Series(dtype="object")
    columns = [c for c in frame.columns if c in types]
    if not columns:
        raise ExecutionError(f"{table}: acquisition returned no declared columns")
    name = "__typed_" + uuid.uuid4().hex
    conn.register(name, frame[columns])
    try:
        projection = ", ".join(
            f"CAST({identifier(c)} AS {types[c]}) AS {identifier(c)}" for c in columns
        )
        return execute_relation(conn, f"SELECT {projection} FROM {identifier(name)}")
    finally:
        conn.unregister(name)


def replay_read(conn, plan, candidates: TypedRelation) -> TypedRelation:
    name = "__read_" + uuid.uuid4().hex
    conn.register(name, candidates.data)
    node = plan.ast.copy()
    for ref in physical_tables(node):
        if ref.name.casefold() == plan.table.casefold():
            old_alias = ref.alias_or_name
            ref.set("this", exp.to_identifier(name))
            if not ref.alias:
                ref.set("alias", exp.TableAlias(this=exp.to_identifier(old_alias)))
    navigation_columns = [
        c for c in plan.navigation_columns if c in candidates.data.column_names
    ]
    # Preserve source evidence only for a simple row-preserving projection.
    simple = (
        isinstance(node, exp.Select)
        and not any(
            node.args.get(k)
            for k in ("distinct", "group", "having", "qualify", "joins")
        )
        and not any(node.find_all(exp.AggFunc, exp.Window))
    )
    additions = []
    public_names = (
        [item.alias_or_name for item in node.expressions]
        if isinstance(node, exp.Select)
        else []
    )
    if simple:
        alias = node.args["from_"].this.alias_or_name
        for column in navigation_columns:
            if column not in public_names:
                added = "__nav_" + column
                additions.append((column, added))
                node.append(
                    "expressions", exp.alias_(exp.column(column, table=alias), added)
                )
    try:
        result = execute_relation(conn, node.sql(dialect="duckdb"))
    finally:
        conn.unregister(name)
    # DuckDB names an unaliased column as declared (SKU), whatever case the
    # query used (p.sku).
    output_names = {c.casefold(): c for c in result.data.column_names}

    def output(projection):
        name = projection.alias_or_name
        return output_names.get(name.casefold(), name)

    if simple:
        canonical = {c.casefold(): c for c in candidates.data.column_names}
        source_columns = {}
        for projection in plan.ast.expressions:
            value = projection.this if isinstance(projection, exp.Alias) else projection
            if isinstance(value, exp.Column) and not isinstance(value.this, exp.Star):
                source_columns[canonical.get(value.name.casefold(), value.name)] = output(
                    projection
                )
        for row_index, row in enumerate(result.data.to_pylist()):
            urls = {c: row.get(c, row.get("__nav_" + c)) for c in navigation_columns}
            urls = {c: value for c, value in urls.items() if value is not None}
            if urls:
                result.navigation.append(
                    {
                        "table": plan.table,
                        "row_index": row_index,
                        # Lookup provenance belongs to the original logical
                        # fields; a SQL output alias must not erase its key.
                        "row": {
                            source: row[output]
                            for source, output in source_columns.items()
                        },
                        "urls": urls,
                    }
                )
    if additions:
        result.data = result.data.drop([alias for _column, alias in additions])
    columns = {}
    for projection in plan.ast.expressions:
        value = projection.this if isinstance(projection, exp.Alias) else projection
        if isinstance(value, exp.Column) and not isinstance(value.this, exp.Star):
            columns[output(projection)] = value.name
    result.navigation.extend(
        {**item, "columns": columns} for item in candidates.navigation
    )
    return result


def _local_listing_navigation(node, relations):
    """Retain contributing listing sources and translate plain-column ordering."""
    from sqlglot.optimizer.scope import build_scope

    fallback = [
        item
        for ref in physical_tables(node)
        for item in getattr(relations.get(ref.name.casefold()), "navigation", [])
        if item.get("listing_url")
    ]
    scope = build_scope(node) if isinstance(node, exp.Select) else None
    if not scope:
        return fallback
    sources = {
        alias.casefold(): relations[source.name.casefold()]
        for alias, (_ref, source) in scope.selected_sources.items()
        if isinstance(source, exp.Table) and source.name.casefold() in relations
    }
    if len(sources) != len(scope.selected_sources):
        return fallback

    def belongs(column, alias):
        if column.table:
            return column.table.casefold() == alias
        owners = [
            key
            for key, relation in sources.items()
            if column.name.casefold()
            in {c.casefold() for c in relation.data.column_names}
        ]
        return owners == [alias]

    aliases = {
        p.alias.casefold(): p.this for p in node.expressions if isinstance(p, exp.Alias)
    }
    output = []
    for alias, relation in sources.items():
        for item in relation.navigation:
            if not item.get("listing_url"):
                continue
            inherited = {
                k.casefold(): v
                for k, v in item.get(
                    "columns", {c: c for c in relation.data.column_names}
                ).items()
            }
            columns, contributes = {}, False
            for projection in node.expressions:
                value = (
                    projection.this if isinstance(projection, exp.Alias) else projection
                )
                if isinstance(value, exp.Star) or (
                    isinstance(value, exp.Column)
                    and isinstance(value.this, exp.Star)
                    and (not value.table or value.table.casefold() == alias)
                ):
                    columns.update(inherited)
                    contributes = True
                elif isinstance(value, exp.Column) and belongs(value, alias):
                    contributes = True
                    if value.name.casefold() in inherited:
                        columns[projection.alias_or_name] = inherited[
                            value.name.casefold()
                        ]
                elif any(belongs(c, alias) for c in value.find_all(exp.Column)):
                    contributes = True
            ordering = []
            for term in (
                node.args["order"].expressions if node.args.get("order") else []
            ):
                column = term.this
                if isinstance(column, exp.Column) and not column.table:
                    column = aliases.get(column.name.casefold(), column)
                if (
                    not isinstance(column, exp.Column)
                    or not belongs(column, alias)
                    or column.name.casefold() not in inherited
                ):
                    ordering = []
                    break
                ordering.append(
                    {
                        "expression": inherited[column.name.casefold()],
                        "direction": "DESC" if term.args.get("desc") else "ASC",
                        "nulls_first": term.args.get("nulls_first"),
                    }
                )
            if contributes or ordering:
                updated = {**item, "columns": columns}
                if node.args.get("order"):
                    updated.pop("order", None)
                if ordering:
                    updated["order"] = ordering
                output.append(updated)
    return output or fallback


def execute_local(conn, node, relations):
    """Carry row provenance through ordinary local selection/projection/joins.

    Private input row tokens participate only in a row-preserving query, and
    are removed from its public result. Aggregation/distinct/window boundaries
    retain collection evidence but never invent an individual source row.
    """
    from sqlglot.optimizer.scope import build_scope

    relations = {name.casefold(): relation for name, relation in relations.items()}
    listings = _local_listing_navigation(node, relations)
    simple = (
        isinstance(node, exp.Select)
        and not any(
            node.args.get(k) for k in ("distinct", "group", "having", "qualify")
        )
        and not any(node.find_all(exp.AggFunc, exp.Window))
    )
    scope = build_scope(node) if simple else None
    sources = list(scope.selected_sources.items()) if scope else []
    if not sources or any(
        not isinstance(source, exp.Table) or source.name.casefold() not in relations
        for _alias, (_reference, source) in sources
    ):
        result = execute_relation(conn, node.sql(dialect="duckdb"))
        result.navigation = listings
        return result
    query = node.copy()
    scope = build_scope(query)
    token = "__lineage_" + uuid.uuid4().hex
    inputs = []
    registered = []
    try:
        for index, (alias, (_reference, source)) in enumerate(
            scope.selected_sources.items()
        ):
            relation = relations[source.name.casefold()]
            private = "__lineage_input_" + uuid.uuid4().hex
            import pyarrow as pa

            conn.register(
                private,
                relation.data.append_column(
                    token, pa.array(range(relation.data.num_rows), type=pa.int64())
                ),
            )
            registered.append(private)
            source.set("this", exp.to_identifier(private))
            if not source.alias:
                source.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
            output_token = token + "_" + str(index)
            inputs.append((alias, output_token, relation))
        for item in query.expressions:
            star = (
                item
                if isinstance(item, exp.Star)
                else item.this
                if isinstance(item, exp.Column) and isinstance(item.this, exp.Star)
                else None
            )
            if star is not None:
                star.set(
                    "except_",
                    list(star.args.get("except_") or []) + [exp.column(token)],
                )
        for alias, output_token, _relation in inputs:
            query.append(
                "expressions", exp.alias_(exp.column(token, table=alias), output_token)
            )
        result = execute_relation(conn, query.sql(dialect="duckdb"))
        for row_index, row in enumerate(result.data.to_pylist()):
            for _alias, output_token, relation in inputs:
                source_index = row.get(output_token)
                if source_index is None:
                    continue
                for evidence in relation.navigation:
                    if evidence.get("row_index") == source_index:
                        result.navigation.append({**evidence, "row_index": row_index})
        result.data = result.data.drop(
            [token_name for _alias, token_name, _relation in inputs]
        )
        result.navigation.extend(listings)
        return result
    finally:
        for name in registered:
            conn.unregister(name)
