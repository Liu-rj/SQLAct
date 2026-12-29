"""Logical metadata and physical site contracts from one configuration."""

from __future__ import annotations

import re
from dataclasses import dataclass

import duckdb
import sqlglot
from sqlglot import exp


def identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass(frozen=True)
class Column:
    name: str
    sql_type: str
    description: str = ""


class Catalog:
    def __init__(self, config: dict):
        self.config = config
        self.tables = config.get("tables", {})
        self.columns: dict[str, list[Column]] = {}
        self.identities: dict[str, tuple[str, ...]] = {}
        self.ddl = config.get("schema", "")
        self.statements = (
            sqlglot.parse(self.ddl, read="duckdb") if self.ddl.strip() else []
        )
        for stmt in self.statements:
            if not isinstance(stmt, exp.Create) or not isinstance(
                stmt.this, exp.Schema
            ):
                continue
            table = stmt.this.this.name
            cfg = self.tables.get(table, {})
            notes = (cfg.get("notes") or {}).get("columns", {})
            columns = []
            primary = []
            for node in stmt.this.expressions:
                if isinstance(node, exp.ColumnDef):
                    columns.append(
                        Column(
                            node.name,
                            node.args["kind"].sql(dialect="duckdb"),
                            notes.get(node.name, {}).get("description", ""),
                        )
                    )
                    if any(
                        isinstance(c.args.get("kind"), exp.PrimaryKeyColumnConstraint)
                        for c in node.args.get("constraints", [])
                    ):
                        primary.append(node.name)
                elif isinstance(node, exp.PrimaryKey):
                    primary.extend(c.name for c in node.expressions)
            self.columns[table] = columns
            self.identities[table] = tuple(cfg.get("row_identity", primary))
        for table, cfg in self.tables.items():
            self.columns.setdefault(
                table, [Column(c, "VARCHAR") for c in cfg.get("columns", [])]
            )
            self.identities.setdefault(table, tuple(cfg.get("row_identity", [])))

    def resolve(self, name: str) -> str | None:
        return next(
            (table for table in self.tables if table.casefold() == name.casefold()),
            None,
        )

    def entry_keys(self, table: str) -> tuple[str, ...]:
        cfg = self.tables[table]
        explicit = cfg.get("entry_keys")
        if explicit is not None:
            return tuple(explicit)
        return tuple(
            dict.fromkeys(re.findall(r"\{([A-Za-z_]\w*)\}", cfg.get("start_url", "")))
        )

    def navigation_keys(self, table: str) -> tuple[str, ...]:
        cfg = self.tables[table]
        if "navigation_keys" in cfg:
            return tuple(cfg["navigation_keys"])
        entry = self.entry_keys(table)
        return tuple(
            c.name
            for c in self.columns[table]
            if c.name not in entry
            and (c.name == "page_url" or c.name.endswith("_page_url"))
        )

    def readable(self, table: str) -> bool:
        """A table is readable when it has a read contract (an endpoint_read binding or read script)."""
        return "endpoint_read" in self.tables.get(table, {})

    def logical_view(self) -> str:
        lines = ["Logical catalog (SQL uses the DuckDB dialect):"]
        # Site notes: facts that span tables (or, in a combined config, sites).
        site_notes = (self.config.get("site_notes") or "").strip()
        if site_notes:
            lines.append("Site notes:")
            lines.extend(f"  {line.strip()}" for line in site_notes.splitlines() if line.strip())
        for stmt in self.statements:
            if stmt is not None:
                clean = stmt.copy()
                for node in clean.walk():
                    node.comments = None
                lines.append(clean.sql(dialect="duckdb") + ";")
        for table, cfg in self.tables.items():
            logical = cfg.get("logical", {})
            description = logical.get("description", "")
            lines.append(f"Table {table}: {description}")
            # The table note: what a row is and facts that span its columns.
            table_note = ((cfg.get("notes") or {}).get("table") or "").strip()
            if table_note:
                lines.append(f"  Note: {table_note}")
            for note in logical.get("efficiency_notes", []):
                lines.append(f"  Efficiency: {note}")
            if logical.get("navigation_notes"):
                lines.append(f"  Navigation base URL: {self.config.get('base_url', '')}")
                for note in logical["navigation_notes"]:
                    lines.append(f"  Navigation: {note}")
            for col in self.columns[table]:
                if col.description:
                    lines.append(f"  {col.name}: {col.description}")
            for column, source in (cfg.get("column_from") or {}).items():
                lines.append(
                    f"  {column} takes its values from {source}: filter {column} only with "
                    f"values read from {source.split('.')[0]} (IN or = a subquery over that "
                    "read), never with a literal or a text/semantic match."
                )
            lines.append(f"  Entry keys: {list(self.entry_keys(table))}")
            lines.append(f"  Navigation keys: {list(self.navigation_keys(table))}")
            lines.append(f"  Row identity: {list(self.identities[table])}")
            if self.readable(table):
                lines.append(
                    "  SELECT: readable; predicates, ordering and bounds are SQL semantics."
                )
                if cfg.get("candidate_requires_any"):
                    lines.append(
                        "  Read scope: select rows by at least one of "
                        f"{cfg['candidate_requires_any']} using equality, IN, literal text matching, or semantic_like. "
                        "An unconstrained enumeration is unavailable."
                    )
            for op in ("insert", "update", "delete"):
                if op not in cfg:
                    continue
                spec = cfg[op]
                semantics = (logical.get("operations") or {}).get(op, "")
                lines.append(
                    f"  {op.upper()}: columns {spec.get('columns', [])}. {semantics}"
                )
                if spec.get("from"):
                    lines.append(f"    Consumes rows of {spec['from']}.")
        return "\n".join(lines)

    def schema_connection(self):
        """Only types are needed for binding; no remote I/O or live judges."""
        conn = duckdb.connect()
        for table, columns in self.columns.items():
            defs = ", ".join(f"{identifier(c.name)} {c.sql_type}" for c in columns)
            if defs:
                conn.execute(f"CREATE TABLE {identifier(table)} ({defs})")
        for function in ("semantic_like", "satisfy"):
            conn.create_function(
                function, lambda a, b: False, ["VARCHAR", "VARCHAR"], "BOOLEAN"
            )
        return conn

    def column_types(self, table: str) -> dict[str, str]:
        return {c.name: c.sql_type for c in self.columns[table]}
