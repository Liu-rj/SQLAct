"""Values exchanged between compilation, acquisition and execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
import time
import json
from pathlib import Path

import pyarrow as pa


class ExecutionError(RuntimeError):
    """An execution failure, never a successful empty relation."""


class ExecutionIncomplete(ExecutionError):
    """A step stopped without completing its promised read/write effect."""


class IncompleteRead(ExecutionIncomplete):
    pass


class UnsupportedRead(ExecutionError):
    pass


class LocalSQLError(ExecutionError):
    """The plan's own SQL failed locally (a type, cast or format error, or a
    scalar subquery with several rows); a planner repair turn may correct it."""


@dataclass
class TypedRelation:
    data: pa.Table
    navigation: list[dict[str, Any]] = field(default_factory=list)

    @property
    def schema(self):
        return self.data.schema

    def dataframe(self):
        return self.data.to_pandas()


@dataclass
class ReadResult:
    relation: TypedRelation
    completion: Literal["exhausted", "proven_bound", "incomplete"]
    unresolved_fields: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def require_complete(self) -> TypedRelation:
        if self.completion == "incomplete" or self.unresolved_fields:
            raise IncompleteRead(
                f"Read incomplete: fields={self.unresolved_fields}; "
                f"diagnostics={self.diagnostics}"
            )
        return self.relation


@dataclass
class ExecutionResult:
    """The common agent boundary: candidate rows or per-target receipt rows."""

    status: Literal["complete", "incomplete", "failed"]
    relation: TypedRelation
    evidence: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_receipts(cls, receipts):
        states = [r["status"] for r in receipts]
        status = (
            "complete"
            if all(s == "confirmed" for s in states)
            else "incomplete"
            if any(s in {"confirmed", "unknown"} for s in states)
            else "failed"
        )
        keys = list(dict.fromkeys(k for row in receipts for k in row))
        normalized = [{k: row.get(k) for k in keys} for row in receipts]
        relation = TypedRelation(
            pa.Table.from_pylist(normalized)
            if receipts
            else pa.table({"status": pa.array([], type=pa.string())})
        )
        return cls(
            status,
            relation,
            evidence=[e for r in receipts for e in r.get("responses", [])],
        )

    def require_complete(self):
        if self.status != "complete":
            raise ExecutionIncomplete(f"Execution {self.status}: {self.diagnostics}")
        return self.relation


@dataclass
class MutationBatch:
    operation: str
    table: str
    rows: pa.Table
    target_columns: dict[str, str] = field(default_factory=dict)
    value_columns: dict[str, str] = field(default_factory=dict)
    omitted_columns: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    present_columns: tuple[tuple[str, ...], ...] = ()

    def records(self):
        for index, row in enumerate(self.rows.to_pylist()):
            present = (
                set(self.present_columns[index])
                if self.present_columns
                else set(self.value_columns)
            )
            yield (
                {name: row[column] for name, column in self.target_columns.items()},
                {
                    name: row[column]
                    for name, column in self.value_columns.items()
                    if name in present
                },
            )


@dataclass
class ExecutionContext:
    read_only: bool = False
    deadline: float | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    mutation_receipts: list[dict[str, Any]] = field(default_factory=list)
    outcome: dict[str, Any] | None = None
    trace_path: str | None = None

    def remaining(self, maximum: float = 30) -> float:
        if self.deadline is None:
            return maximum
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ExecutionError("Task deadline exceeded")
        return min(maximum, remaining)

    def record(self, phase: str, **details):
        event = {"phase": phase, "time": time.monotonic(), **details}
        self.trace.append(event)
        if self.trace_path:
            path = Path(self.trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps(event, default=str, ensure_ascii=False) + "\n")
