"""Perform a write of a table spec for a function call, with the engine's checks and receipts but without SQL."""

import json
from urllib.parse import urljoin

import pyarrow as pa

from baselines.codex_functions.actions import actions
from sqlact.sql.contracts import MutationBatch
from sqlact.sql.endpoint_tools import origin
from sqlact.sql.mutation import execute_mutation


class Writer:
    """Performs the writes of one website."""

    def __init__(self, catalog, session, context, env):
        self.catalog, self.session, self.context, self.env = catalog, session, context, env
        self.actions = {a.name: a for a in actions(catalog)}
        self.previous = {}

    def _validate(self, action, item):
        if not isinstance(item, dict) or item.keys() - action.fields.keys():
            raise ValueError(f"Expected a dictionary with keys from {list(action.fields)}")
        if any(item.get(key) in (None, "") for key in action.targets):
            raise ValueError(f"Supply the original target fields {list(action.targets)}")
        base = self.catalog.config["base_url"]
        for key, value in item.items():
            if value is None:
                continue
            kind = action.fields[key]
            if type(value) not in {"TEXT": (str,), "DATE": (str,), "INT": (int,), "DOUBLE": (float, int)}[kind]:
                raise ValueError(f"Invalid value for {key}")
            if (key.endswith("_url") and key not in ("external_url", "homepage_url")
                    and origin(urljoin(base, value)) != origin(base)):
                raise ValueError(f"{key} must be on the current website")
        if "quantity" in item and item["quantity"] is not None and item["quantity"] <= 0:
            raise ValueError("Expected a positive quantity")

    def write(self, name, items):
        action = self.actions[name]
        if not isinstance(items, list):
            raise ValueError("Expected a list of dictionaries")
        for item in items:
            self._validate(action, item)
        self.context.record("function_write", action=name, targets=len(items))
        keys = [(name, json.dumps(item, sort_keys=True)) for item in items]
        # An item that an earlier call already sent is not sent again. Equal items in one call all count.
        receipts = [None] * len(keys)
        pending = []
        for i, key in enumerate(keys):
            if key in self.previous:
                receipts[i] = dict(self.previous[key], target_index=i, reused=True)
            else:
                pending.append(i)
        if not pending:
            return receipts
        names = [k for k in action.fields if any(k in items[i] for i in pending)]
        values = {k: [items[i].get(k) for i in pending] for k in names}
        # An action without arguments still has one target.
        batch = MutationBatch(action.operation.upper(), action.resource,
                              pa.table(values or {"__index": pending}),
                              target_columns={k: k for k in action.targets},
                              value_columns={k: k for k in names if k not in action.targets},
                              present_columns=tuple(tuple(items[i]) for i in pending))
        with self.session.at_origin(self.catalog.config["base_url"]):
            result = execute_mutation(batch, self.catalog, self.session, self.env, self.context)
        for receipt in result.relation.data.to_pylist():
            index = pending[receipt["target_index"]]
            public = {k: receipt[k] for k in ("status", "evidence", "landing_url", "returned_values")}
            public.update(target_index=index, reused=False)
            receipts[index] = public
            if public["status"] in ("confirmed", "unknown"):
                self.previous[keys[index]] = public
        return receipts
