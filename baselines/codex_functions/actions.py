"""Generate the Python functions that change a website, from the write scripts of its table spec."""

import ast
import re
from dataclasses import dataclass
from textwrap import dedent

from baselines.codex_functions.generator import _prose


@dataclass(frozen=True)
class Action:
    name: str
    resource: str
    operation: str
    fields: dict
    source: str | None
    doc: str
    targets: tuple[str, ...]


def actions(catalog):
    """The writes of a table spec. Each function has the name of the script that performs the write."""
    for resource, table in catalog.tables.items():
        for operation in ("insert", "update", "delete"):
            spec = table.get(operation)
            if not spec or not spec.get("script"):
                continue
            source = spec.get("from")
            types = catalog.column_types(source or resource)
            # An update or a delete names its record by the fields in the address of the record's page.
            template = spec.get("start_url") or table.get("start_url", "")
            targets = tuple(dict.fromkeys(re.findall(r"\{(\w+)\}", template))) if operation != "insert" else ()
            names = types if source else [*targets, *spec.get("columns", [])]
            # A field that can only be written has no type in the catalog.
            fields = {key: types.get(key, "TEXT") for key in names}
            script = "\n".join(spec["script"]["source"])
            function, = (f for f in ast.parse(script).body
                         if isinstance(f, ast.FunctionDef) and not f.name.startswith("_"))
            logical = table["logical"]
            description = logical.get("description", "").replace("INSERT ", "This action ")
            notes = [line for line in _prose([description, logical.get("operations", {}).get(operation),
                                              table.get("notes", {}).get("table")])
                     if not line.startswith("FROM ")]
            if source:
                notes.append(f"Pass the list from list_{source}(). An empty list does nothing. "
                             "Any nonempty list triggers the action once for the entire current collection.")
            else:
                if targets:
                    notes.append("Identify the item with " + ", ".join(targets) + ".")
                notes.append("Pass keyword arguments for one action or items as a list of dictionaries. "
                             "Each dictionary takes the same keys as the keyword arguments.")
                for field in catalog.columns[resource]:
                    if field.name in fields:
                        meaning = " ".join(_prose([field.description]))
                        if meaning:
                            notes.append(f"- {field.name} — {meaning}")
            notes.append("Returns a list of receipts in input order with status, evidence, landing_url and "
                         "returned_values. Status is confirmed, rejected or unknown. Check the site if unknown. "
                         "Identical confirmed or uncertain actions from earlier calls will not be sent again.")
            yield Action(function.name, resource, operation, fields, source, "\n".join(notes), targets)


def generate_actions(catalog, module):
    """The module, and the list of functions for the prompt (empty if the table spec has no writes)."""
    code = [dedent(f'''\
        """Website actions for the current login. See help(function) for details."""

        from {module} import _call, IncompleteRead


        def _write(action, items, **fields):
            values = {{k: v for k, v in fields.items() if v is not None}}
            if items is not None and values:
                raise ValueError("Pass items or individual arguments, not both")
            try:
                return _call("write", action=action, items=[values] if items is None else items)
            except IncompleteRead as exc:
                raise ValueError(str(exc)) from None
        ''')]
    index = [f"import {module}_actions"]
    available = list(actions(catalog))
    for action in available:
        args = ["items: list[dict]"]
        if not action.source:
            args[0] += " | None = None"
            args.append("*")
            for key, kind in action.fields.items():
                dtype = {"INT": "int", "DOUBLE": "float", "TEXT": "str", "DATE": "str"}[kind]
                args.append(f"{key}: {dtype} | None = None")
        signature = f"{action.name}({', '.join(args)}) -> list[dict]"
        validate = ('    if not isinstance(items, list):\n        raise ValueError("Pass a list of items")\n'
                    if action.source else "")
        code.append(f"def {signature}:\n    {action.doc!r}\n{validate}    return _write({action.name!r}, **locals())\n")
        names = ["items"] if action.source else ["items=None", "*", *action.fields]
        index.append(f"{action.name}({', '.join(names)})")
    source = "\n\n".join(code)
    compile(source, f"{module}_actions.py", "exec")
    return source, "\n".join(index) if available else ""
