"""Read one table of a table spec for a function call: no SQL is planned, and no page is fetched ahead."""

from copy import deepcopy
from types import SimpleNamespace
from urllib.parse import quote, urljoin

import pandas as pd

from baselines.codex_functions.generator import controls
from sqlact.sql.contracts import IncompleteRead
from sqlact.sql.endpoint_executor import (
    _append_url_params,
    _bind_base_url,
    _bound_query_params,
    _endpoint_order_params,
)
from sqlact.sql.endpoint_tools import EndpointTools
from sqlact.sql.read_acquisition import ReadAcquisition, ReadSource
from sqlact.sql.relational import typed_candidates
from sqlact.sql.table_scripts import run_read_script


def entry_rows(keys, args):
    """The records to read, from a value or a list of values per key."""
    values = []
    for key in keys:
        value = args[key]
        items = value if isinstance(value, list) else [value]
        if any(not isinstance(v, (str, int, float)) or v == "" for v in items):
            raise ValueError(f"Missing or invalid argument {key}")
        values.append(items)
    if not values:
        return [{}]
    if len(set(map(len, values))) != 1:
        raise ValueError("Entry lists must have the same length")
    return [dict(zip(keys, row)) for row in dict.fromkeys(zip(*values))]


class NativePages(ReadAcquisition):
    """The pages of a listing, one at a time, read by the engine's parser without its rules for stopping early."""

    def __init__(self, session, context, base, table, required, identity):
        self.session = session
        self.tools = EndpointTools(session, context, base, max_requests=1000, mode="read")
        self.plan = SimpleNamespace(table=table, required_columns=required, identity=identity)
        self._speculative = {}

    def _bound_reached(self, source):
        return None

    def frames(self, source):
        self.tools.allow_read_url(source.url)
        for _ in range(500):
            source.rows.clear()
            self._page(source)
            if source.state not in ("pending", "complete"):
                raise IncompleteRead(f"{source.state}: {source.reason}")
            if source.rows or source.reason == "declared_empty":
                yield source.rows
            if source.state == "complete":
                return
        raise IncompleteRead("Page budget exhausted")


class Reader:
    """Reads the tables of one website."""

    def __init__(self, catalog, session, context, conn):
        self.catalog, self.session, self.context, self.conn = catalog, session, context, conn
        self.base = catalog.config["base_url"].rstrip("/")

    def _navigation(self, read, key, value):
        nav = read["navigation_source"]
        if key.endswith("_url"):
            return value, {}
        urls = list(dict.fromkeys(
            row[nav["url_column"]] for records, _ in self.read(nav["table"], {}) for row in records
            if row[nav["column"]] == value and row[nav["url_column"]]
        ))
        if len(urls) != 1:
            raise ValueError(f"Expected one {key} for {value!r}, found {len(urls)}. Pass its canonical URL.")
        return urls[0], {key: value}

    def _listing(self, table, read, options):
        rules = controls(read)
        route = read["url"]
        context = {}
        sort = {}
        if "direction" in options and "order_by" not in options:
            raise ValueError("direction needs order_by")
        if "order_by" in options:
            direction = options.get("direction", "asc").lower()
            sort, supported = _endpoint_order_params(read, [
                {"expression": options["order_by"], "direction": direction}
            ])
            if not supported or direction not in ("asc", "desc"):
                raise ValueError("Unsupported native sort")
            route["fixed"] = rules["order_by"].get("url", {}).get("base", route["fixed"])
        if "page_size" in options:
            size = options["page_size"]
            if type(size) is not int or not 1 <= size <= read["pagination"]["max_page_size"]:
                raise ValueError("Unsupported page_size")
            read["pagination"]["max_page_size"] = size
        nav = [k for k in options if rules[k].get("url", {}).get("via") == "nav_index"]
        if len(nav) > 1 or (nav and "search" in options):
            raise ValueError("Choose one category, category URL or search string")
        if nav:
            route["fixed"], context = self._navigation(read, nav[0], options[nav[0]])
        if table.get("candidate_requires_any") and not (nav or options.get("search")):
            raise ValueError("This listing requires a category, category URL or search")
        bound = []
        for key, value in options.items():
            if key in nav or key in ("order_by", "direction", "page_size"):
                continue
            rule = rules[key]
            if rule.get("requires_binding") and rule["requires_binding"] not in [k.removesuffix("_url") for k in nav]:
                raise ValueError(f"{key} requires {rule['requires_binding']}")
            if "interval" in rule:
                upper = key.endswith("_max")
                var = rule["interval"]["upper" if upper else "lower"]
                bound.append(({"operator": "<=" if upper else ">="}, rule, {var: str(value)}))
            else:
                bound.append(({}, rule, {"$v": str(value), "$kw": str(value)}))
        url = _bind_base_url(read, bound, sort, None, self.session)
        if not isinstance(url, str):
            raise IncompleteRead("Could not resolve native control URL")
        landing = route.get("landing")
        if landing:
            landing = _append_url_params(landing, _bound_query_params(read, bound) | sort)
        return url, context, None, landing or url

    def _source(self, table, read, entry, options):
        route = read["url"]
        if route["source"] == "fixed":
            url, context, resolver, landing = self._listing(table, read, options)
        else:
            key = route.get("key") or route["resolve"]["via_page"]
            url = str(entry[key])
            rule = read.get("key_resolution", {}).get(key)
            if rule:
                url = rule["template"].replace("{value}", quote(url, safe=""))
            elif not url.startswith(("/", "http://", "https://")):
                raise ValueError(f"Expected a site URL for {key}")
            resolver, context, landing = route.get("resolve"), entry, url
            if "suffix" in route:
                url = url.rstrip("/") + "/" + route["suffix"].lstrip("/")
                landing = url
            if "page_size" in options:
                size = options["page_size"]
                if type(size) is not int or not 1 <= size <= read["pagination"]["max_page_size"]:
                    raise ValueError("Unsupported page_size")
                read["pagination"]["max_page_size"] = size
        return ReadSource(0, 0, urljoin(self.base + "/", url), read, context, resolver,
                          urljoin(self.base + "/", landing))

    def read(self, name, args):
        table = self.catalog.tables[name]
        spec = table["endpoint_read"]
        options = {k: v for k, v in args.items() if k not in (*table["entry_keys"], "columns") and v is not None}
        if options.keys() - controls(spec).keys():
            raise ValueError("Unknown control for this function")
        entries = entry_rows(table["entry_keys"], args)
        types = self.catalog.column_types(name)
        columns = args.get("columns")
        if columns is None:
            columns = list(types)
        if not isinstance(columns, list) or not columns or set(columns) - set(types) or len(set(columns)) != len(columns):
            raise ValueError(f"Select fields by name from {list(types)}")
        self.context.record("function_read", table=name, keys=len(entries), columns=columns, controls=list(options))

        def records(rows):
            data = pd.DataFrame(rows, columns=list(types))
            return typed_candidates(self.conn, data[columns], name, self.catalog, columns).data.to_pylist()

        if not entries:
            if not spec.get("pagination"):
                yield records([]), {}
            return
        if spec.get("script"):
            # A table can have an address of its own, such as the search service behind the map.
            start = table.get("start_url", "")
            base = start if start.startswith(("https://", "http://")) and "{" not in start else self.base
            plan = SimpleNamespace(table=name, required_columns=columns, entries=[[(base, e) for e in entries]])
            with self.session.at_origin(base):
                rows, _ = run_read_script(plan, spec, self.session, self.context, base, self.catalog)
            yield records(rows), {}
            return

        identity = self.catalog.identities[name]
        pages = NativePages(self.session, self.context, self.base, name, columns, identity)
        combined = []
        for entry in entries:
            read = deepcopy(spec)
            read["_required_fields"] = sorted((set(columns) | set(identity)) & set(read["fields"]))
            source = self._source(table, read, entry, options)
            iterator = pages.frames(source)
            while True:
                with self.session.at_origin(self.base):
                    rows = next(iterator, None)
                if rows is None:
                    break
                if read.get("pagination"):
                    yield records(rows), {"landing_url": source.landing_url, "page": source.page - 1}
                else:
                    combined.extend(rows)
        if not spec.get("pagination"):
            yield records(combined), {"landing_url": source.landing_url} if len(entries) == 1 else {}
