"""Prepared read requests and their deterministic collection, page by page."""

from __future__ import annotations

import copy
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import dataclass, field, replace
from urllib.parse import quote, urljoin

import pandas as pd
from bs4 import BeautifulSoup
import sqlglot
from sqlglot import exp

from .contracts import ExecutionResult, IncompleteRead, UnsupportedRead
from .compiler import plain_row_select
from .endpoint_executor import (
    _absolutize_navigation_urls,
    _append_url_params,
    _bind_base_url,
    _bound_path_value,
    _bound_query_params,
    _can_early_stop_web_cte,
    _classify_conditions,
    _compile_binding,
    _endpoint_order_params,
    _fixed_json_value_conflict,
    _infer_branch_from_page,
    _inject_page_values,
    _pagination_url_fn,
    _render_landing_template,
    _resolve_keys,
    _t_branch_from_url,
    _unwrap_html_response,
    parse_rows,
    parse_single,
)
from .relational import replay_read, typed_candidates
from .udf import semantic_backend


@dataclass
class ReadSource:
    id: int
    branch: int
    url: str
    spec: dict
    context_values: dict = field(default_factory=dict)
    resolver: dict | None = None
    landing_url: str = ""
    safe_prefix: int | None = None
    page: int = 1
    rows: list = field(default_factory=list)
    seen_urls: set = field(default_factory=set)
    page_signatures: set = field(default_factory=set)
    last_html: str | None = None
    response_id: str = ""
    state: str = "pending"
    reason: str = ""
    checked_rows: int = 0
    matched_rows: int = 0
    checked_identities: set = field(default_factory=set)
    transport_failures: int = 0
    # Stop policies decided at preparation (see _ordered_stop/_relevance_scan)
    ordered: dict | None = None
    relevance: dict | None = None
    matched_keys: list = field(default_factory=list)
    last_key: object = None
    relevance_pages: int = 0
    relevance_hits: int = 0
    dry_pages: int = 0


TRANSPORT_FAILURE = "Read transport failed"
MAX_TRANSPORT_RESUMES = 3


def _can_bound_with_local_predicate(plan):
    """Only a row-preserving, unordered LIMIT can finish on enough matches.

    Its WHERE is replayed on each page, so it must give the final replay's
    answer: no volatile functions (semantic operators reuse the task's argument
    cache). sqlglot counts AND/OR as functions, so they are not checked by name.
    """
    return bool(plan.limit) and plain_row_select(plan.ast) and _page_checkable(plan)


VOLATILE_FUNCTIONS = {
    "rand", "random", "uuid", "gen_random_uuid", "setseed", "now", "current_timestamp",
    "current_date", "current_time", "get_current_time", "today", "nextval",
}


def _declared_empty(spec, text):
    """Whether a page without rows shows the binding's declared empty-result evidence.

    empty_markers lists CSS selectors of the site's no-results message, or
    "blank" for an endpoint that answers an empty result with an empty body.
    """
    markers = spec.get("empty_markers") or []
    if "blank" in markers and not text.strip():
        return True
    selectors = [marker for marker in markers if marker != "blank"]
    if not selectors or not text.strip():
        return False
    soup = BeautifulSoup(text, "lxml")
    return any(soup.select_one(selector) for selector in selectors)


def _identity_may_be_missing(spec, identity, row):
    """Whether a row lacks only identity values its site legitimately omits.

    A field declared missing_is_null is NULL by design (Shopping renders a
    review posted without a star rating with no review id at all). Such a row
    is still a listed row, kept without merging, as long as some identity value
    (e.g. its product page) is present.
    """
    fields = spec.get("fields", {})
    absent = [column for column in identity if row.get(column) is None]
    return (
        0 < len(absent) < len(identity)
        and all((fields.get(column) or {}).get("missing_is_null") for column in absent)
    )


def _page_checkable(plan):
    """Whether the read's own WHERE can be replayed on each page in isolation."""
    node = plan.ast
    if not isinstance(node, exp.Select) or node.args.get("joins"):
        return False
    where = node.args.get("where")
    if where is None:
        return True
    names = {
        (f.name if isinstance(f, exp.Anonymous) else f.sql_name()).casefold()
        for f in where.find_all(exp.Func)
    }
    if names & VOLATILE_FUNCTIONS or any(where.find_all(exp.AggFunc, exp.Window)):
        return False
    # DuckDB lets WHERE use SELECT aliases; the per-page probe replaces the
    # projection, so such a WHERE is replayed only in full. An alias that keeps
    # a column's own name ('p.name AS name') reads the same value either way, a
    # qualified column ('p.name') is the table's, and a subquery's columns are
    # its own.
    aliases = {
        e.alias.casefold()
        for e in node.expressions
        if e.alias
        and not (
            isinstance(e.this, exp.Column)
            and e.this.name.casefold() == e.alias.casefold()
        )
    }
    return not any(
        c.name.casefold() in aliases
        for c in where.find_all(exp.Column)
        if not c.table and c.find_ancestor(exp.Select) is node
    )


def _condition_sql(condition):
    """Render a bound read condition back to a DuckDB predicate."""
    if condition["type"] == "comparison":
        column = exp.column(condition["left"]).sql(dialect="duckdb")
        return f"{column} {condition['operator']} {condition['right']}"
    if condition["type"] == "pattern":
        column = exp.column(condition["column"]).sql(dialect="duckdb")
        pattern = exp.convert(condition["pattern"]).sql(dialect="duckdb")
        return f"{column} {condition['operator']} {pattern}"
    column, value = condition["args"]
    return f"{condition['name']}({exp.column(column).sql(dialect='duckdb')}, {value})"


def _relevance_scan(spec, bound, plan):
    """Relevance-ranked acquisition: the site orders rows by relevance to a bound value.

    The listing is read only while rows matching the search-bound predicates
    keep appearing. Other filters are unrelated to the site's ranking, so they
    never end the scan. A literal predicate (e.g. name ILIKE '%Sony%') is exact
    and ranked first by the site, so it reads until those matches end; a
    semantic one is capped, since a relevance tail rarely dries up completely.
    The result is relevance-bounded, and labelled so in its evidence.
    """
    policy = spec.get("relevance_scan")
    if not policy or not _page_checkable(plan):
        return None
    ranked = [(c, rule) for c, rule, _v in bound if rule.get("default_order") == "relevance"]
    if not ranked:
        return None
    # Only the highest-priority bindings of a parameter shape its request value.
    top = {}
    for _c, rule in ranked:
        top[rule["param"]] = max(top.get(rule["param"], float("-inf")), int(rule.get("priority", 0)))
    used = [c for c, rule in ranked if int(rule.get("priority", 0)) == top[rule["param"]]]
    try:
        where = " AND ".join(f"({_condition_sql(c)})" for c in used)
        sqlglot.parse_one(f"SELECT 1 WHERE {where}", read="duckdb")
    except Exception:
        return None
    literal = all(c["type"] in ("comparison", "pattern") for c in used)
    return dict(policy) | {"where": where, "literal": literal}


def _ordered_stop(spec, plan, catalog):
    """Site order on the leading ORDER BY key lets a filtered top-k read stop early.

    Rows arrive sorted by the leading key; once LIMIT+OFFSET rows satisfy the
    read's own WHERE, rows past the boundary key cannot enter the result.
    Further ORDER BY keys are tie-breakers applied by the final replay.
    """
    node = plan.ast
    if plan.limit is None or not plan.order_terms or not _page_checkable(plan):
        return None
    if any(node.args.get(k) for k in ("distinct", "group", "having", "qualify")):
        return None
    if any(node.find_all(exp.AggFunc, exp.Window)):
        return None
    lead = plan.order_terms[0]
    try:
        column = sqlglot.parse_one(lead["expression"], read="duckdb")
    except Exception:
        return None
    if not isinstance(column, exp.Column):
        return None
    declared = {c.casefold(): c for c in catalog.column_types(plan.table)}
    name = declared.get(column.name.casefold())
    if name is None:
        return None
    params, complete = _endpoint_order_params(spec, [lead])
    if not complete:
        return None
    return {
        "column": name,
        "descending": lead["direction"] == "DESC",
        "params": params,
        "needed": plan.limit + plan.offset,
    }


def prepare_sources(plan, catalog, session):
    """Fill known URL/parameter values, without issuing the prepared requests."""
    cfg = catalog.tables[plan.table]
    binding = cfg.get("endpoint_read")
    if not binding:
        raise UnsupportedRead(
            "No endpoint read binding; use the browser candidate tool"
        )
    if binding.get("script") and not binding.get("url"):
        raise UnsupportedRead(
            "This table is read by its read script and declares no request route"
        )
    sources = []
    for branch, (conditions, entries) in enumerate(zip(plan.branches, plan.entries)):
        conditions = [c for c in conditions if c["type"] != "unbound_ast"]
        classified = _classify_conditions(binding, conditions)
        if classified is None or _fixed_json_value_conflict(binding, conditions):
            raise UnsupportedRead(
                "Binding cannot acquire this branch without losing rows"
            )
        bound, residual, access = classified
        if any((rule.get("url") or {}).get("via") == "nav_index" for _c, rule, _v in bound):
            # A category page lists its own products in its own order and
            # ignores the search endpoint's relevance-ranked query, so those
            # approximate predicates are only replayed over its listing. They
            # stay predicates: no LIMIT prefix is proven before they have run.
            residual = list(residual) + [
                c for c, b, _v in bound if b.get("default_order") == "relevance"
            ]
            bound = [b for b in bound if b[1].get("default_order") != "relevance"]
        required_scope = set(cfg.get("candidate_requires_any", []))
        bound_fields = {_compile_binding(b).get("column") for _c, b, _v in bound}
        if required_scope and not required_scope.intersection(bound_fields):
            raise UnsupportedRead(
                f"Acquisition requires a binding for one of {sorted(required_scope)}"
            )
        spec = copy.deepcopy(binding)
        constants = {}
        for condition, rule, values in bound:
            if (
                condition.get("type") == "comparison"
                and condition.get("operator") == "="
                and not rule.get("approximate")
            ):
                constants[condition["left"].split(".")[-1]] = values.get("$v")
        kind = spec.get("url", {}).get("source", "fixed")
        context_fields = set(constants) | set(spec.get("page_values", {}))
        if kind != "fixed":
            context_fields.update(spec.get("access_keys", []))
        required = set(plan.required_columns) | set(plan.identity)
        available = set(spec.get("fields", {})) | context_fields
        spec["_missing_fields"] = sorted(required - available)
        required -= context_fields
        for column in list(required):
            alias = spec.get("fields", {}).get(column, {}).get("same_as")
            if alias:
                required.add(alias)
        spec["_required_fields"] = sorted(required)
        order, _complete = _endpoint_order_params(spec, plan.order_terms)
        prefix = None
        if plan.limit is not None and not any(
            c["type"] == "unbound_ast" for c in plan.branches[branch]
        ):
            if _can_early_stop_web_cte(
                spec, plan.ast, bound, residual, access, plan.order_terms
            ):
                prefix = plan.limit + plan.offset
        relevance = _relevance_scan(spec, bound, plan)
        ordered = (
            None
            if prefix is not None or relevance
            else _ordered_stop(spec, plan, catalog)
        )
        # A relevance-ranked read keeps the site's relevance order; the SQL
        # ORDER BY is applied by the replay and kept for the landing page.
        request_order = {} if relevance else ordered["params"] if ordered else order
        if kind == "fixed":
            urls = _bind_base_url(spec, bound, request_order, plan.limit, session)
            if urls is None:
                raise UnsupportedRead(
                    "Could not resolve the declared request parameters"
                )
            urls = urls if isinstance(urls, list) else [urls]
            for url in urls:
                absolute = urljoin(session.base_url + "/", url)
                landing = spec.get("url", {}).get("landing")
                landing = (
                    _append_url_params(
                        landing, _bound_query_params(spec, bound) | order
                    )
                    if landing
                    else _append_url_params(url, order)
                )
                sources.append(
                    ReadSource(
                        len(sources),
                        branch,
                        absolute,
                        spec,
                        dict(constants),
                        landing_url=urljoin(session.base_url + "/", landing),
                        safe_prefix=prefix,
                        ordered=ordered,
                        relevance=relevance,
                    )
                )
        else:
            keys = _resolve_keys(spec, access, entries, session)
            if keys is None:
                raise UnsupportedRead("Could not resolve read entry keys")
            for key in keys:
                absolute = urljoin(session.base_url + "/", key)
                values = dict(constants)
                for entry_url, entry_values in entries:
                    if urljoin(session.base_url + "/", entry_url) == absolute:
                        values.update(entry_values)
                for column in spec.get("access_keys", [])[:1]:
                    values.setdefault(column, absolute)
                resolver = None
                url = absolute
                if kind == "resolve":
                    resolver = dict(spec["url"]["resolve"])
                    resolver["bound_branch"] = _bound_path_value(bound, "branch")
                elif spec.get("url", {}).get("suffix"):
                    url = url.rstrip("/") + "/" + spec["url"]["suffix"].lstrip("/")
                params = _bound_query_params(spec, bound)
                if resolver:
                    resolver["params"] = params | request_order
                else:
                    url = _append_url_params(url, params | request_order)
                landing = _render_landing_template(
                    spec["url"].get("landing") or absolute,
                    key_url=absolute,
                    id_value="{id}",
                )
                sources.append(
                    ReadSource(
                        len(sources),
                        branch,
                        url,
                        spec,
                        values,
                        resolver,
                        _append_url_params(landing, params),
                        prefix,
                        ordered=ordered,
                        relevance=relevance,
                    )
                )
    # Independently sorted sources cannot prove a globally sorted LIMIT prefix.
    if len(sources) != 1:
        for source in sources:
            source.safe_prefix = None
    # Branches that differ only in conditions the chosen request cannot carry (SKU IN (...) when category pages
    # are read) prepare the same request again and again. A copy reads the same rows under the same stopping
    # rule, so one of each is kept; the local replay still applies every branch's conditions to the rows.
    unique, seen = [], set()
    for source in sources:
        key = json.dumps(
            [source.url, source.landing_url, source.context_values, source.resolver, source.safe_prefix,
             source.ordered, source.relevance, source.spec.get("_missing_fields"),
             source.spec.get("_required_fields")],
            sort_keys=True, default=str,
        )
        if key in seen:
            continue
        seen.add(key)
        source.id = len(unique)
        unique.append(source)
    return unique


def _semantic_args(plan):
    """(function, column, literal) semantic predicates over this read's own rows."""
    where = plan.ast.args.get("where") if isinstance(plan.ast, exp.Select) else None
    columns = {c.casefold(): c for c in plan.required_columns}
    found = []
    for func in where.find_all(exp.Anonymous) if where is not None else []:
        args = func.expressions
        if (
            func.name.casefold() in ("semantic_like", "satisfy")
            and len(args) == 2
            and isinstance(args[0], exp.Column)
            and args[0].name.casefold() in columns
            and isinstance(args[1], exp.Literal)
            and args[1].is_string
        ):
            found.append((func.name.casefold(), columns[args[0].name.casefold()], args[1].this))
    return list(dict.fromkeys(found))


class ReadAcquisition:
    # Pages fetched (and their semantic predicates judged) ahead of the
    # in-order collector. Speculation only warms the HTTP response and verdict
    # caches; rows, stop decisions and evidence come from in-order processing.
    SPECULATIVE_PAGES = 2

    def __init__(self, plan, catalog, conn, session, tools):
        self.plan, self.catalog, self.conn = plan, catalog, conn
        self.session, self.tools = session, tools
        self.sources = []
        self.errors = []
        self._speculative = {}
        self._speculation_pool = None
        self._semantic_args = _semantic_args(plan)
        try:
            self.sources = prepare_sources(plan, catalog, session)
            for source in self.sources:
                tools.allow_read_url(source.url)
        except Exception as exc:
            self.errors.append(str(exc))
            spec = catalog.tables[plan.table].get("endpoint_read") or {}
            hint = (spec.get("url") or {}).get("fixed")
            if hint and "{" not in hint:
                tools.allow_read_url(urljoin(session.base_url + "/", hint))

    def summary(self, offset=0, limit=20):
        offset, limit = max(0, offset), max(1, min(limit, 50))
        return {
            "total_sources": len(self.sources),
            "state_counts": dict(Counter(s.state for s in self.sources)),
            "next_unfinished_source_id": next(
                (s.id for s in self.sources if s.state != "complete"), None
            ),
            "source_offset": offset,
            "next_source_offset": offset + limit
            if offset + limit < len(self.sources)
            else None,
            "sources": [
                {
                    "id": s.id,
                    "initial_request": {"method": "GET", "url": s.url},
                    "context_values": s.context_values,
                    "resolver": s.resolver,
                    "state": s.state,
                    "reason": s.reason,
                    "rows": len(s.rows),
                    "pages": len(s.seen_urls),
                    "last_response_id": s.response_id,
                    "safe_prefix": s.safe_prefix,
                }
                for s in self.sources[offset : offset + limit]
            ],
            "errors": self.errors,
        }

    def close(self):
        """Drop queued speculation; running jobs only finish warming caches."""
        if self._speculation_pool is not None:
            self._speculation_pool.shutdown(wait=False, cancel_futures=True)
            self._speculation_pool = None

    def _page_url(self, source, page):
        """A page's request URL when it does not depend on the previous page."""
        protocol = source.spec.get("pagination")
        if source.resolver:
            return source.url if page == source.page == 1 else None
        if not protocol:
            return source.url if page == 1 else None
        if protocol.get("next_link") and page > 1:
            return None
        url = _pagination_url_fn(
            protocol,
            source.url,
            self.session,
            limit_param=protocol.get("limit_param"),
            page_size=protocol.get("max_page_size"),
        )(page, None)
        return urljoin(self.session.base_url + "/", url) if url else None

    def _speculate(self, selected, current, budget):
        """Prefetch and pre-judge the next pages the in-order loop will need."""
        window = min(self.SPECULATIVE_PAGES, budget - 1)
        if window <= 0:
            return
        upcoming = []
        for source in selected[selected.index(current) :]:
            if source.state != "pending":
                continue
            # Look ahead in a listing only after its first page showed that it
            # continues: out-of-range pages can re-render the last page
            # (Magento), so guessing before that wastes the heaviest requests.
            # Another source's first page always exists.
            if source is current:
                if source.page == 1:
                    continue
                page, last = source.page + 1, source.page + window
            else:
                page, last = 1, 1 if source.page == 1 else 0
            while len(upcoming) < window and page <= last:
                if (
                    source.relevance
                    and (not source.relevance.get("literal") or not source.relevance_hits)
                    and page > source.relevance["max_pages"]
                ):
                    break
                url = self._page_url(source, page)
                if url is None:
                    break
                upcoming.append((source, url))
                page += 1
            if len(upcoming) >= window:
                break
        for source, url in upcoming:
            if url in self._speculative or url in source.seen_urls:
                continue
            if (source.spec.get("pagination") or {}).get("path_template"):
                self.tools.allow_read_url(url)
            if self._speculation_pool is None:
                self._speculation_pool = ThreadPoolExecutor(
                    self.SPECULATIVE_PAGES, thread_name_prefix="prefetch"
                )
            fetched = threading.Event()
            self._speculative[url] = fetched
            self._speculation_pool.submit(self._prefetch, source.spec, url, fetched)

    def _prefetch(self, spec, url, fetched):
        try:
            try:
                _rid, response = self._fetch(url)
            finally:
                fetched.set()
            if response.status_code != 200 or not self._semantic_args:
                return
            rows = (
                parse_rows(response.text, spec)
                if spec.get("row_selector") or spec.get("json_records")
                else [parse_single(response.text, spec)]
            )
            backend = semantic_backend(self.conn)
            for function, column, text in self._semantic_args if backend else []:
                pairs = [(row.get(column), text) for row in rows if row.get(column) is not None]
                if pairs:
                    backend.judge_many(function, pairs)
        except Exception as exc:
            self.tools.context.record(
                "speculative_error", url=self.tools.redact(url), error=type(exc).__name__
            )

    def _fetch(self, url):
        fetched = self._speculative.get(url)
        if fetched is not None and threading.current_thread() is threading.main_thread():
            # The same page is in flight on a prefetch worker: reuse its response.
            fetched.wait(self.tools.context.remaining(60))
        result = json.loads(self.tools.http_request("GET", url))
        rid = result.get("response_id")
        if not rid:
            raise IncompleteRead(f"{TRANSPORT_FAILURE}: {result.get('error')}")
        return rid, self.tools.responses[rid]

    def _fresh_rows(self, source):
        """Newly acquired rows with not-yet-seen identities, in arrival order."""
        fresh = []
        for row in source.rows[source.checked_rows :]:
            if self.plan.identity:
                key = tuple(row.get(c) for c in self.plan.identity)
                if any(v is None for v in key):
                    if not _identity_may_be_missing(source.spec, self.plan.identity, row):
                        raise IncompleteRead("Candidate row identity is missing")
                    # Nothing to merge it by: each row a page lists counts once.
                    fresh.append(row)
                    continue
                if key in source.checked_identities:
                    continue
                source.checked_identities.add(key)
            fresh.append(row)
        source.checked_rows = len(source.rows)
        return fresh

    def _probe(self, rows, column=None, where=None):
        """Replay the read's own WHERE (or a given predicate) on rows.

        Returns (matched keys, all keys): keys are the typed values of column
        (or 1 per row without one). The projection is replaced so aggregates or
        DISTINCT do not hide matches.
        """
        relation = typed_candidates(
            self.conn, rows, self.plan.table, self.catalog, self.plan.required_columns
        )
        ast = self.plan.ast.copy()
        for key in ("limit", "offset", "order", "distinct", "group", "having", "qualify"):
            ast.set(key, None)
        if where is not None:
            ast.set("where", exp.Where(this=sqlglot.parse_one(where, read="duckdb")))
        key = exp.column(column) if column else exp.Literal.number(1)
        ast.set("expressions", [exp.alias_(key, "__stop_key")])
        result = replay_read(
            self.conn, replace(self.plan, ast=ast, navigation_columns=()), relation
        )
        matched = result.data.column("__stop_key").to_pylist()
        return matched, relation.data.column(column).to_pylist() if column else None

    def _bound_reached(self, source):
        """Apply this source's stopping rule to its newest page; a reason or None.

        Every acquired candidate stays for the unchanged final replay; these
        checks only decide when further pages cannot change the result.
        """
        local = len(self.sources) == 1 and _can_bound_with_local_predicate(self.plan)
        if not (local or source.ordered or source.relevance):
            return None
        fresh = self._fresh_rows(source)
        ordered = source.ordered
        matched, keys = (
            self._probe(fresh, ordered["column"] if ordered else None)
            if fresh and (local or ordered)
            else ([], [])
        )
        context = self.tools.context
        if local:
            source.matched_rows += len(matched)
            enough = source.matched_rows >= self.plan.offset + self.plan.limit
            context.record(
                "read_bound_check",
                table=self.plan.table,
                source_id=source.id,
                matched_rows=source.matched_rows,
                required_rows=self.plan.offset + self.plan.limit,
                reached=enough,
            )
            if enough:
                return "local_predicate_bound"
        if ordered:
            descending = ordered["descending"]
            for value in keys or []:
                previous = source.last_key
                if value is None or (
                    previous is not None
                    and (value > previous if descending else value < previous)
                ):
                    # The site order is not the extracted column's order (or
                    # NULL placement is unknown): read everything instead.
                    source.ordered = None
                    context.record(
                        "read_order_check",
                        table=self.plan.table,
                        source_id=source.id,
                        disabled=f"{ordered['column']} not monotone in site order",
                    )
                    break
                source.last_key = value
            else:
                source.matched_keys.extend(matched)
                needed = ordered["needed"]
                reached = False
                if len(source.matched_keys) >= needed and source.last_key is not None:
                    boundary = sorted(source.matched_keys, reverse=descending)[needed - 1]
                    # Continue through ties: a row equal to the boundary key can
                    # still win on a later ORDER BY tie-breaker.
                    reached = (
                        source.last_key < boundary
                        if descending
                        else source.last_key > boundary
                    )
                context.record(
                    "read_order_check",
                    table=self.plan.table,
                    source_id=source.id,
                    matched_rows=len(source.matched_keys),
                    required_rows=needed,
                    reached=reached,
                )
                if reached:
                    return "ordered_bound"
        policy = source.relevance
        if policy:
            matched = self._probe(fresh, where=policy.get("where"))[0] if fresh else []
            source.relevance_pages += 1
            source.relevance_hits += len(matched)
            # Matches cannot dry up before any appeared: an early page of other
            # items (or a strict judgment) is not evidence the ranking ended.
            if source.relevance_hits:
                source.dry_pages = 0 if matched else source.dry_pages + 1
            reason = (
                "relevance_bound"
                if source.relevance_pages >= policy["min_pages"]
                and source.relevance_hits
                and source.dry_pages >= policy["dry_pages"]
                else "relevance_cap"
                if source.relevance_pages >= policy["max_pages"]
                and (not policy.get("literal") or not source.relevance_hits)
                else None
            )
            context.record(
                "read_relevance_check",
                table=self.plan.table,
                source_id=source.id,
                page=source.relevance_pages,
                page_matches=len(matched),
                dry_pages=source.dry_pages,
                reached=reason,
            )
            return reason
        return None

    def _page(self, source):
        if source.resolver:
            rid, response = self._fetch(source.url)
            source.response_id = rid
            if response.status_code != 200:
                raise IncompleteRead(f"Entry page HTTP {response.status_code}")
            resolve = source.resolver
            match = re.search(resolve["extract"], response.text)
            if not match:
                raise IncompleteRead("Entry page did not match URL-resolution metadata")
            values = {
                "id": match.group(1),
                "branch": resolve.get("bound_branch")
                or _t_branch_from_url(source.url)
                or _infer_branch_from_page(response.text)
                or "main",
            }
            url = resolve["template"]
            for key, value in values.items():
                url = url.replace("{" + key + "}", quote(str(value), safe="/"))
                source.landing_url = source.landing_url.replace(
                    "{" + key + "}", quote(str(value), safe="/")
                )
            source.url = urljoin(
                self.session.base_url + "/",
                _append_url_params(url, resolve.get("params")),
            )
            self.tools.allow_read_url(source.url)
            source.resolver = None
        protocol = source.spec.get("pagination")
        if protocol:
            url_for_page = _pagination_url_fn(
                protocol,
                source.url,
                self.session,
                limit_param=protocol.get("limit_param"),
                page_size=protocol.get("max_page_size"),
            )
            url = url_for_page(source.page, source.last_html)
        else:
            url = source.url
        if url is None:
            source.state, source.reason = "complete", "exhausted"
            return
        url = urljoin(self.session.base_url + "/", url)
        if protocol and (protocol.get("path_template") or protocol.get("next_link")):
            self.tools.allow_read_url(url)  # the page number may be part of the path
        if url in source.seen_urls:
            raise IncompleteRead("Pagination repeated an already fetched URL")
        rid, response = self._fetch(url)
        source.response_id = rid
        if response.status_code in (protocol or {}).get("end_on_status", []):
            source.state, source.reason = "complete", "declared_end_status"
            return
        if response.status_code >= 400:
            raise IncompleteRead(f"Read HTTP {response.status_code}")
        if any(
            p in response.url for p in ("/customer/account/login", "/users/sign_in")
        ):
            raise IncompleteRead("Read requires renewed authentication")
        rows = (
            parse_rows(response.text, source.spec)
            if source.spec.get("row_selector") or source.spec.get("json_records")
            else [parse_single(response.text, source.spec)]
        )
        # Past its last page a listing can re-render an earlier page (Magento's UI
        # grids answer an out-of-range page number with page 1): a page identical to
        # one already read ends the listing, and its rows are not added again.
        signature = repr(rows)
        if protocol and rows and signature in source.page_signatures:
            source.seen_urls.add(url)
            source.state, source.reason = "complete", "repeated_page"
            self.tools.context.record(
                "read_candidates_page",
                table=self.plan.table,
                source_id=source.id,
                response_id=rid,
                rows=0,
                state=source.state,
                reason=source.reason,
            )
            return
        rows = _inject_page_values(
            _absolutize_navigation_urls(rows, response.url), source.spec, response.url
        )
        for row in rows:
            for column, value in source.context_values.items():
                if row.get(column) is None:
                    row[column] = value
            branch = _t_branch_from_url(response.url)
            if (
                branch
                and "branch" in source.spec.get("fields", {})
                and row.get("branch") is None
            ):
                row["branch"] = branch
            missing = set(self.plan.required_columns) | set(self.plan.identity)
            if missing - set(row):
                raise IncompleteRead(
                    f"Required fields have no extraction rule: {sorted(missing - set(row))}"
                )
        source.last_html = _unwrap_html_response(response.text)
        source.seen_urls.add(url)
        source.page_signatures.add(signature)
        source.rows.extend(rows)
        source.page += 1
        source.state, source.reason = "pending", "more_pages"
        if not rows and _declared_empty(source.spec, source.last_html):
            source.state, source.reason = "complete", "declared_empty"
        elif not rows:
            source.state, source.reason = (
                "empty_unverified",
                "Inspect page evidence before confirming empty acquisition",
            )
        elif not protocol:
            source.state, source.reason = "complete", "single_page"
        elif source.safe_prefix is not None and len(source.rows) >= source.safe_prefix:
            source.state, source.reason = "complete", "proven_bound"
        elif (
            protocol.get("short_page_ends")
            and protocol.get("max_page_size")
            and len(rows) < int(protocol["max_page_size"])
        ):
            source.state, source.reason = "complete", "declared_short_page"
        elif protocol.get("next_selector") and not BeautifulSoup(
            source.last_html, "lxml"
        ).select_one(protocol["next_selector"]):
            source.state, source.reason = "complete", "no_next_control"
        elif (
            protocol.get("next_link")
            and _pagination_url_fn(protocol, source.url, self.session)(
                source.page, source.last_html
            )
            is None
        ):
            source.state, source.reason = "complete", "no_next_link"
        if source.state == "pending":
            reason = self._bound_reached(source)
            if reason:
                source.state, source.reason = "complete", reason
        self.tools.context.record(
            "read_candidates_page",
            table=self.plan.table,
            source_id=source.id,
            response_id=rid,
            rows=len(rows),
            state=source.state,
            reason=source.reason,
        )

    def collect_candidates(
        self, source_ids: list[int] | None = None, max_pages: int = 50
    ) -> str:
        """Fetch and extract a bounded batch of pages using the current table's binding.

        Defaults to all prepared sources. This tool follows configured pagination
        and field selectors mechanically, stores ALL actual rows, and returns only
        progress/diagnostics. For a LIMIT (unordered, or ordered by the site's
        sort), DuckDB checks the original predicates locally to prove enough
        matching rows were acquired; a relevance-ranked search stops when matches
        dry up. All acquired candidates are retained for final replay. Call
        again while pending. The page budget is not a SQL LIMIT.
        A transport failure keeps the rows already acquired: calling again resumes
        from the failed page. No rows are generated by a model.
        """
        if source_ids is not None and any(
            type(i) is not int or not 0 <= i < len(self.sources) for i in source_ids
        ):
            raise ValueError("Unknown source id")
        selected = (
            self.sources
            if source_ids is None
            else [self.sources[i] for i in dict.fromkeys(source_ids)]
        )
        remaining = max(1, min(int(max_pages), 200))
        for source in selected:
            if (
                source.state == "error"
                and source.reason.startswith(TRANSPORT_FAILURE)
                and source.transport_failures <= MAX_TRANSPORT_RESUMES
            ):
                # The failed page was not consumed; resume there, keeping rows.
                source.state = "pending"
            while remaining and source.state == "pending":
                self.tools.context.remaining()
                self._speculate(selected, source, remaining)
                remaining -= 1
                try:
                    self._page(source)
                except Exception as exc:
                    source.state, source.reason = "error", str(exc)
                    if source.reason.startswith(TRANSPORT_FAILURE):
                        source.transport_failures += 1
        return json.dumps(self.summary(), default=str)

    def result(self, status, explanation=""):
        complete = not self.errors and all(s.state == "complete" for s in self.sources)
        if status == "complete" and not complete:
            raise IncompleteRead(
                "Sources are not complete; collect/repair remaining sources or report incomplete"
            )
        columns = list(
            dict.fromkeys(
                (
                    *self.plan.required_columns,
                    *self.plan.navigation_columns,
                    *self.plan.identity,
                )
            )
        )
        frames = [pd.DataFrame(s.rows) for s in self.sources if s.rows]
        frame = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=columns)
        )
        materialization_error = ""
        try:
            if self.plan.identity and not frame.empty:
                identity = list(self.plan.identity)
                if any(c not in frame for c in identity):
                    raise IncompleteRead("Candidate row identity is missing")
                missing = frame[identity].isna().any(axis=1)
                if missing.any():
                    read = [s for s in self.sources if s.rows]
                    declared = all(
                        _identity_may_be_missing(s.spec, self.plan.identity, row)
                        for s in read
                        for row in s.rows
                        if any(row.get(c) is None for c in identity)
                    )
                    # A row without its identity cannot be merged, so no two
                    # sources may read the same listing.
                    if not declared or len({s.url for s in read}) != len(read):
                        raise IncompleteRead("Candidate row identity is missing")
                # Rows with an identity merge by it; the others stay as listed.
                frame = frame[
                    ~(frame.duplicated(subset=identity) & ~missing)
                ].reset_index(drop=True)
            elif len(frames) > 1 and not self.plan.disjoint_entries:
                raise UnsupportedRead(
                    "Overlapping sources require a stable row identity"
                )
            relation = typed_candidates(
                self.conn,
                frame,
                self.plan.table,
                self.catalog,
                self.plan.required_columns,
            )
        except Exception as exc:
            if status == "complete":
                raise
            materialization_error = str(exc)
            relation = typed_candidates(
                self.conn,
                pd.DataFrame(columns=columns),
                self.plan.table,
                self.catalog,
                self.plan.required_columns,
            )
        relation.navigation = [
            {"table": self.plan.table, "listing_url": s.landing_url}
            for s in self.sources
            if s.landing_url
        ]
        evidence = [
            {"source_id": s.id, "response_id": s.response_id, "completion": s.reason}
            for s in self.sources
        ]
        return ExecutionResult(
            status,
            relation,
            evidence,
            [
                {
                    "explanation": explanation,
                    "materialization_error": materialization_error,
                    **self.summary(),
                }
            ],
        )
