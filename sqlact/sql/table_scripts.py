"""Table scripts: one Python function per table read or write operation.

A table's ``endpoint_read.script`` or a write operation's ``script`` holds the
function's source text in the table config: ``{"library": "shopping",
"source": ["def add_to_cart(site, rows):", ...]}``. The config's
``script_libraries`` hold helpers shared by a site's scripts. At load the
library text runs first, then the script text in a copy of its namespace, as
importing a module would; the script must define exactly one public function.
Scripts see ``choose``, ``normalize_text``, ``ScriptFailed`` (also named
``WriteFailed``) and may import modules.

A read script ``fn(site, keys)`` gets a ``ReadSite`` (GET requests only, so it
is safe in read-only runs; ``site.columns`` names the columns the read uses) and
every entry-key tuple the read binds at once, for example
``[{"SKU": "B0..."}, ...]``; it returns the table's rows as dicts,
which are typed by the table's columns and then filtered by the read's own SQL.
A failure fails the read, and the agent is shown why.

A write script ``fn(site, rows)`` gets a ``Site`` and every row of the write at
once, so it can choose one action for a set of rows (a checkout, an order's
Reorder) or one per row:

* ``site.get(url)`` and ``site.post(url, form=..., rows=...)`` send requests
  through the task's authenticated session and return a ``Page``, whose
  helpers (``text``, ``attr``, ``json_attr``, ``form``, ``option_groups``,
  ``count``, ``json``) raise when an element is missing unless
  ``optional=True``;
* ``site.rows(page, table)`` parses a page with a table's read binding;
* ``site.browser`` acts in the task's own browser page (goto, fill, value);
* ``site.check(condition, message)`` and ``site.only(items, message)`` stop
  the script with a reason; ``site.confirm(rows, ...)`` records receipts.

A POST is the committing change for its rows unless ``commit=False``, and a
second commit for the same row is refused before it is sent. Any exception
stops the script: confirmed rows keep their receipts and the others get a
receipt that says why (rejected, or unknown for a row whose change was already
sent).
"""

from __future__ import annotations

import builtins
import copy
import inspect
import json
import linecache
import re
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup

from .contracts import ExecutionError
from .endpoint_executor import parse_rows
from .endpoint_tools import EndpointTools, origin

BROWSER_ACTIONS = {"goto", "fill", "select", "check", "uncheck", "click", "press", "wait_for", "read"}
PAGE_CHANGING = {"fill", "select", "check", "uncheck", "click", "press"}
MAX_HTML_CHARS = 6000


class ScriptFailed(ValueError):
    """A request, element or check the script relies on did not hold."""


WriteFailed = ScriptFailed


def normalize_text(text) -> str:
    return " ".join(str(text if text is not None else "").split())


def _run_source(lines, filename, namespace):
    """Run source text (a list of lines) into a namespace, as importing a module would."""
    text = "\n".join(lines) + "\n"
    # Tracebacks then show the script's own lines.
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    exec(compile(text, filename, "exec"), namespace)  # noqa: S102  (table configs are reviewed site code)
    return namespace


_LOADED = {}


def load_script(script, libraries, name="script"):
    """The entry function an operation's ``script`` text defines (compiled once per text).

    A syntax error, an unknown library or a source without exactly one public
    function raises ValueError (config loading checks every script this way).
    """
    source = script.get("source") if isinstance(script, dict) else None
    if not isinstance(source, list) or not source or not all(isinstance(line, str) for line in source):
        raise ValueError(f"script {name} must be {{'source': [lines], 'library': optional name}}")
    library = script.get("library")
    if library is not None and library not in (libraries or {}):
        raise ValueError(f"script {name} uses unknown script library {library!r}")
    library_lines = tuple(libraries[library]) if library is not None else ()
    key = (library, library_lines, tuple(source))
    if key not in _LOADED:
        base = {"__builtins__": builtins, "__name__": f"script_library_{library}",
                "choose": choose, "normalize_text": normalize_text,
                "ScriptFailed": ScriptFailed, "WriteFailed": ScriptFailed}
        try:
            if library is not None:
                _run_source(library_lines, f"<script library {library}>", base)
            filename = f"<script {name}>"
            namespace = _run_source(source, filename, {**base, "__name__": f"script_{name}"})
        except SyntaxError as exc:
            raise ValueError(f"script {name}: {exc}") from exc
        entry = [value for key_, value in namespace.items()
                 if not key_.startswith("_") and inspect.isfunction(value) and value.__code__.co_filename == filename]
        if len(entry) != 1:
            raise ValueError(f"script {name} must define exactly one public function, "
                             f"found {[function.__name__ for function in entry]}")
        _LOADED[key] = entry[0]
    return _LOADED[key]


class Row(dict):
    """One write target: values by column (requested over current), with its
    index, the requested values alone (``new``) and the current ones (``old``)."""

    def __init__(self, index, target, values):
        super().__init__({**target, **values})
        self.index, self.old, self.new = index, target, values


def _rows(rows):
    return [rows] if isinstance(rows, Row) else list(rows)


class Form(dict):
    """A form's submitted fields as a browser would send them, plus its action."""

    def __init__(self, node, page_url):
        super().__init__()
        self.action = urljoin(page_url, node.get("action") or page_url)
        for field in node.select("input[name], select[name], textarea[name]"):
            kind = (field.get("type") or "").lower()
            if kind in ("submit", "button", "image", "file", "reset"):
                continue
            if kind in ("checkbox", "radio") and not field.has_attr("checked"):
                continue
            if field.name == "select":
                options = field.select("option")
                chosen = next((o for o in options if o.has_attr("selected")), options[0] if options else None)
                value = chosen.get("value", chosen.get_text()) if chosen is not None else ""
            elif field.name == "textarea":
                value = field.get_text()
            else:
                value = field.get("value", "")
            self.setdefault(field["name"], value)


class Page:
    """One fetched response."""

    def __init__(self, response, response_id):
        self.response, self.id = response, response_id
        self.url, self.status = response.url, response.status_code
        self._soup = None

    @property
    def soup(self):
        if self._soup is None:
            self._soup = BeautifulSoup(self.response.text, "lxml")
        return self._soup

    def json(self):
        return self.response.json()

    def _one(self, selector, optional):
        node = self.soup.select_one(selector)
        if node is None and not optional:
            raise ScriptFailed(f"{selector!r} is not on {urlsplit(self.url).path}")
        return node

    def text(self, selector=None, optional=False):
        """The whitespace-normalized text of the element (or of the whole page)."""
        node = self.soup if selector is None else self._one(selector, optional)
        return None if node is None else normalize_text(node.get_text(" "))

    def attr(self, selector, name, optional=False):
        node = self._one(selector, optional)
        value = node.get(name) if node is not None else None
        if value is None and not optional:
            raise ScriptFailed(f"{selector!r} has no {name} attribute")
        return value

    def json_attr(self, selector, name):
        return json.loads(self.attr(selector, name))

    def count(self, selector):
        return len(self.soup.select(selector))

    def form(self, selector):
        return Form(self._one(selector, False), self.url)

    def option_groups(self, selector):
        """The option groups inside a container (none when it is absent): [{name, label, required, values}].

        Each radio, checkbox or select field name is one group; values keep the
        page order, with their visible labels. A select's empty placeholder is skipped.
        """
        container = self.soup.select_one(selector)
        groups = {}
        for field in container.select("input[type=radio], input[type=checkbox], select") if container else []:
            name = field.get("name")
            if not name:
                continue
            # The group's own box, not a value's "field choice" box inside it.
            box = next((p for p in field.parents
                        if "field" in (p.get("class") or []) and "choice" not in (p.get("class") or [])), None)
            heading = box.find("label", recursive=False) if box else None
            group = groups.setdefault(name, {
                "name": name,
                "label": normalize_text(heading.get_text(" ")) if heading else "",
                "required": bool(box and "required" in (box.get("class") or [])) or field.has_attr("required")
                or "required" in str(field.get("data-validate") or ""),
                "values": [],
            })
            if field.name == "select":
                group["values"] += [{"value": o.get("value"), "label": _option_label(o)}
                                    for o in field.select("option") if o.get("value")]
            else:
                label = field.find_parent("label") or (
                    self.soup.find("label", attrs={"for": field.get("id")}) if field.get("id") else None)
                group["values"].append({"value": field.get("value"),
                                        "label": _option_label(label) if label else field.get("value")})
        return list(groups.values())


def _option_label(element):
    """An option's visible label without its price notice ("Black +$2.00" -> "Black")."""
    element = copy.copy(element)
    for notice in element.select(".price-notice"):
        notice.decompose()
    return re.sub(r"\s*[+-]\s*\$[\d,.]+$", "", normalize_text(element.get_text(" ")))


def choose(groups, preference=None):
    """Form values for option groups: {field name: value}.

    Every required group gets the value whose label a preference part names
    ("Color: Black; Size: M", or bare values "Black, M"), else its first value;
    an optional group is set only when a preference part names one of its
    values. A part that names no available value is an error, so a requested
    variant is never replaced silently.
    """
    text = str(preference or "")
    # Labelled parts are separated by ";" only, since values may hold commas.
    separator = ";" if ";" in text or ":" in text else ","
    parts = [part.split(":", 1)[-1].strip().casefold() for part in text.split(separator) if part.strip()]
    chosen, used = {}, set()
    for group in groups or []:
        labels = {normalize_text(v["label"]).casefold(): v["value"] for v in group["values"]}
        match = next((part for part in parts if part in labels), None)
        if match is not None:
            chosen[group["name"]] = labels[match]
            used.add(match)
        elif group.get("required") and group["values"]:
            chosen[group["name"]] = group["values"][0]["value"]
    missing = [part for part in parts if part not in used]
    if missing:
        raise ScriptFailed(f"no available option matches {missing}")
    return chosen


class BrowserSteps:
    """Run browser actions in the task's own Playwright page, on its site only."""

    def __init__(self, page, context, base_url):
        self.page, self.context = page, context
        self.base_url = base_url.rstrip("/")

    def run(self, step):
        """Run one action with literal values."""
        action = step["browser"]
        if action not in BROWSER_ACTIONS:
            raise ScriptFailed(f"unknown browser action {action!r}")
        page = self.page
        timeout = self.context.remaining(20) * 1000
        if action == "goto":
            url = urljoin(self.base_url + "/", str(step["url"]))
            if origin(url) != origin(self.base_url):
                raise ScriptFailed("browser steps stay on this site")
            page.goto(url, wait_until="load", timeout=timeout)
            return {"url": page.url}
        if action == "read":
            values = {name: self._read(rule) for name, rule in step["extract"].items()}
            return {"url": page.url, "values": values}
        locator = page.locator(str(step["selector"])).first
        if action == "fill":
            locator.fill(str(step["value"]), timeout=timeout)
        elif action == "select":
            if "label" in step:
                locator.select_option(label=str(step["label"]), timeout=timeout)
            else:
                locator.select_option(value=str(step["value"]), timeout=timeout)
        elif action == "check":
            locator.check(timeout=timeout)
        elif action == "uncheck":
            locator.uncheck(timeout=timeout)
        elif action == "click":
            locator.click(timeout=timeout)
        elif action == "press":
            locator.press(str(step["key"]), timeout=timeout)
        elif action == "wait_for":
            locator.wait_for(state=step.get("state", "visible"), timeout=timeout)
        return {"url": page.url}

    def _read(self, rule):
        locator = self.page.locator(str(rule["selector"]))
        if rule.get("count"):
            return locator.count()
        if locator.count() == 0:
            return None
        first = locator.first
        prop = rule.get("property", "text")
        if prop == "value":
            return first.input_value()
        if prop == "checked":
            return first.is_checked()
        if prop == "text":
            return normalize_text(first.inner_text())
        if prop == "html":
            return first.inner_html()[:MAX_HTML_CHARS]
        return first.get_attribute(prop)


def browser_page(env):
    inner = getattr(env, "webarena_env", None)
    return getattr(inner, "page", None) or getattr(env, "page", None)


class Browser:
    """The task's own browser page, for state that lives in the page (a form draft)."""

    def __init__(self, site, page):
        self.site, self.page = site, page
        self.steps = BrowserSteps(page, site.context, site.tools.base_url)

    def _run(self, step, rows=None):
        if step["browser"] in PAGE_CHANGING:
            self.site.tools.attempted_targets.update(row.index for row in _rows(rows))
            self.site._browser_changed = True
        result = self.steps.run(step)
        self.site._observed.append({"step": " ".join(str(step.get(k, "")) for k in ("browser", "url", "selector")).strip(),
                                    "url": result["url"]})
        return result

    def goto(self, url):
        return self._run({"browser": "goto", "url": url})["url"]

    def fill(self, selector, value, *, rows):
        self._run({"browser": "fill", "selector": selector, "value": str(value)}, rows)

    def value(self, selector):
        """A field's current value (None when the field is absent)."""
        step = {"browser": "read", "extract": {"value": {"selector": selector, "property": "value"}}}
        return self._run(step)["values"]["value"]


class ReadSite:
    """A read script's view of the site: GET requests, parsing and checks."""

    def __init__(self, session, context, base_url, catalog, tools=None, columns=()):
        self.session, self.context, self.catalog = session, context, catalog
        self.tools = tools or EndpointTools(session, context, base_url, max_requests=200, mode="read")
        # The columns the read's SQL uses, so a script can skip work for others.
        self.columns = tuple(columns)
        self._evidence = []

    def url(self, url):
        """An absolute URL on this site."""
        return self.tools.resolve_url(url)

    def cookie(self, name):
        """A client cookie's decoded value ("" when unset; the last one of a repeated name)."""
        values = [unquote(c.value) for c in getattr(self.session.http, "cookies", []) if c.name == name]
        return values[-1] if values else ""

    def _before_request(self):
        pass

    def _send(self, method, url, indices=None, **kwargs):
        self._before_request()
        if self.tools.mode == "read":
            # A reviewed script reads any page of its site, with GET only.
            self.tools.allow_read_url(url)
        result = json.loads(self.tools.http_request(method, url, target_indices=indices, **kwargs))
        rid = result.get("response_id")
        path = urlsplit(self.url(url)).path
        if not rid:
            raise ScriptFailed(f"{method} {path}: transport failed ({result.get('error')})")
        response = self.tools.responses[rid]
        self._evidence.append(rid)
        if not 200 <= response.status_code < 400:
            raise ScriptFailed(f"{method} {path}: HTTP {response.status_code}")
        return Page(response, rid)

    def get(self, url, *, params=None, headers=None):
        return self._send("GET", url, params=params, headers=headers)

    def rows(self, page, table):
        """The page's rows under a table's read binding."""
        return parse_rows(page.response.text, copy.deepcopy(self.catalog.tables[table]["endpoint_read"]))

    @staticmethod
    def check(condition, message):
        if not condition:
            raise ScriptFailed(f"check failed: {message}")

    @staticmethod
    def only(items, message):
        items = list(items)
        if len(items) != 1:
            raise ScriptFailed(f"check failed: {message} (found {len(items)})")
        return items[0]


class Site(ReadSite):
    """A write script's view of the site: requests, parsing, checks and receipts."""

    def __init__(self, batch, session, context, base_url, catalog, env=None):
        self.batch, self.env = batch, env
        self.records = list(batch.records())
        super().__init__(session, context, base_url, catalog,
                         EndpointTools(session, context, base_url, max_requests=200, target_count=len(self.records)))
        page = browser_page(env)
        self._browser = Browser(self, page) if page is not None else None
        self._browser_changed = False
        self.committed, self.confirmed = set(), {}
        self._observed = []

    @property
    def browser(self):
        if self._browser is None:
            raise ScriptFailed("this write needs the task's browser page")
        return self._browser

    def _before_request(self):
        if self._browser_changed and self.env is not None:
            # Browser actions may have changed cookies (form keys, sessions).
            self.session.sync_cookies(self.env)
            self._browser_changed = False

    def post(self, url, *, rows, form=None, json=None, headers=None, commit=True):
        """Send a POST for the rows it can affect; commit=False for a preparatory change."""
        indices = [row.index for row in _rows(rows)]
        blank = [key for key, value in (form or {}).items() if value is None]
        if blank:
            raise ScriptFailed(f"form fields {blank} have no value")
        if commit:
            again = sorted(self.committed.intersection(indices))
            if again:
                raise ScriptFailed(f"a second change for targets {again} would be sent")
            # The change may reach the site even if the request then fails.
            self.committed.update(indices)
        body = {str(k): str(v) for k, v in form.items()} if form is not None else None
        return self._send("POST", url, indices, form_body=body, json_body=json, headers=headers)

    def confirm(self, rows, *, landing_url="", evidence="Write script checks held", returned=None):
        """Record confirmed receipts for rows whose checks held."""
        responses = [
            {"response_id": rid, "status": self.tools.responses[rid].status_code,
             "url": self.tools.redact(self.tools.responses[rid].url)}
            for rid in self._evidence
        ]
        landing = self.url(landing_url) if landing_url else ""
        for row in _rows(rows):
            if row.index in self.confirmed:
                raise ScriptFailed(f"target {row.index} is already confirmed")
            receipt = {
                "status": "confirmed",
                "operation": self.batch.operation,
                "target_index": row.index,
                "target": row.old,
                "values": row.new,
                "evidence": evidence,
                "responses": responses,
                "browser": list(self._observed),
                "returned_values": dict(returned or {}),
                "landing_url": landing,
            }
            self.confirmed[row.index] = receipt
            self.context.mutation_receipts.append(receipt)
            self.context.record("mutation_receipt", **receipt)
        self._evidence, self._observed = [], []

    def finish(self):
        page = getattr(self._browser, "page", None)
        if page is not None and hasattr(self.env, "url"):
            self.env.url = page.url


def run_write_script(batch, spec, session, context, base_url, catalog, env=None):
    """Write what the script can; return (receipts, pending indices, notes on what stopped it, failure).

    failure is None, or {"reason": text, "committed": [indices whose change was sent]} for the pending rows.

    The script stops at its first failure, so the rows it did not finish are known and a confirmed write is
    never repeated. A row whose change was sent but not confirmed stays pending.
    """
    if context.read_only:
        raise ExecutionError("A read-only run cannot execute scripted writes")
    function = load_script(spec["script"], catalog.config.get("script_libraries"),
                           f"{batch.table}.{batch.operation.lower()}")
    site = Site(batch, session, context, base_url, catalog, env)
    rows = [Row(index, target, values) for index, (target, values) in enumerate(site.records)]
    context.record(
        "mutation_start",
        table=batch.table,
        operation=batch.operation,
        targets=len(rows),
        backend="script",
    )
    failure = None
    try:
        function(site, rows)
    except Exception as exc:  # a failed check, a missing element, transport or a script bug
        failure = exc
    finally:
        site.finish()
    pending = [row.index for row in rows if row.index not in site.confirmed]
    notes, stopped = [], None
    if pending:
        reason = f"{type(failure).__name__}: {failure}" if failure else "the script ended without confirming them"
        reason = site.tools.redact(reason)[:500]
        committed = sorted(site.committed.intersection(pending))
        stopped = {"reason": reason, "committed": committed}
        context.record(
            "script_handoff",
            table=batch.table,
            targets=pending,
            committed=committed,
            error=type(failure).__name__ if failure else None,
            reason=reason,
        )
        if committed:
            notes.append(
                f"A scripted attempt already sent the committing change for targets "
                f"{committed} ({reason[:300]}). Check the current state first and do "
                "not repeat a change that took effect."
            )
    return list(site.confirmed.values()), pending, notes, stopped


def run_read_script(plan, spec, session, context, base_url, catalog):
    """The rows a table's read script returns for the read's entry keys, with its response ids.

    Rows hold only the table's declared columns (named in any case). Any
    exception propagates, and the read is reported as failed with it.
    """
    function = load_script(spec["script"], catalog.config.get("script_libraries"), f"{plan.table}.read")
    keys = [dict(values) for entries in plan.entries for _url, values in entries]
    site = ReadSite(session, context, base_url, catalog, columns=plan.required_columns)
    context.record("read_script_start", table=plan.table, keys=len(keys))
    declared = {name.casefold(): name for name in catalog.column_types(plan.table)}
    rows = []
    for row in function(site, keys) or []:
        if not isinstance(row, dict):
            raise ScriptFailed(f"a read script row must be a dict, got {type(row).__name__}")
        unknown = sorted(key for key in row if str(key).casefold() not in declared)
        if unknown:
            raise ScriptFailed(f"read script rows hold undeclared columns {unknown}")
        rows.append({declared[str(key).casefold()]: value for key, value in row.items()})
    context.record("read_script_done", table=plan.table, rows=len(rows), requests=site.tools.attempts)
    return rows, list(site._evidence)
