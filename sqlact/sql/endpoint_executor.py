"""Declarative HTTP acquisition, parsing, pagination and site sessions.

This adapter returns candidate rows and acquisition diagnostics. Predicate
semantics, semantic judging, SQL ordering and slicing belong to the shared
DuckDB executor. Only a proven input prefix may bound an HTTP scan.
"""

import json
from datetime import datetime
from decimal import Decimal, ROUND_FLOOR
import re
import threading
from urllib.parse import (
    parse_qs,
    parse_qsl,
    quote,
    unquote,
    urlencode,
    urljoin,
    urlparse,
    urlsplit,
    urlunsplit,
)

import base64
from contextlib import contextmanager

import pandas as pd
import requests
import sqlglot
from sqlglot import exp
from bs4 import BeautifulSoup

MAX_PAGES = 1000
FETCH_TIMEOUT = 30


# ---------------------------------------------------------------- session
class EndpointSession:
    """Authenticated HTTP session for one task run."""

    HTTP_CONCURRENCY = 1

    def __init__(self, base_url: str, storage_state_path: str | None, http_concurrency: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()
        # WebArena services are reachable directly on the internal network.
        # Do not inherit a developer-machine SOCKS proxy here: requests would
        # require PySocks for that proxy, and endpoint reads would otherwise
        # fail before making any HTTP request. Browser/LLM traffic has its own
        # transport and is intentionally unaffected.
        self.http.trust_env = False
        if storage_state_path:
            with open(storage_state_path) as f:
                state = json.load(f)
            for cookie in state.get("cookies", []):
                self._store_cookie(cookie)
        # Navigation provenance produced by an earlier Web CTE in the same
        # task.  A display value such as ``Shoes`` is not globally unique;
        # when the resolver CTE selected a concrete page, downstream nav-index
        # bindings must reuse that page instead of looking up the name again.
        self._page_cache: dict[str, str] = {}
        # Last listing base URL (params bound, absolute), for final page
        # landings on browse/search tasks whose reads bypass the browser.
        # Tracked with a monotonic stamp: lookup reads (e.g. categories) may
        # precede the answer-bearing listing read in the same task.
        self.last_listing: tuple[str, int] | None = None
        self._tick = 0
        self.strict_reads = False
        self.read_diagnostics = []
        self.required_fields = set()
        self.context = None
        self.navigation_source = None
        self.navigation_inputs = None
        self._read_response_cache = {}
        # Requests in flight to the site per task (run.py --http-concurrency).
        self.http_slots = threading.BoundedSemaphore(http_concurrency or self.HTTP_CONCURRENCY)
        self._relation_navigation = {}

    @classmethod
    def from_env(cls, env, fallback_url: str):
        config = getattr(env, "config", {}) or {}
        start_url = config.get("start_url") or fallback_url
        origin = f"{urlparse(start_url).scheme}://{urlparse(start_url).netloc}"
        return cls(origin, config.get("storage_state"), getattr(env, "http_concurrency", None))

    @contextmanager
    def at_origin(self, url):
        """Bind relative requests to this relation's origin, including nested reads."""
        previous = self.base_url
        parsed = urlsplit(url)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            self.base_url = f"{parsed.scheme}://{parsed.netloc}"
        try:
            yield self
        finally:
            self.base_url = previous

    def get(self, url: str) -> str:
        if url.startswith("/"):
            url = self.base_url + url
        if url not in self._page_cache:
            timeout = (
                self.context.remaining(FETCH_TIMEOUT) if self.context else FETCH_TIMEOUT
            )
            response = self.http.get(url, timeout=timeout)
            response.raise_for_status()
            if self.strict_reads and any(
                part in response.url
                for part in ("/customer/account/login", "/users/sign_in")
            ):
                from .contracts import UnsupportedRead

                raise UnsupportedRead(
                    "Endpoint session requires renewed authentication"
                )
            self._page_cache[url] = response.text
        return self._page_cache[url]

    def invalidate(self, site_url=""):
        """Remote writes invalidate potentially stale data and navigation."""
        self._page_cache.clear()
        self._read_response_cache.clear()
        self.last_listing = None
        self._relation_navigation.clear()

    def remember_relation_navigation(self, evidence):
        """Index by source table, value column and destination role."""
        for item in evidence:
            if not item.get("row") or not item.get("urls"):
                continue
            for column, value in item["row"].items():
                if value is None:
                    continue
                for url_column, url in item["urls"].items():
                    key = (item["table"], column, str(value), url_column)
                    urls = self._relation_navigation.setdefault(key, [])
                    if url not in urls:
                        urls.append(url)

    def _store_cookie(self, cookie):
        rest = {}
        if cookie.get("httpOnly"):
            rest["HttpOnly"] = None
        if cookie.get("sameSite"):
            rest["SameSite"] = cookie["sameSite"]
        expires = cookie.get("expires")
        self.http.cookies.set(
            cookie["name"],
            cookie["value"],
            domain=cookie.get("domain", ""),
            path=cookie.get("path", "/"),
            secure=bool(cookie.get("secure")),
            expires=int(expires) if expires and expires > 0 else None,
            rest=rest,
        )

    @staticmethod
    def _browser_context(env):
        browser_env = getattr(env, "webarena_env", None) or getattr(env, "env", None)
        browser_env = getattr(browser_env, "unwrapped", browser_env)
        context = getattr(browser_env, "context", None)
        if context is None:
            page = getattr(browser_env, "page", None)
            context = getattr(page, "context", None)
        return context

    def sync_cookies(self, env):
        context = self._browser_context(env)
        if context is not None and callable(getattr(context, "cookies", None)):
            for cookie in context.cookies():
                self._store_cookie(cookie)

    def sync_to_browser(self, env):
        context = self._browser_context(env)
        if context is None or not callable(getattr(context, "add_cookies", None)):
            return
        cookies = []
        for cookie in self.http.cookies:
            if not cookie.domain:
                continue
            item = {
                "name": cookie.name,
                "value": cookie.value,
                "domain": cookie.domain,
                "path": cookie.path or "/",
                "secure": bool(cookie.secure),
                "httpOnly": cookie.has_nonstandard_attr("HttpOnly"),
            }
            if cookie.expires:
                item["expires"] = float(cookie.expires)
            same_site = cookie.get_nonstandard_attr("SameSite")
            if same_site in ("Strict", "Lax", "None"):
                item["sameSite"] = same_site
            cookies.append(item)
        if not cookies:
            return
        try:
            context.add_cookies(cookies)
        except Exception:
            # Playwright rejects the whole batch for one malformed cookie; copy
            # the valid ones individually so completed writes are not reported
            # as a failure.
            skipped = []
            for item in cookies:
                try:
                    context.add_cookies([item])
                except Exception:
                    skipped.append(item["name"])
            if self.context is not None and skipped:
                self.context.record("cookie_sync_skipped", names=skipped)

    def navigation_urls(self, value):
        source = self.navigation_source
        if not source:
            return []
        key = (
            source["table"],
            source["column"],
            str(value),
            source.get("url_column", "page_url"),
        )
        if self.navigation_inputs is not None:
            scoped = list(
                dict.fromkeys(
                    item["urls"][source.get("url_column", "page_url")]
                    for item in self.navigation_inputs
                    if item.get("table") == source["table"]
                    and str(item.get("row", {}).get(source["column"])) == str(value)
                    and source.get("url_column", "page_url") in item.get("urls", {})
                )
            )
            if scoped:
                return scoped
        if getattr(self, "navigation_resolver", None):
            # A selected relation's remembered rows are not a complete index.
            # DISTINCT/aggregation may retain names without row URL evidence;
            # resolve those names through the declared source relation.
            return self.navigation_resolver(source, value)
        return list(self._relation_navigation.get(key, []))

    def category_url(self, category):
        urls = self.navigation_urls(category)
        if len(urls) > 1:
            from .contracts import UnsupportedRead

            raise UnsupportedRead(
                f"Ambiguous navigation value {category!r}; preserve its canonical URL"
            )
        return urls[0] if urls else None


# ---------------------------------------------------------------- transforms
def _t_money(text):
    match = re.search(r"([\d,]+(?:\.\d+)?)", text)
    return float(match.group(1).replace(",", "")) if match else None


def _t_pct_to_stars(text):
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    return round(float(match.group(1)) / 20) if match else None


def _t_pct_to_rating(text):
    """An average rating shown as a percent, on the 0-5 star scale (93% -> 4.65)."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    return round(float(match.group(1)) / 20, 2) if match else None


def _t_digits(text):
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else None


def _t_int(text):
    """Parse an integer/count from common display forms such as ``#12``, ``1,234`` or ``−2`` (U+2212 minus)."""
    match = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?\s*([kKmMbB])?", str(text).strip().replace("−", "-"))
    if not match:
        return None
    token = match.group(0).strip().replace(",", "")
    if match.group(1):
        token = token[: -len(match.group(1))].strip()
    value = float(token)
    suffix = (match.group(1) or "").lower()
    value *= {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}.get(suffix, 1)
    return int(value)


def _t_url_path(text):
    """Return a URL path without its leading slash for repository/path fields."""
    value = str(text).strip()
    parsed = urlparse(value)
    path = parsed.path if parsed.path else value
    return path.lstrip("/") or None


def _t_url_no_query(text):
    """Drop a URL's query and fragment (e.g. a wishlist link's ?qty=2)."""
    value = str(text).strip()
    return urlparse(value)._replace(query="", fragment="").geturl() or None


def _t_branch_from_url(text):
    """Extract a repository branch from a Git-style /tree/<branch> URL."""
    match = re.search(r"/-/(?:tree|commits|blob|graphs)/([^?#]+)", str(text))
    return match.group(1).rstrip("/") if match else None


def _t_datetime(text):
    """Normalize common human-readable date/time strings to ISO text."""
    value = str(text).strip()
    for fmt in (
        "%b %d, %Y, %I:%M:%S %p",
        "%b %d, %Y %I:%M:%S %p",
        "%b %d, %Y",
        "%B %d, %Y",
        "%B %d, %Y at %I:%M:%S %p",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(value, fmt).isoformat(sep=" ")
        except ValueError:
            continue
    return value or None


def _t_mdy_to_iso(text):
    match = re.search(r"(\d{1,2})/(\d{1,2})/(\d{2})\b", text.strip())
    if not match:
        return None
    month, day, year = match.groups()
    return f"20{year}-{int(month):02d}-{int(day):02d}"


def _t_padded_number(text):
    match = re.search(r"\b(\d{5,})\b", text)
    return match.group(1) if match else None


def _t_text(text):
    return " ".join(text.split()) or None


def _t_prefix(text):
    """Keep the canonical label before a descriptive tooltip suffix."""
    value = re.split(r"\s+-\s+", str(text).strip(), maxsplit=1)[0]
    return _t_text(value)


def _t_username(text):
    """Extract a Git-style @username from a profile label."""
    match = re.search(r"@([A-Za-z0-9_.-]+)", str(text))
    return match.group(1) if match else _t_text(text)


def _t_namespace(text):
    """Normalize GitLab namespace labels that render a trailing slash."""
    return _t_text(re.sub(r"\s*/\s*$", "", str(text)))


def _t_parent_path(text):
    """Return the top segment of a URL path (e.g. a GitLab namespace path)."""
    path = _t_url_path(text)
    if not path or "/" not in path:
        return path
    return path.split("/")[0]


def _t_sku(text):
    """Extract a SKU token from Magento's ``SKU: value`` cell text."""
    match = re.search(r"SKU\s*:\s*([^\s]+)", str(text), re.IGNORECASE)
    return match.group(1) if match else _t_text(text)


def _t_percent(text):
    """Parse a percentage display as a numeric value."""
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(text))
    return float(match.group(0)) if match else None


def _t_feed_token(text):
    """Extract a feed_token query parameter from an RSS link."""
    return parse_qs(urlparse(str(text)).query).get("feed_token", [None])[0]


def _t_rating_stars(text):
    """Decode the Magento review-edit radio value (16..20) into 1..5 stars."""
    try:
        stars = int(str(text).strip()) - 15
    except ValueError:
        return None
    return stars if 1 <= stars <= 5 else None


TRANSFORMS = {
    "money": _t_money,
    "pct_to_stars": _t_pct_to_stars,
    "pct_to_rating": _t_pct_to_rating,
    "digits": _t_digits,
    "mdy_to_iso": _t_mdy_to_iso,
    "padded_number": _t_padded_number,
    "text": _t_text,
    "float": lambda t: float(t) if re.fullmatch(r"-?\d+(\.\d+)?", t) else None,
    "int": _t_int,
    "url_path": _t_url_path,
    "url_no_query": _t_url_no_query,
    "branch_from_url": _t_branch_from_url,
    "datetime": _t_datetime,
    "prefix": _t_prefix,
    "username": _t_username,
    "namespace": _t_namespace,
    "parent_path": _t_parent_path,
    "sku": _t_sku,
    "percent": _t_percent,
    "feed_token": _t_feed_token,
    "rating_stars": _t_rating_stars,
}


# ---------------------------------------------------------------- parsing
def _unwrap_html_response(payload: str) -> str:
    """Extract an HTML fragment from common JSON-wrapped endpoint responses."""
    text = str(payload or "")
    try:
        decoded = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return text
    if isinstance(decoded, dict) and isinstance(decoded.get("html"), str):
        return decoded["html"]
    return text


def _json_records(payload: str, spec: dict) -> list[dict] | None:
    """Materialize declarative record mappings from a JSON endpoint response."""
    response = str(payload or "")
    config = spec.get("json_records") or {}
    if not config:
        return None

    def find_items(value):
        if isinstance(value, dict):
            if isinstance(value.get("items"), list):
                return value["items"]
            for child in value.values():
                found = find_items(child)
                if found is not None:
                    return found
        elif isinstance(value, list):
            for child in value:
                found = find_items(child)
                if found is not None:
                    return found
        return None

    decoded = None
    try:
        decoded = json.loads(response)
    except (TypeError, json.JSONDecodeError):
        if not config.get("embedded_items") and not config.get("embedded_attr"):
            return None
        soup = BeautifulSoup(response, "lxml")
        embedded_values = []
        if config.get("embedded_attr"):
            attr = str(config["embedded_attr"])
            embedded_values.extend(
                element.get(attr)
                for element in soup.find_all(attrs={attr: True})
                if element.get(attr)
            )
        # Magento UI grids embed the JSON application state in a
        # text/x-magento-init script. Select a valid nested items list rather
        # than depending on generated component IDs.
        if config.get("embedded_items"):
            embedded_values.extend(
                (script.string or script.get_text())
                for script in soup.find_all("script")
                if (script.string or script.get_text())
                and "items" in (script.string or script.get_text())
            )
        for script_text in embedded_values:
            try:
                candidate = json.loads(script_text.strip())
            except (TypeError, json.JSONDecodeError):
                continue
            if config.get("path"):
                decoded = candidate
                break
            found = find_items(candidate)
            if found is not None:
                decoded = found
                break
        if decoded is None:
            if spec.get("_required_fields") is not None:
                from .contracts import IncompleteRead

                raise IncompleteRead("Configured embedded JSON was not found")
            return []
    if isinstance(decoded, dict):
        path = config.get("path")
        if path:
            for part in str(path).strip(".").split("."):
                if isinstance(decoded, dict):
                    decoded = decoded.get(part)
                elif isinstance(decoded, list) and part.isdigit():
                    index = int(part)
                    decoded = decoded[index] if index < len(decoded) else None
                else:
                    decoded = None
        elif isinstance(decoded.get("records"), list):
            decoded = decoded["records"]
        elif isinstance(decoded.get("html"), str):
            # This is the HTML-fragment response handled by parse_rows below,
            # not a JSON-record endpoint.
            return None
        else:
            decoded = []
    if not isinstance(decoded, list):
        if "_required_fields" in spec:
            from .contracts import IncompleteRead

            raise IncompleteRead(
                "JSON response does not contain the configured record array"
            )
        return []
    records = []
    field_rules = spec.get("fields", {})
    fixed_values = config.get("fixed_values") or {}
    for source in decoded:
        if not isinstance(source, dict):
            if "_required_fields" in spec:
                from .contracts import IncompleteRead

                raise IncompleteRead("JSON record is not an object")
            continue
        row = {}
        for column, rule in field_rules.items():
            if "same_as" in rule:
                continue
            if column in fixed_values:
                value = fixed_values[column]
            elif "value" in rule:
                value = rule["value"]
            else:
                key = rule.get("json_key", column)
                value = source
                found = True
                for part in str(key).split("."):
                    if isinstance(value, dict):
                        found = found and part in value
                        value = value.get(part)
                    elif isinstance(value, list) and part.isdigit():
                        index = int(part)
                        found = found and index < len(value)
                        value = value[index] if index < len(value) else None
                    else:
                        value = None
                        found = False
                if (
                    not found
                    and column in spec.get("_required_fields", [])
                    and not rule.get("missing_is_null")
                    and column not in spec.get("page_values", {})
                ):
                    from .contracts import IncompleteRead

                    raise IncompleteRead(f"Required JSON field {column!r} is missing")
            if isinstance(value, list):
                # e.g. GitLab labels/assignees arrays: keep a stable
                # comma-joined text form for local SQL replay.
                value = ", ".join(str(item) for item in value) or None
            if value in (None, ""):
                row[column] = None
                continue
            transform = rule.get("transform", "text")
            row[column] = TRANSFORMS.get(transform, _t_text)(str(value))
            if row[column] is None and column in spec.get("_required_fields", []):
                from .contracts import IncompleteRead

                raise IncompleteRead(f"Required JSON field {column!r} cannot be parsed")
        for column, rule in field_rules.items():
            if "same_as" in rule and column not in row:
                row[column] = row.get(rule["same_as"])
        if "_required_fields" in spec or any(
            value is not None for value in row.values()
        ):
            records.append(row)
    aggregate = config.get("aggregate") or {}
    count_column = aggregate.get("count_column")
    group_columns = aggregate.get("group_by") or aggregate.get("keys")
    if count_column and group_columns:
        grouped: dict[tuple, dict] = {}
        for row in records:
            key = tuple(row.get(column) for column in group_columns)
            if key not in grouped:
                grouped[key] = dict(row)
                grouped[key][count_column] = 0
            grouped[key][count_column] = int(grouped[key].get(count_column) or 0) + 1
        records = list(grouped.values())
    return records


# Invisible formatting characters (bidirectional marks, zero-width spaces) that
# some pages put between a label and its value ("Date First Available ‏ : ‎
# May 23, 2006"); they would break any pattern over the extracted text.
_INVISIBLE = re.compile("[​-‏‪-‮⁠-⁤⁦-⁩﻿]")


def _visible(text):
    return _INVISIBLE.sub("", text)




def _apply_field(row_el, page_el, rule):
    if "value" in rule:
        if rule["value"] is None:
            return None
        raw = str(rule["value"]).strip()
        return (
            TRANSFORMS.get(rule.get("transform", "text"), _t_text)(raw) if raw else None
        )
    if rule.get("breadcrumb"):
        # Full tree path from ancestor list items, e.g.
        # "Clothing, Shoes & Jewelry > Men > Shoes".
        parts = []
        for parent in reversed(list(row_el.parents)):
            if parent.name == "li":
                anchor = parent.find("a", recursive=False)
                if (
                    anchor is not None
                    and anchor is not row_el
                    and anchor.get_text(strip=True)
                ):
                    parts.append(anchor.get_text(" ", strip=True))
        parts.append(row_el.get_text(" ", strip=True))
        return " > ".join(parts)
    if rule.get("ancestor_level"):
        # Nesting depth from the nearest ancestor's levelN class
        # (e.g. category tree li elements), nearest ancestor first.
        for parent in row_el.parents:
            for cls in parent.get("class") or []:
                match = re.fullmatch(r"level(\d+)", cls)
                if match:
                    return int(match.group(1))
        return 0
    if rule.get("page_wide"):
        el = page_el.select_one(rule["selector"]) if "selector" in rule else page_el
    elif "selector" in rule:
        el = row_el.select_one(rule["selector"])
    else:
        el = row_el
    if el is None:
        return None
    if rule.get("pairs"):
        # A definition list (an item's chosen options) or a two-column table
        # (a product's attribute table) as "Label: Value; ...".
        labelled = list(zip(el.select("dt"), el.select("dd"))) or [
            (row.th, row.td) for row in el.select("tr") if row.th and row.td
        ]
        pairs = []
        for label, value in labelled:
            # Cells can hold newlines and marks around a trailing colon
            # ("Product Dimensions\n   ‏: ‎").
            label = " ".join(_visible(label.get_text(" ", strip=True)).split()).strip(" :")
            value = " ".join(_visible(value.get_text(" ", strip=True)).split())
            if label and value:
                pairs.append(f"{label}: {value}")
        return "; ".join(pairs) or None
    if "attr" in rule:
        raw = el.get(rule["attr"], "")
    elif "text_index" in rule:
        parts = list(el.stripped_strings)
        index = int(rule["text_index"])
        raw = parts[index] if 0 <= index < len(parts) else ""
    else:
        raw = el.get_text(" ", strip=True)
    raw = raw if isinstance(raw, str) else " ".join(raw)
    raw = _visible(raw).strip()
    if not raw:
        return None
    return TRANSFORMS.get(rule.get("transform", "text"), _t_text)(raw)


def _check_field_evidence(row_el, page_el, column, rule, value, spec):
    if column not in spec.get("_required_fields", []) or rule.get("missing_is_null"):
        return
    if (
        any(rule.get(k) for k in ("same_as", "breadcrumb", "ancestor_level"))
        or "value" in rule
    ):
        return
    context = page_el if rule.get("page_wide") else row_el
    element = context.select_one(rule["selector"]) if rule.get("selector") else context
    missing = element is None or ("attr" in rule and rule["attr"] not in element.attrs)
    if missing:
        from .contracts import IncompleteRead

        raise IncompleteRead(f"Required field {column!r} has no matching page evidence")
    raw = (
        element.get(rule["attr"], "")
        if "attr" in rule
        else element.get_text(" ", strip=True)
    )
    if raw and value is None:
        from .contracts import IncompleteRead

        raise IncompleteRead(
            f"Required field {column!r} cannot be parsed from {str(raw)[:80]!r}"
        )


def parse_rows(html: str, spec: dict) -> list[dict]:
    """Parse a page/fragment into row dicts per the spec's field selectors."""
    json_rows = _json_records(html, spec)
    if json_rows is not None:
        return json_rows
    soup = BeautifulSoup(_unwrap_html_response(html), "lxml")
    rows = []
    for row_el in soup.select(spec["row_selector"]):
        row = {}
        for column, rule in spec["fields"].items():
            if "same_as" in rule:
                continue
            row[column] = _apply_field(row_el, soup, rule)
            _check_field_evidence(row_el, soup, column, rule, row[column], spec)
        for column, rule in spec["fields"].items():
            if "same_as" in rule and column not in row:
                row[column] = row.get(rule["same_as"])
        if "_required_fields" in spec or any(
            value is not None for value in row.values()
        ):
            rows.append(row)
    return rows


def parse_single(html: str, spec: dict) -> dict:
    """Parse one record from a detail page (fields selected page-wide)."""
    json_rows = _json_records(html, spec)
    if json_rows is not None:
        return json_rows[0] if json_rows else {}
    soup = BeautifulSoup(_unwrap_html_response(html), "lxml")
    row = {}
    for column, rule in spec["fields"].items():
        if "same_as" in rule:
            continue
        row[column] = _apply_field(soup, soup, rule)
        _check_field_evidence(soup, soup, column, rule, row[column], spec)
    return row


def _absolutize_navigation_urls(rows: list[dict], base_url: str) -> list[dict]:
    """Turn relative access-key links into absolute URLs before SQL replay/navigation."""
    for row in rows or []:
        for column, value in list(row.items()):
            if value in (None, ""):
                continue
            normalized = str(column).casefold()
            if normalized != "page_url" and not normalized.endswith("_page_url"):
                continue
            row[column] = urljoin(base_url, str(value))
    return rows


def _inject_page_values(rows: list[dict], spec: dict, request_url: str) -> list[dict]:
    """Fill page-level fields that a list fragment omits from each row.

    A page filter such as GitLab's ``state=opened`` is represented by the
    surrounding request, while the JSON/HTML row fragment may not repeat it.
    ``page_values`` keeps that fact declarative and only fills values that are
    absent (or null), so an explicitly parsed row remains authoritative.
    """
    rules = spec.get("page_values") or {}
    if not rules or not rows:
        return rows
    query = parse_qs(urlparse(str(request_url)).query)
    for column, rule in rules.items():
        if not isinstance(rule, dict):
            rule = {"value": rule}
        param = rule.get("param")
        value = (
            query.get(str(param), [rule.get("default")])[0]
            if param
            else rule.get("default", rule.get("value"))
        )
        if value in (None, ""):
            continue
        mapped = (rule.get("values") or {}).get(str(value), value)
        for row in rows:
            if row.get(column) in (None, ""):
                row[column] = mapped
    return rows


# ---------------------------------------------------------------- SQL helpers


def _format_condition(cond: dict) -> str:
    if cond.get("type") == "function_call":
        args = cond.get("raw_args") or cond.get("args", [])
        return f"{cond.get('name', '')}({', '.join(args)})"
    if cond.get("type") == "comparison":
        return f"{cond.get('left', '')} {cond.get('operator', '=')} {cond.get('right', '')}"
    if cond.get("type") == "pattern":
        return f"{cond['column']} {cond['operator']} {exp.convert(cond['pattern']).sql(dialect='duckdb')}"
    if cond.get("type") == "in_list":
        return exp.In(
            this=exp.column(cond["column"]),
            expressions=[exp.convert(value) for value in cond.get("values", [])],
        ).sql(dialect="duckdb")
    if cond.get("type") == "between":
        return f"{cond['column']} BETWEEN {cond['low']} AND {cond['high']}"
    if cond.get("type") == "in_subquery":
        return f"{cond.get('column', '')} IN ({cond.get('query', '')})"
    if cond.get("type") == "scalar_subquery":
        return f"{cond.get('left', '')} {cond.get('operator', '=')} ({cond.get('query', '')})"
    if cond.get("type") == "null_check":
        return f"{cond.get('column', '')} {cond.get('operator', 'IS NULL')}"
    return cond.get("raw") or cond.get("raw_value") or str(cond)


def _referenced_columns(cond: dict) -> set[str]:
    """Read real column nodes, never guess SQL identifiers from keywords."""
    kind = cond.get("type")
    if kind in {"in_list", "in_subquery", "between", "null_check"} and cond.get(
        "column"
    ):
        return {str(cond["column"]).split(".")[-1].casefold()}
    node = sqlglot.parse_one(_format_condition(cond), read="duckdb")
    return {column.name.casefold() for column in node.find_all(exp.Column)}


def _column_matches(declared: str, actual: str) -> bool:
    return declared.lower() == actual.split(".")[-1].lower()


# ---------------------------------------------------------------- bindings
def _compile_binding(binding: dict) -> dict:
    """Compile a declarative match pattern into a structural matcher."""
    match = binding["match"]
    func = re.fullmatch(r"(\w+)\(\s*(\w+)\s*,\s*(\$\w+)\s*\)", match)
    if func:
        return {
            "form": "function",
            "func": func.group(1),
            "column": func.group(2),
            "var": func.group(3),
        }
    eq = re.fullmatch(r"(\w+)\s*=\s*'\$(\w+)'", match)
    if eq:
        return {"form": "equality", "column": eq.group(1), "var": "$" + eq.group(2)}
    substring = re.fullmatch(r"(\w+)\s+(I?LIKE)\s+'%(\$\w+)%'", match, re.I)
    if substring:
        return {
            "form": "substring",
            "column": substring.group(1),
            "operator": substring.group(2).upper(),
            "var": substring.group(3),
            "approximate": bool(binding.get("approximate")),
        }
    rng = re.fullmatch(r"(\w+)\s+BETWEEN\s+(\$\w+)\s+AND\s+(\$\w+)", match, re.I)
    if rng:
        return {
            "form": "range",
            "column": rng.group(1),
            "lo": rng.group(2),
            "hi": rng.group(3),
        }
    lb = re.fullmatch(r"(\w+)\s*(>=|>)\s*(\$\w+)", match)
    if lb:
        return {"form": "lower_bound", "column": lb.group(1), "var": lb.group(3)}
    ub = re.fullmatch(r"(\w+)\s*(<=|<)\s*(\$\w+)", match)
    if ub:
        return {"form": "upper_bound", "column": ub.group(1), "var": ub.group(3)}
    order = re.fullmatch(r"ORDER\s+BY\s+(\$\w+)\s+(\$\w+)", match, re.I)
    if order:
        return {"form": "order", "col_var": order.group(1), "dir_var": order.group(2)}
    raise ValueError(f"Unsupported binding match pattern: {match!r}")


def _match_condition(pattern: dict, cond: dict) -> dict | None:
    """Match a condition against a compiled pattern; return var values."""
    form = pattern["form"]
    if form == "substring":
        if cond.get("type") != "pattern" or cond.get("operator") != pattern["operator"]:
            return None
        if not _column_matches(pattern["column"], cond.get("column", "")):
            return None
        literal = cond.get("pattern")
        if not isinstance(literal, str):
            return None
        if not (literal.startswith("%") and literal.endswith("%")):
            # A starts-with ('EYZUTAK%'), ends-with or wildcard-free pattern is
            # narrower than a contains pattern: an approximate search can take
            # its text as words, since the replay still applies the exact
            # pattern. An exact filter cannot.
            if not pattern.get("approximate"):
                return None
            literal = f"%{literal}%"
        literal = literal[1:-1]
        if not literal or "\\" in literal:
            return None
        if "%" in literal or "_" in literal:
            # An approximate search can take the pattern's fragments as its
            # words ('%amazon%basic%' -> 'amazon basic'); the replay still
            # applies the exact pattern. An exact filter cannot. Fragments
            # shorter than a search engine's usual minimum query length (3)
            # are dropped rather than sent as noise.
            words = [word.strip() for word in re.split(r"[%_]+", literal) if len(word.strip()) >= 3]
            if not pattern.get("approximate") or not words:
                return None
            literal = " ".join(words)
        return {pattern["var"]: literal}
    if form == "function":
        if cond.get("type") != "function_call":
            return None
        if cond.get("name", "").lower() != pattern["func"].lower():
            return None
        args = cond.get("raw_args") or cond.get("args", [])
        if len(args) != 2:
            return None
        column_arg, literal_arg = args
        if not _column_matches(pattern["column"], column_arg):
            return None
        literal = literal_arg.strip()
        if not re.fullmatch(r"'.*'", literal):
            return None
        return {pattern["var"]: sqlglot.parse_one(literal, read="duckdb").this}
    if form == "equality":
        if cond.get("type") == "in_list" and _column_matches(
            pattern["column"], str(cond.get("column", ""))
        ):
            values = []
            for value in cond.get("values", []):
                value = str(value).strip()
                if re.fullmatch(r"'.*'", value):
                    value = value[1:-1]
                if value:
                    values.append(value)
            if values:
                return {pattern["var"]: values if len(values) > 1 else values[0]}
            return None
        if cond.get("type") != "comparison" or cond.get("operator") != "=":
            return None
        if not _column_matches(pattern["column"], str(cond.get("left", ""))):
            return None
        right = str(cond.get("right", "")).strip()
        try:
            literal = sqlglot.parse_one(right, read="duckdb")
        except Exception:
            return None
        if not isinstance(literal, (exp.Literal, exp.Boolean)):
            return None
        return {pattern["var"]: literal.this}
    if form == "range":
        if cond.get("type") == "between":
            if cond.get("column") and "low" in cond and "high" in cond:
                if _column_matches(pattern["column"], cond["column"]):
                    return {pattern["lo"]: cond["low"], pattern["hi"]: cond["high"]}
                return None
            match = re.search(
                r"([\d.]+)\s+and\s+([\d.]+)",
                cond.get("raw_value", ""),
                re.I,
            )
            if match and _column_matches(
                pattern["column"], cond["raw_value"].split()[0]
            ):
                return {pattern["lo"]: match.group(1), pattern["hi"]: match.group(2)}
            return None
        return None
    if form in ("lower_bound", "upper_bound"):
        if cond.get("type") != "comparison":
            return None
        if not _column_matches(pattern["column"], str(cond.get("left", ""))):
            return None
        operator = cond.get("operator", "")
        if form == "lower_bound" and operator not in (">", ">="):
            return None
        if form == "upper_bound" and operator not in ("<", "<="):
            return None
        right = str(cond.get("right", "")).strip()
        if not re.fullmatch(r"[\d.]+", right):
            return None
        return {pattern["var"]: right}
    return None


def _classify_conditions(spec, conditions):
    """Split conditions into (bound, residual, access); None if unservable.

    bound: [(cond, binding, vars)] — matched a param_bindings pattern.
    residual: columns parseable, re-applied exactly after parsing.
    access: references an access key (keys drive detail/fanout fetches).
    """
    access_keys = {key.casefold() for key in spec.get("access_keys", [])}
    field_columns = {column.casefold() for column in spec["fields"]} | access_keys
    bindings = [
        (binding, _compile_binding(binding))
        for binding in spec.get("param_bindings", [])
        if _compile_binding(binding)["form"] != "order"
    ]
    bound, residual, access = [], [], []
    for cond in conditions:
        columns = _referenced_columns(cond)
        if columns & access_keys:
            access.append(cond)
            continue
        matched = None
        for binding, pattern in bindings:
            values = _match_condition(pattern, cond)
            if values is not None:
                matched = (cond, binding, values)
                break
        if matched:
            bound.append(matched)
            continue
        if columns <= field_columns:
            residual.append(cond)
            continue
        return None
    # A binding whose acquisition prerequisite is absent remains a local
    # predicate; it must not make an otherwise readable relation unavailable.
    while True:
        columns = {
            _compile_binding(binding).get("column") for _cond, binding, _values in bound
        }
        unavailable = [
            item
            for item in bound
            if item[1].get("requires_binding")
            and item[1]["requires_binding"] not in columns
        ]
        if not unavailable:
            break
        for item in unavailable:
            bound.remove(item)
            residual.append(item[0])
    return bound, residual, access


def _fixed_json_value_conflict(spec: dict, conditions: list[dict]) -> bool:
    """Return true when a JSON endpoint is fixed to a different SQL value."""
    fixed = (spec.get("json_records") or {}).get("fixed_values") or {}
    if not fixed:
        return False
    for condition in conditions:
        if condition.get("type") == "comparison" and condition.get("operator") == "=":
            column = str(condition.get("left", "")).split(".")[-1]
            if column not in fixed:
                continue
            right = str(condition.get("right", "")).strip().strip("'")
            if str(fixed[column]).casefold() != right.casefold():
                return True
        elif condition.get("type") == "in_list":
            column = str(condition.get("column", "")).split(".")[-1]
            if column not in fixed:
                continue
            values = [
                str(value).strip().strip("'") for value in condition.get("values", [])
            ]
            if str(fixed[column]).casefold() not in {
                value.casefold() for value in values
            }:
                return True
    return False


def _order_binding(spec: dict) -> dict | None:
    """Return the configured single-column endpoint ORDER BY binding."""
    for binding in spec.get("param_bindings", []):
        if _compile_binding(binding)["form"] == "order":
            return binding
    return None


def _endpoint_order_params(spec: dict, order_terms: list[dict]) -> tuple[dict, bool]:
    """Build exact endpoint sort params and report whether all terms are covered."""
    if not order_terms:
        return {}, True
    if len(order_terms) != 1:
        # Later keys only break ties: the site's sort on the leading key orders
        # the listing, but it cannot prove the full order.
        params, _complete = _endpoint_order_params(spec, order_terms[:1])
        return params, False

    term = order_terms[0]
    column = str(term.get("expression", "")).split(".")[-1].casefold()
    descending = str(term.get("direction", "ASC")).upper() == "DESC"
    natural = spec.get("natural_order") or {}
    if str(natural.get("column", "")).casefold() == column:
        natural_descending = str(natural.get("direction", "")).casefold() == "desc"
        return {}, descending == natural_descending

    binding = _order_binding(spec)
    if binding is None:
        return {}, False
    values = {
        str(key).casefold(): value
        for key, value in (binding.get("values") or {}).items()
    }
    if column not in values:
        return {}, False
    direction = binding.get("dir") or {}
    direction_values = {
        str(key).casefold(): value
        for key, value in (direction.get("values") or {}).items()
    }
    params = {
        binding["param"]: values[column],
        direction.get("param", ""): direction_values.get(
            "desc" if descending else "asc"
        ),
    }
    params = {key: value for key, value in params.items() if key}
    return params, bool(params)


def ordered_landing_url(url, spec, order_terms):
    """Render a verified site sort for local SQL's final listing presentation.

    With tie-breaking keys the listing shows the site's sort on the leading key.
    """
    params, _complete = _endpoint_order_params(spec, order_terms)
    if not params:
        return url
    binding = _order_binding(spec) or {}
    canonical = (binding.get("url") or {}).get("base")
    default = (spec.get("url") or {}).get("fixed", "")
    parts = urlsplit(url)
    if canonical and parts.path.rstrip("/") == urlsplit(default).path.rstrip("/"):
        target = urlsplit(urljoin(url, canonical))
        url = urlunsplit(
            (target.scheme, target.netloc, target.path, parts.query, parts.fragment)
        )
    return _append_url_params(url, params)


def _can_early_stop_web_cte(
    spec: dict,
    sql: str,
    bound: list[tuple[dict, dict, dict]],
    residual: list[dict],
    access: list[dict],
    order_terms: list[dict],
) -> bool:
    """Check whether endpoint ordering makes a LIMIT prefix complete.

    A candidate prefix is sound only for a row-preserving, single-table read:
    every predicate must be exact-bound, every access key must select the
    fetched page set, and the requested ordering must be fully represented by
    the endpoint's ordering contract (or its declared natural order).
    """
    if not order_terms and not spec.get("natural_order"):
        # The endpoint's natural row order is still a valid prefix order when
        # SQL did not request a different ordering.
        pass
    if residual or any(binding.get("approximate") for _c, binding, _v in bound):
        return False
    if not _endpoint_order_params(spec, order_terms)[1]:
        return False
    try:
        node = (
            sql
            if isinstance(sql, exp.Expression)
            else sqlglot.parse_one(sql, read="duckdb")
        )
    except Exception:
        return False
    if not isinstance(node, exp.Select) or any(
        node.args.get(key)
        for key in ("distinct", "group", "having", "qualify", "joins")
    ):
        return False
    if any(node.find_all(exp.AggFunc, exp.Window, exp.SetOperation)):
        return False
    # A fixed listing's access-key predicates constrain rows within the list,
    # so they are residual unless the endpoint URL source itself is keyed.
    if spec.get("url", {}).get("source", "fixed") == "fixed":
        access_keys = {key.casefold() for key in spec.get("access_keys", [])}
        if any(_referenced_columns(cond) & access_keys for cond in access):
            return False
    return True


# ---------------------------------------------------------------- main entry
def fetch_candidates(
    *,
    table,
    table_cfg,
    columns,
    conditions,
    start_url_entries,
    order_terms,
    scan_limit,
    scan_offset,
    session,
    conn,
    sql=None,
):
    """Fetch candidates using a declared contract; never evaluate residual SQL.

    Conditions/fields/order come from the AST read planner. A None return means
    this physical adapter cannot acquire them, allowing the UI adapter to try
    the same plan. SQL execution always happens in the relational engine.
    """
    spec = (table_cfg or {}).get("endpoint_read")
    if not spec:
        return None
    columns = list(columns)
    classified = _classify_conditions(spec, conditions)
    if classified is None or _fixed_json_value_conflict(spec, conditions):
        return None
    bound, residual, access = classified
    available = (
        set(spec.get("fields", {}))
        | set(spec.get("access_keys", []))
        | set(spec.get("page_values", {}))
    )
    available.update(
        str(c["left"]).split(".")[-1]
        for c, b, _v in bound
        if c.get("type") == "comparison"
        and c.get("operator") == "="
        and not b.get("approximate")
    )
    if set(spec.get("_required_fields", [])) - available:
        return None
    spec = dict(spec)
    required = set(spec.get("_required_fields", []))
    context_fields = {
        str(c["left"]).split(".")[-1]
        for c, b, _v in bound
        if c.get("type") == "comparison"
        and c.get("operator") == "="
        and not b.get("approximate")
    } | set(spec.get("page_values", {}))
    if spec.get("url", {}).get("source") in ("access_key", "resolve"):
        context_fields.update(spec.get("access_keys", []))
    required -= context_fields
    for column in list(required):
        rule = spec.get("fields", {}).get(column, {})
        if rule.get("same_as"):
            required.add(rule["same_as"])
    if "_required_fields" in spec:
        spec["_required_fields"] = list(required)
    source = spec.get("url", {}).get("source", "fixed")
    if source == "fixed":
        residual = list(residual) + list(access)
        access = []
    keys = None
    if source in ("access_key", "resolve"):
        keys = _resolve_keys(spec, access, start_url_entries, session)
        if keys is None:
            return None
        if not keys:
            return _project([], columns, spec)
    order_params, order_complete = _endpoint_order_params(spec, order_terms)
    early = (
        scan_limit is not None
        and order_complete
        and _can_early_stop_web_cte(spec, sql, bound, residual, access, order_terms)
    )
    fetch_limit = scan_limit + scan_offset if early else None
    frame = _serve(
        spec,
        columns,
        keys,
        bound,
        [],
        order_params,
        None,
        fetch_limit,
        0,
        session,
        conn,
        landing_order_params=order_params,
        complete_scan=not early,
    )
    if frame is None:
        return None
    if frame.empty and any(binding.get("approximate") for _, binding, _ in bound):
        wider = [b for b in bound if not b[1].get("approximate")]
        frame = _serve(
            spec,
            columns,
            keys,
            wider,
            [],
            order_params,
            None,
            None,
            0,
            session,
            conn,
            landing_order_params=order_params,
            complete_scan=True,
        )
        if frame is None:
            return None
    # An exact acquisition binding can supply a context field that the row
    # markup does not repeat. Approximate bindings never synthesize values.
    for cond, binding, values in bound:
        if (
            binding.get("approximate")
            or cond.get("type") != "comparison"
            or cond.get("operator") != "="
        ):
            continue
        column = str(cond["left"]).split(".")[-1]
        value = values.get("$v")
        if isinstance(value, list):
            raise ValueError("Multi-valued bindings must be expanded by ReadPlan")
        if column not in frame:
            frame[column] = value
        else:
            frame[column] = frame[column].fillna(value)
    return frame


def _resolve_keys(spec, access, start_url_entries, session):
    """Use the planner's concrete entries; parse literals only for direct callers."""
    if start_url_entries:
        return list(dict.fromkeys(url for url, _values in start_url_entries))
    urls = []
    for cond in access:
        node = sqlglot.parse_one(_format_condition(cond), read="duckdb")
        if isinstance(node, exp.EQ) and isinstance(node.this, exp.Column):
            column, values = node.this.name, [node.expression.to_py()]
        elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
            column, values = (
                node.this.name,
                [value.to_py() for value in node.expressions],
            )
        else:
            continue
        rule = spec.get("key_resolution", {}).get(column)
        for value in values:
            if value is None:
                continue
            if rule:
                template = rule["template"]
                rendered = str(int(value)) if "{value:int}" in template else str(value)
                urls.append(
                    template.replace("{value:int}", rendered).replace(
                        "{value}", rendered
                    )
                )
            elif isinstance(value, str) and value.startswith(
                ("http://", "https://", "/")
            ):
                urls.append(value)
    return list(dict.fromkeys(urls))


# ---------------------------------------------------------------- binding
def _merge_url_filter(base: str, updates: dict[str, str]) -> str | None:
    """Merge field filters into a legacy grid's base64 ``filter`` contract.

    Magento legacy grids only honor filter state encoded as
    ``filter=base64(querystring)``; plain ``?field=value`` query parameters
    are ignored.  The baked report/listing URL already carries the base state;
    a ``url_filter`` binding appends or replaces one inner field parameter and
    re-encodes it.  Returns None when the encoding cannot be round-tripped.
    """
    match = re.search(r"([?&])filter=([^&]*)", base)
    inner = ""
    if match:
        try:
            inner = base64.b64decode(unquote(match.group(2))).decode()
        except Exception:
            return None
    for key, value in updates.items():
        pattern = re.compile(rf"(^|&){re.escape(key)}=[^&]*")
        encoded_pair = f"{key}={quote(str(value), safe='')}"
        if pattern.search(inner):
            inner = pattern.sub(rf"\g<1>{encoded_pair}", inner)
        else:
            inner = inner + "&" + encoded_pair if inner else encoded_pair
    encoded = quote(base64.b64encode(inner.encode()).decode())
    if match:
        return base[: match.start(2)] + encoded + base[match.end(2) :]
    separator = "&" if "?" in base else "?"
    return f"{base}{separator}filter={encoded}"


def _bind_base_url(spec, bound, order_params, scan_limit, session):
    """Apply matched bindings to build the fetch base URL; None on failure."""
    url_spec = spec.get("url", {})
    base = url_spec.get("fixed", "")
    params = _bound_query_params(spec, bound)
    url_filters: dict[str, str] = {}
    for _cond, binding, values in bound:
        if "url" in binding:
            via = binding["url"].get("via")
            if via == "nav_index":
                raw = values.get("$v", "")
                candidates = raw if isinstance(raw, list) else [raw]
                resolved_urls = []
                for candidate in candidates:
                    remembered = session.navigation_urls(candidate)
                    if remembered:
                        resolved_urls.extend(remembered)
                        continue
                    resolved = session.category_url(candidate)
                    if resolved is None:
                        return None
                    resolved_urls.append(resolved)
                base = resolved_urls if len(resolved_urls) > 1 else resolved_urls[0]
            elif via == "path":
                placeholder = binding["url"].get("placeholder")
                value = values.get("$v", "")
                if placeholder and not isinstance(value, list):
                    base = str(base).replace(
                        "{" + str(placeholder) + "}",
                        quote(str(value), safe="/"),
                    )
            continue
        if "url_filter" in binding:
            ufspec = binding["url_filter"]
            value = ufspec.get("value", "")
            for var, var_value in values.items():
                value = value.replace(var, var_value).replace(
                    "{" + var.lstrip("$") + "}", var_value
                )
            url_filters[ufspec["param"]] = value
            continue
    params.update(order_params)
    pagination = spec.get("pagination")
    if pagination:
        page_size = pagination.get("max_page_size")
        if page_size and pagination.get("limit_param"):
            params[pagination["limit_param"]] = page_size
    urls = base if isinstance(base, list) else [base]
    rendered = []
    for url in urls:
        if url_filters:
            url = _merge_url_filter(url, url_filters)
            if url is None:
                return None
        rendered.append(_append_url_params(url, params))
    return rendered if isinstance(base, list) else rendered[0]


def _bound_query_params(spec, bound) -> dict[str, str]:
    """Render only SQL-bound query parameters for a human landing URL."""
    params: dict[str, str] = {}
    accumulated: dict[str, list[str]] = {}
    intervals = {}
    # Bound conditions in one branch are conjunctive. A declared higher-priority
    # acquisition hint can replace weaker hints for the same parameter; the
    # original SQL still evaluates every predicate during local replay.
    priorities = {}
    for _condition, binding, _values in bound or []:
        param = binding.get("param")
        if param and not binding.get("url") and not binding.get("interval"):
            # A negative priority marks a fallback hint, used only without others.
            priorities[param] = max(priorities.get(param, float("-inf")), int(binding.get("priority", 0)))
    for _condition, binding, values in bound or []:
        if binding.get("url") or not binding.get("param"):
            continue
        if not binding.get("interval") and int(binding.get("priority", 0)) < priorities.get(binding["param"], float("-inf")):
            continue
        interval = binding.get("interval")
        if interval:
            param = str(binding["param"])
            bounds = intervals.setdefault(param, {})
            if "default_lower" in interval:
                bounds["default_lower"] = Decimal(str(interval["default_lower"]))
            for side in ("lower", "upper"):
                variable = interval.get(side)
                if variable not in values:
                    continue
                number = Decimal(str(values[variable]))
                operator = _condition.get("operator")
                if (side == "lower" and operator == ">") or (
                    side == "upper"
                    and (operator == "<=" or _condition.get("type") == "between")
                ):
                    step = Decimal(str(interval["step"]))
                    number = (
                        (number / step).to_integral_value(rounding=ROUND_FLOOR) + 1
                    ) * step
                previous = bounds.get(side)
                bounds[side] = (
                    number
                    if previous is None
                    else (
                        max(previous, number)
                        if side == "lower"
                        else min(previous, number)
                    )
                )
            continue
        value = str(binding.get("value", ""))
        for variable, variable_value in values.items():
            value = value.replace(variable, str(variable_value)).replace(
                "{" + variable.lstrip("$") + "}", str(variable_value)
            )
        value = _map_binding_value(binding, value)
        param = str(binding["param"])
        if binding.get("combine") == "concat":
            accumulated.setdefault(param, []).append(value)
        else:
            params[param] = value
    for param, values in accumulated.items():
        params[param] = " ".join(values)
    for param, bounds in intervals.items():
        lower = bounds.get("lower", bounds.get("default_lower"))
        upper = bounds.get("upper")
        params[param] = "-".join(
            "" if n is None else format(n, "f") for n in (lower, upper)
        )
    return params


def _append_url_params(url: str, params: dict[str, str] | None) -> str:
    """Set each supplied parameter once, preserving other multi-valued keys."""
    params = {key: value for key, value in (params or {}).items() if key}
    if not params:
        return url
    parts = urlsplit(url)
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if key not in params
    ]
    query.extend(params.items())
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(query, doseq=True),
            parts.fragment,
        )
    )


def _map_binding_value(binding: dict, value) -> str:
    """Map a SQL display value to an endpoint's enumerated value when declared."""
    text = str(value)
    mapping = binding.get("value_map") or {}
    for source, target in mapping.items():
        if str(source).casefold() == text.casefold():
            return str(target)
    return text


def _render_landing_template(
    template: str, *, key_url: str = "", id_value: str = ""
) -> str:
    """Render optional landing URL placeholders used by resolve endpoints."""
    rendered = str(template or "")
    rendered = rendered.replace("{id}", str(id_value))
    rendered = rendered.replace("{key}", str(key_url))
    return rendered


def _bound_path_value(bound, column: str) -> str | None:
    """Return a scalar equality value bound for a path placeholder."""
    for condition, binding, values in bound or []:
        pattern = _compile_binding(binding)
        if (
            pattern.get("form") != "equality"
            or pattern.get("column", "").casefold() != column.casefold()
        ):
            continue
        value = values.get(pattern.get("var"))
        if isinstance(value, list):
            return None
        return str(value) if value not in (None, "") else None
    return None


def _infer_branch_from_page(page_html: str) -> str | None:
    """Infer a project's default branch from its first repository link."""
    for href in re.findall(
        r"href=[\"']([^\"']*/-/tree/[^\"'#?]+)", page_html or "", re.I
    ):
        branch = _t_branch_from_url(href)
        if branch:
            return branch
    return None


# ---------------------------------------------------------------- fetch


# Row counts alone are a poor proxy for prompt size: review/detail fields can
# be orders of magnitude longer than ordinary list labels. Keep the default
# large for short rows, but split long-text batches before they reach the
# provider's context/latency cliff.


def _pagination_url_fn(
    pagination: dict, base: str, session, *, limit_param=None, page_size=None
):
    """Build the page resolver for one of the supported pagination protocols.

    Protocols, chosen by the pagination block of the table's endpoint spec:

    - ``next_link``: ``{"next_link": {"selector": "a", "text": "More"}}`` —
      cursor pagination where each page carries the link to the next page.
      The resolver reads the current page's HTML to find the next URL and
      returns None (verified end of listing) when the link is absent.
    - ``path_template``: ``{"path_template": "/forums/by_submissions/{page}"}`` —
      path-segment page numbers.  Any query string on the base URL is kept.
    - default: a query-parameter page number (``page_param``) with an
      optional page-size parameter (``limit_param`` + ``max_page_size``).
    """
    next_link = pagination.get("next_link")
    if next_link:
        selector = next_link.get("selector", "a")
        wanted = str(next_link.get("text", "")).strip().lower()

        def next_link_url(page, last_html=None, base=base):
            if page == 1 or last_html is None:
                return base if page == 1 else None
            soup = BeautifulSoup(_unwrap_html_response(last_html), "lxml")
            for anchor in soup.select(selector):
                if anchor.get_text(" ", strip=True).strip().lower() == wanted:
                    href = anchor.get("href")
                    if href:
                        return urljoin(base, str(href))
            return None

        return next_link_url

    path_template = pagination.get("path_template")
    if path_template:

        def path_url(page, last_html=None, base=base):
            path, _, query = base.partition("?")
            url = str(path_template).replace("{page}", str(page))
            return url + ("?" + query if query else "")

        return path_url

    page_param = pagination.get("page_param", "p")

    def param_url(page, last_html=None, base=base):
        params = {
            page_param: pagination.get("start", 1)
            + (page - 1) * pagination.get("step", 1)
        }
        if limit_param and page_size:
            params[limit_param] = page_size
        return _append_url_params(base, params)

    return param_url


def _fetch_bounded(
    session,
    conn,
    spec,
    residual_conditions,
    url_for_page,
    scan_limit,
    scan_offset,
    complete_scan=False,
    end_statuses=None,
):
    """Fetch pages until a bound or exhaustion.

    Only a proven input bound or the configured pagination protocol can end
    acquisition. Residual predicates are evaluated by the relational engine.

    ``url_for_page(page_number, last_html)`` yields the next URL to fetch, or
    None when the pagination protocol has no further page (e.g. a missing
    next-link).  A None result is a verified end of the listing only when
    produced by the configured protocol, never by heuristics on row content.

    ``end_statuses`` is the pagination protocol's explicitly declared set of
    HTTP statuses that mark the end of the listing (e.g. Postmill answers
    out-of-range page numbers with 404). Other HTTP errors still propagate.
    """
    target = (
        None
        if complete_scan
        else (scan_limit + scan_offset if scan_limit is not None else None)
    )
    survivors: list[dict] = []
    seen_page_signatures: set = set()
    page_cap = MAX_PAGES
    last_html = None
    strict = getattr(session, "strict_reads", False)
    completion = "incomplete"
    reason = "page_cap"
    seen_urls = set()
    for page in range(1, page_cap + 1):
        request_url = url_for_page(page, last_html)
        if request_url is None:
            completion, reason = "exhausted", "no_continuation"
            break
        if strict and request_url in seen_urls:
            reason = "repeated_cursor"
            break
        seen_urls.add(request_url)
        try:
            last_html = session.get(request_url)
        except requests.HTTPError as exc:
            if (
                end_statuses
                and exc.response is not None
                and exc.response.status_code in end_statuses
            ):
                completion, reason = "exhausted", "declared_end_status"
                break
            raise
        batch = _absolutize_navigation_urls(
            parse_rows(last_html, spec), urljoin(session.base_url + "/", request_url)
        )
        batch = _inject_page_values(batch, spec, request_url)
        branch = _t_branch_from_url(request_url)
        if branch and "branch" in spec.get("fields", {}):
            for row in batch:
                if row.get("branch") in (None, ""):
                    row["branch"] = branch
        if not batch:
            if (spec.get("pagination") or {}).get("next_link") and url_for_page(
                page + 1, last_html
            ) is not None:
                continue
            completion, reason = "exhausted", "empty_page"
            break
        signature = repr(batch) if strict else repr(sorted(batch[0].items(), key=str))
        if not strict and signature in seen_page_signatures:
            reason = "repeated_page"
            break
        seen_page_signatures.add(signature)
        survivors.extend(batch)
        if target is not None and len(survivors) >= target:
            completion, reason = "proven_bound", "safe_prefix"
            break
        protocol = spec.get("pagination") or {}
        if (
            protocol.get("short_page_ends")
            and protocol.get("max_page_size")
            and len(batch) < int(protocol["max_page_size"])
        ):
            completion, reason = "exhausted", "declared_short_page"
            break
        next_selector = (spec.get("pagination") or {}).get("next_selector")
        if (
            strict
            and next_selector
            and not BeautifulSoup(_unwrap_html_response(last_html), "lxml").select_one(next_selector)
        ):
            completion, reason = "exhausted", "no_next_control"
            break
    if strict:
        session.read_diagnostics.append(
            {"completion": completion, "reason": reason, "pages": len(seen_urls)}
        )
    if not complete_scan:
        if scan_offset:
            survivors = survivors[scan_offset:]
        if scan_limit is not None:
            survivors = survivors[:scan_limit]
    return survivors


# ---------------------------------------------------------------- serve
def _apply_order_and_slice(rows, order_terms, scan_limit, scan_offset):
    """Apply unbound ORDER BY + OFFSET + LIMIT locally over survivors."""
    if order_terms:
        frame = pd.DataFrame(rows)
        term = order_terms[0]
        column = term["expression"].split(".")[-1]
        if column in frame.columns:
            frame = frame.sort_values(
                column,
                ascending=term["direction"] != "DESC",
                na_position="last",
            )
            rows = frame.to_dict("records")
    if scan_offset:
        rows = rows[scan_offset:]
    if scan_limit is not None:
        rows = rows[:scan_limit]
    return rows


def _serve(
    spec,
    columns,
    keys,
    bound,
    residual,
    order_params,
    order_terms_local,
    scan_limit,
    scan_offset,
    session,
    conn,
    landing_order_params=None,
    complete_scan=False,
):
    """Unified fetch plan for bounded reads and complete candidate scans."""
    url_spec = spec.get("url", {})
    source = url_spec.get("source", "fixed")
    pagination = spec.get("pagination")

    if source == "fixed":
        base_url = _bind_base_url(spec, bound, order_params, scan_limit, session)
        if base_url is None:
            return None
        base_urls = base_url if isinstance(base_url, list) else [base_url]
        explicit_landing = url_spec.get("landing")
        landing_url = explicit_landing or base_urls[0]
        if explicit_landing:
            landing_url = _append_url_params(
                landing_url,
                {
                    **_bound_query_params(spec, bound),
                    **(landing_order_params or {}),
                },
            )
        elif landing_order_params:
            # A binding may declare its own base URL (e.g. the site's
            # canonical post-sort route); when it fires, the landing uses
            # the binding's URL rather than the table's default base.
            order_binding = next(
                (
                    b
                    for b in spec.get("param_bindings", [])
                    if _compile_binding(b)["form"] == "order"
                ),
                None,
            )
            # The binding's own base applies only when the leaf is on the
            # table's default endpoint (it is a variant of that route);
            # leaves already on a different page (e.g. a resolved category
            # page) keep their own path.
            binding_base = ((order_binding or {}).get("url") or {}).get("base")
            default_base = (spec.get("url") or {}).get("fixed", "")
            if (
                binding_base
                and default_base
                and landing_url.startswith(default_base.rstrip("/"))
            ):
                _, _, query = landing_url.partition("?")
                landing_url = binding_base + ("?" + query if query else "")
            glue = "&" if "?" in landing_url else "?"
            landing_url = f"{landing_url}{glue}{urlencode(landing_order_params)}"
        session._tick += 1
        session.last_listing = (urljoin(session.base_url, landing_url), session._tick)
        if pagination:
            page_param = pagination.get("page_param", "p")
            print(f"[EndpointExecutor] base_url: {base_urls[0][:160]}")

            # Zero-yield early stop is only valid for relevance-ordered
            # fetches: a key-sorted listing (name/price) can hold matches
            # on any page, so it must scan to exhaustion of the candidate
            # set (the complete acquisition source before local SQL replay).
            target = None if complete_scan or order_terms_local else scan_limit
            survivors = []
            for one_base in base_urls:
                url_for_page = _pagination_url_fn(pagination, one_base, session)

                remaining = (target - len(survivors)) if target is not None else None
                survivors.extend(
                    _fetch_bounded(
                        session,
                        conn,
                        spec,
                        residual,
                        url_for_page,
                        remaining,
                        scan_offset,
                        complete_scan=complete_scan,
                        end_statuses=set(pagination.get("end_on_status") or []),
                    )
                )
                if target is not None and len(survivors) >= target:
                    break
            survivors = _apply_order_and_slice(
                survivors, order_terms_local, scan_limit, 0
            )
        else:
            survivors = []
            for request_url in base_urls:
                html = session.get(request_url)
                parsed_rows = (
                    parse_rows(html, spec)
                    if spec.get("row_selector") or spec.get("json_records")
                    else [parse_single(html, spec)]
                )
                parsed_rows = _absolutize_navigation_urls(
                    parsed_rows, urljoin(session.base_url + "/", request_url)
                )
                parsed_rows = _inject_page_values(parsed_rows, spec, request_url)
                survivors.extend(parsed_rows)
            survivors = _apply_order_and_slice(
                survivors,
                order_terms_local,
                None if complete_scan else scan_limit,
                0 if complete_scan else scan_offset,
            )
        return _project(survivors, columns, spec)

    # access_key / resolve: one fetch (or a paginated collection) per key
    target = (
        None
        if complete_scan
        else (scan_limit + scan_offset if scan_limit is not None else None)
    )
    key_column = spec.get("access_keys", [None])[0]
    survivors: list[dict] = []
    for key_url in keys or []:
        if source == "resolve":
            resolve = url_spec["resolve"]
            try:
                page = session.get(key_url)
                match = re.search(resolve["extract"], page)
            except Exception:
                if getattr(session, "strict_reads", False):
                    raise
                continue
            if not match:
                if getattr(session, "strict_reads", False):
                    from .contracts import UnsupportedRead

                    raise UnsupportedRead(
                        "Entry page does not expose the configured URL-resolution metadata"
                    )
                continue
            id_value = match.group(1)
            branch = _bound_path_value(bound, "branch")
            if branch is None:
                branch = _t_branch_from_url(key_url) or _infer_branch_from_page(page)
            template_values = {
                "id": id_value,
                "branch": branch or "main",
            }
            base_url = resolve["template"]
            for placeholder, value in template_values.items():
                base_url = base_url.replace(
                    "{" + placeholder + "}",
                    quote(str(value), safe="/"),
                )
        else:
            id_value = ""
            branch = _bound_path_value(bound, "branch")
            base_url = key_url
            # Access-key collections may expose a stable ordered variant as a
            # path suffix (for example a forum's /new listing).  Keep this
            # declarative so the executor does not encode site-specific
            # route knowledge.
            suffix = str(url_spec.get("suffix") or "")
            if suffix:
                base_url = base_url.rstrip("/") + "/" + suffix.lstrip("/")

        landing_url = _render_landing_template(
            url_spec.get("landing") or key_url,
            key_url=key_url,
            id_value=id_value,
        )
        if "{branch}" in landing_url:
            landing_url = landing_url.replace(
                "{branch}", quote(str(branch or "main"), safe="/")
            )
        landing_url = _append_url_params(
            landing_url,
            _bound_query_params(spec, bound),
        )
        session._tick += 1
        session.last_listing = (urljoin(session.base_url, landing_url), session._tick)

        if bound:
            # Reuse the declarative value renderer for query parameters on a
            # resolved/access-key URL.  This keeps keyed and fixed endpoints
            # under the same binding contract without inventing route logic.
            bound_spec = dict(spec)
            bound_spec["url"] = {"source": "fixed", "fixed": base_url}
            bound_spec["pagination"] = None
            bound_url = _bind_base_url(bound_spec, bound, {}, scan_limit, session)
            if bound_url is None:
                return None
            base_url = bound_url

        if pagination:
            page_param = pagination.get("page_param", "p")
            limit_param = pagination.get("limit_param")
            page_size = pagination.get("max_page_size")

            url_for_page = _pagination_url_fn(
                pagination,
                base_url,
                session,
                limit_param=limit_param,
                page_size=page_size,
            )

            remaining = (target - len(survivors)) if target is not None else None
            batch = _fetch_bounded(
                session,
                conn,
                spec,
                residual,
                url_for_page,
                remaining,
                0,
                complete_scan=complete_scan,
                end_statuses=set(pagination.get("end_on_status") or []),
            )
        else:
            html = session.get(base_url)
            if spec.get("row_selector") or spec.get("json_records"):
                rows = parse_rows(html, spec)
            else:
                rows = [parse_single(html, spec)]
            rows = _absolutize_navigation_urls(
                rows, urljoin(session.base_url + "/", base_url)
            )
            rows = _inject_page_values(rows, spec, base_url)
            if branch and "branch" in spec.get("fields", {}):
                for row in rows:
                    if row.get("branch") in (None, ""):
                        row["branch"] = branch
            batch = rows

        for record in batch:
            if key_column and key_column not in record:
                record[key_column] = urljoin(session.base_url, key_url)
        survivors.extend(batch)
        if target is not None and len(survivors) >= target:
            break
    survivors = _apply_order_and_slice(
        survivors,
        order_terms_local,
        None if complete_scan else scan_limit,
        0 if complete_scan else scan_offset,
    )
    return _project(survivors, columns, spec)


def _project(rows: list[dict], columns: list[str], spec) -> pd.DataFrame:
    """Project requested columns; same_as fields are resolved last."""
    out = []
    for row in rows:
        record = dict(row)
        for column, rule in spec["fields"].items():
            if "same_as" in rule and column not in record:
                record[column] = record.get(rule["same_as"])
        out.append({column: record.get(column) for column in columns})
    return pd.DataFrame(out, columns=columns)
