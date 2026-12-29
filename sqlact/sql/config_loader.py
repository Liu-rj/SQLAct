"""Configuration loading and validation."""

import json
import os
from urllib.parse import urlsplit

from browser_env import env_config


# Where each kind of fact lives. The planner reads the site notes, each table's note,
# logical description, efficiency notes and operations, and each column's description;
# the executors read the read/write contracts. Nothing reads other note fields.
NOTE_KEYS = {"table", "columns"}
COLUMN_NOTE_KEYS = {"description"}
RETIRED_TABLE_KEYS = {
    "select": "readability comes from endpoint_read",
    "entry_goal": "no stage reads it",
    "max_pagination_pages": "no stage reads it; bound reads in endpoint_read",
}
RETIRED_NOTE_KEYS = {
    "limit": "no stage reads it; put read bounds in endpoint_read",
    "pagination": "no stage reads it; put paging in endpoint_read",
}


def _validate_notes(table_name: str, table_cfg: dict) -> None:
    """Notes hold only what the planner reads: a table note and column descriptions."""
    for key, reason in RETIRED_TABLE_KEYS.items():
        assert key not in table_cfg, f"Table '{table_name}' has retired key '{key}': {reason}"
    notes = table_cfg.get("notes") or {}
    for key, reason in RETIRED_NOTE_KEYS.items():
        assert key not in notes, f"Table '{table_name}' has retired note '{key}': {reason}"
    unknown = set(notes) - NOTE_KEYS
    assert not unknown, (
        f"Table '{table_name}' has unknown note keys: {sorted(unknown)}. Allowed: {sorted(NOTE_KEYS)}"
    )
    declared = set(table_cfg.get("columns", []))
    column_notes = notes.get("columns") or {}
    stray = set(column_notes) - declared
    assert not stray, f"Table '{table_name}' has notes for undeclared columns: {sorted(stray)}"
    for column, facets in column_notes.items():
        unknown_facets = set(facets) - COLUMN_NOTE_KEYS
        assert not unknown_facets, (
            f"Table '{table_name}' column '{column}' has note keys {sorted(unknown_facets)}: only a "
            "description is read (put query guidance in logical.efficiency_notes)"
        )


def _validate_endpoint_read(table_name: str, spec: dict) -> None:
    """Validate an endpoint_read v2 spec's structure and closure."""
    if "script" in spec:
        # A read script replaces the declared request route and field selectors.
        assert not set(spec) & {"url", "fields", "row_selector", "param_bindings"}, (
            f"Table '{table_name}' endpoint_read with a script declares no url, fields, "
            "row_selector or param_bindings"
        )
        assert spec.get("access_keys"), (
            f"Table '{table_name}' endpoint_read with a script needs the access_keys it reads by"
        )
        return
    url_spec = spec.get("url", {})
    source = url_spec.get("source")
    assert source in ("fixed", "access_key", "resolve"), (
        f"Table '{table_name}' endpoint_read url.source must be one of "
        f"fixed/access_key/resolve, got {source!r}"
    )
    if source == "fixed":
        assert url_spec.get("fixed"), (
            f"Table '{table_name}' endpoint_read with source=fixed needs url.fixed"
        )
    if source == "access_key":
        assert url_spec.get("key") in spec.get("access_keys", []), (
            f"Table '{table_name}' endpoint_read url.key must be an access key"
        )
    if source == "resolve":
        resolve = url_spec.get("resolve", {})
        assert resolve.get("via_page") in spec.get("access_keys", []), (
            f"Table '{table_name}' endpoint_read resolve.via_page must be an access key"
        )
        assert resolve.get("extract") and resolve.get("template"), (
            f"Table '{table_name}' endpoint_read resolve needs extract+template"
        )
        assert "{id}" in resolve["template"], (
            f"Table '{table_name}' endpoint_read resolve.template needs {{id}}"
        )
    pagination = spec.get("pagination")
    if pagination:
        declared = [
            key
            for key in ("page_param", "path_template", "next_link")
            if pagination.get(key)
        ]
        assert len(declared) == 1, (
            f"Table '{table_name}' endpoint_read pagination needs exactly one of "
            f"page_param/path_template/next_link, got {sorted(pagination)}"
        )
        if pagination.get("path_template"):
            assert "{page}" in pagination["path_template"], (
                f"Table '{table_name}' endpoint_read pagination path_template "
                "must contain a {page} placeholder"
            )
        if pagination.get("next_link"):
            assert pagination["next_link"].get("selector"), (
                f"Table '{table_name}' endpoint_read pagination next_link "
                "needs a link selector"
            )
    _BINDING_KEYS = {
        "match",
        "param",
        "value",
        "values",
        "value_map",
        "dir",
        "url",
        "url_filter",
        "approximate",
        "combine",
        "priority",
        "requires_binding",
        "interval",
        "default_order",
    }
    binding_matches = []
    relevance_ranked = False
    for binding in spec.get("param_bindings", []):
        if "priority" in binding:
            # A negative priority marks a fallback hint, used only without others.
            assert type(binding["priority"]) is int, (
                f"Table '{table_name}' endpoint_read binding priority must be an integer"
            )
        unknown = set(binding) - _BINDING_KEYS
        assert not unknown, (
            f"Table '{table_name}' endpoint_read binding "
            f"'{binding.get('match')}' has unknown keys: {sorted(unknown)}. "
            f"Allowed: {sorted(_BINDING_KEYS)}"
        )
        assert isinstance(binding.get("approximate"), bool), (
            f"Table '{table_name}' endpoint_read binding "
            f"'{binding.get('match')}' must declare approximate: true|false"
        )
        assert binding.get("match"), (
            f"Table '{table_name}' endpoint_read binding missing 'match'"
        )
        binding_matches.append(binding["match"])
        if "default_order" in binding:
            # The order the site returns for this parameter when no sort
            # parameter is sent; only relevance ranking is understood.
            assert binding["default_order"] == "relevance", (
                f"Table '{table_name}' endpoint_read binding "
                f"'{binding['match']}' default_order must be 'relevance'"
            )
            relevance_ranked = True
        if "interval" in binding:
            from decimal import Decimal

            interval = binding["interval"]
            assert isinstance(interval, dict) and not set(interval) - {
                "lower",
                "upper",
                "step",
                "default_lower",
            }, f"Table '{table_name}': invalid endpoint interval contract"
            assert interval.get("lower") or interval.get("upper"), (
                "Interval needs a bound"
            )
            step = Decimal(str(interval.get("step", "0")))
            assert step.is_finite() and step > 0, (
                "Interval needs a positive finite precision step"
            )
            for side in ("lower", "upper"):
                if side in interval:
                    assert (
                        str(interval[side]).startswith("$")
                        and interval[side] in binding["match"]
                    ), "Interval bound must reference a matched variable"
        assert (
            binding.get("param") or binding.get("url") or binding.get("url_filter")
        ), (
            f"Table '{table_name}' endpoint_read binding '{binding['match']}' "
            "needs a param, url, or url_filter target"
        )
        if "url_filter" in binding:
            ufspec = binding["url_filter"]
            assert (
                isinstance(ufspec, dict) and ufspec.get("param") and "value" in ufspec
            ), (
                f"Table '{table_name}' endpoint_read binding '{binding['match']}' "
                "url_filter needs param and value entries"
            )
        if binding.get("requires_binding"):
            required = binding["requires_binding"]
            assert any(required in m for m in binding_matches), (
                f"Table '{table_name}' endpoint_read binding "
                f"'{binding['match']}' requires unknown binding '{required}'"
            )
    for key in spec.get("key_resolution", {}):
        assert key in spec.get("access_keys", []), (
            f"Table '{table_name}' endpoint_read key_resolution key '{key}' "
            "must be an access key"
        )
    scan = spec.get("relevance_scan")
    if relevance_ranked or scan is not None:
        assert relevance_ranked and isinstance(scan, dict), (
            f"Table '{table_name}' endpoint_read needs both a default_order: "
            "relevance binding and relevance_scan limits"
        )
        assert set(scan) == {"min_pages", "dry_pages", "max_pages"} and all(
            type(scan[k]) is int and scan[k] > 0 for k in scan
        ), (
            f"Table '{table_name}' endpoint_read relevance_scan needs positive "
            "integer min_pages, dry_pages and max_pages"
        )
        assert scan["min_pages"] <= scan["max_pages"], (
            f"Table '{table_name}' endpoint_read relevance_scan min_pages "
            "exceeds max_pages"
        )
    assert spec.get("fields"), f"Table '{table_name}' endpoint_read needs fields"


def _validate_script(table_name: str, operation: str, script, libraries=None) -> None:
    """A table script's text compiles (with its library) and defines one public function."""
    from .table_scripts import load_script

    try:
        load_script(script, libraries, f"{table_name}.{operation}")
    except Exception as exc:  # a syntax error or anything the text raises while defining
        raise AssertionError(f"Table '{table_name}' {operation}.script: {exc}") from exc


def _validate_endpoint_binding(table_name: str, operation: str, spec: dict) -> None:
    """Check agent input shape without interpreting a website workflow."""
    label = f"Table '{table_name}' {operation}.endpoint_binding"
    assert isinstance(spec, dict) and spec, f"{label} must be a nonempty object"
    assert any(
        spec.get(key)
        for key in (
            "instructions",
            "steps",
            "url",
            "source_url",
            "url_from",
            "action_regex",
            "action_selector",
            "form_selector",
        )
    ), f"{label} needs request information or instructions"
    if "method" in spec:
        assert spec["method"].upper() in {
            "GET",
            "HEAD",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        }, f"{label} has unsupported method"
    if "steps" in spec:
        assert isinstance(spec["steps"], list) and spec["steps"], (
            f"{label}.steps must be a nonempty list"
        )
        for step in spec["steps"]:
            assert isinstance(step, dict) and step.get("url"), (
                f"{label} step needs a URL"
            )
            assert step.get("method", "GET").upper() in {
                "GET",
                "HEAD",
                "POST",
                "PUT",
                "PATCH",
                "DELETE",
            }, f"{label} step has unsupported method"
    if "headers" in spec:
        assert isinstance(spec["headers"], dict), f"{label}.headers must be an object"


def site_addresses() -> dict[str, str]:
    """What the placeholders in a table spec stand for: the scheme, host and port of each site.

    The sites' addresses come from the same environment variables as the task files' (browser_env/env_config.py).
    Four services behind the Map site have addresses of their own: MAP_SEARCH, MAP_CAR, MAP_BIKE and MAP_FOOT. By
    default they are WebArena's standard ports on the Map site's host.
    """
    addresses = {}
    for name in ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE"):
        parts = urlsplit(getattr(env_config, name))
        addresses[name] = f"{parts.scheme}://{parts.netloc}"
    map_site = urlsplit(env_config.MAP)
    for name, port in {"MAP_SEARCH": 8085, "MAP_CAR": 5000, "MAP_BIKE": 5001, "MAP_FOOT": 5002}.items():
        addresses[name] = os.environ.get(name, f"{map_site.scheme}://{map_site.hostname}:{port}").rstrip("/")
    return {f"__{name}__": address for name, address in addresses.items()}


def load_exploration_config(path: str) -> dict:
    """Load a table spec (JSON), fill in the sites' addresses and validate it."""
    with open(path, "r") as f:
        text = f.read()
    for placeholder, address in site_addresses().items():
        text = text.replace(placeholder, address)
    config = json.loads(text)

    # Basic validation
    assert "schema" in config, "Config must have a 'schema' field"
    assert "tables" in config, "Config must have a 'tables' field"
    libraries = config.get("script_libraries", {})
    assert isinstance(libraries, dict) and all(
        isinstance(lines, list) and all(isinstance(line, str) for line in lines)
        for lines in libraries.values()
    ), "script_libraries maps library names to lists of source lines"

    for table_name, table_cfg in config["tables"].items():
        assert "start_url" in table_cfg, f"Table '{table_name}' must have a 'start_url'"
        _validate_notes(table_name, table_cfg)
        # A table is readable (endpoint_read), writable (insert/update/delete), or both.
        has_ops = any(
            key in table_cfg for key in ("endpoint_read", "insert", "update", "delete")
        )
        assert has_ops, (
            f"Table '{table_name}' must have at least one of: endpoint_read, insert, update, delete"
        )
        if "endpoint_read" in table_cfg:
            _validate_endpoint_read(table_name, table_cfg["endpoint_read"])
            if "script" in table_cfg["endpoint_read"]:
                _validate_script(
                    table_name, "endpoint_read", table_cfg["endpoint_read"]["script"],
                    config.get("script_libraries"),
                )
        for column, source in (table_cfg.get("column_from") or {}).items():
            source_table, _, source_column = str(source).partition(".")
            assert column in table_cfg.get("columns", []), (
                f"Table '{table_name}' column_from names undeclared column '{column}'"
            )
            assert source_column in (config["tables"].get(source_table) or {}).get("columns", []), (
                f"Table '{table_name}' column_from {column}: '{source}' is not a declared table.column"
            )
        for operation in ("insert", "update", "delete"):
            operation_cfg = table_cfg.get(operation) or {}
            assert (
                "api_write" not in operation_cfg
                and "endpoint_reference" not in operation_cfg
            ), (
                f"Table '{table_name}' {operation}: migrate old endpoint metadata to endpoint_binding"
            )
            if "endpoint_binding" in operation_cfg:
                _validate_endpoint_binding(
                    table_name, operation, operation_cfg["endpoint_binding"]
                )
            assert "recipe" not in operation_cfg, (
                f"Table '{table_name}' {operation}: rename recipe to script"
            )
            if "script" in operation_cfg:
                _validate_script(
                    table_name, operation, operation_cfg["script"], config.get("script_libraries")
                )

    return config


def load_schema_from_config(path: str = "table_specs/shopping_config.json") -> str:
    """Load the SQL schema string from an exploration config file."""
    return load_exploration_config(path)["schema"]


def get_user_context(config: dict) -> str:
    """Return LLM-readable user/session context from config."""
    context = config.get("user_context", "")
    if isinstance(context, str) and context.strip():
        return context.strip()
    return (
        "No explicit user/session context is provided. Do not invent a default "
        "user name, email, account, or profile."
    )


def validate_sql_against_config(sql: str, config: dict):
    """Configuration tooling uses the same compiler as the running agent."""
    from .compiler import compile_agent_sql, CompileError

    try:
        compile_agent_sql([sql], config)
        return True, []
    except CompileError as exc:
        return False, [str(exc)]
