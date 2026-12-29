"""Generate the Python functions that read a website, and their guide, from the website's table spec.

    python -m baselines.codex_functions.generator site_configs/shopping.yml [--show module]

prints what the agent gets.
"""

import argparse
import re
from pathlib import Path

from runner_utils.site_config import load_site
from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config

CLIENT = Path(__file__).with_name("client.py")


def controls(spec):
    """The keyword arguments of a read: one per control of the website, however many SQL patterns use it."""
    result = {}
    for binding in spec.get("param_bindings", []):
        if binding.get("dir"):
            result.update(order_by=binding, direction=binding)
        elif binding.get("interval"):
            for side in ("lower", "upper"):
                if side in binding["interval"]:
                    result[f"{binding['param']}_{'min' if side == 'lower' else 'max'}"] = binding
        elif binding.get("url", {}).get("via") == "nav_index":
            name = binding["match"].split()[0]
            result[name] = result[name + "_url"] = binding
        else:
            param = binding.get("param") or binding["url_filter"]["param"]
            name = "search" if param == "q" else re.sub(r"^filters\[(.+)\]$", r"\1", param)
            result.setdefault(name, binding)
    pagination = spec.get("pagination", {})
    if pagination.get("limit_param"):
        result["page_size"] = pagination
    return result


def single_item(table):
    read = table["endpoint_read"]
    return not any(read.get(k) for k in ("script", "pagination", "row_selector", "json_records"))


def function_name(name, table):
    return ("get_" if single_item(table) else "list_") + name


def signature(name, table):
    read = table["endpoint_read"]
    keys = table["entry_keys"]
    args = [f"{key}: str | int | float" + ("" if single_item(table) else " | list") for key in keys]
    options = []
    for key, rule in controls(read).items():
        if key == "page_size":
            dtype = "int"
        elif "interval" in rule:
            dtype = "float"
        else:
            dtype = "str"
        options.append(f"{key}: {dtype} | None = None")
    args.extend(["*", *options, "fields: list[str] | None = None"])
    returns = "dict" if single_item(table) else "list[dict]"
    if read.get("pagination"):
        returns = "Iterator[dict]"
    return f"{function_name(name, table)}({', '.join(args)}) -> {returns}"


# The notes of a table spec also say how to write SQL for the website. The guide keeps the sentences about the website, its
# controls and its fields, and leaves out those about tables and joins.
_RELATIONAL = re.compile(
    r"\b(?:sql|cte|select|schema|tables?|columns?|rows?|predicates?|joins?|order by|"
    r"group by|foreign key|primary key|row identity|statements?|duckdb|dataframes?|"
    r"insert|inserting|updates?|delete|replay|entry keys?|navigation keys?)\b"
    r"|\b[a-z_]+\.[a-z_]+\b(?!/)|until matching rows stop", re.I
)


def _prose(lines):
    for line in filter(None, lines):
        for sentence in re.split(r"(?<=\.)\s+|\n", line):
            if sentence and not _RELATIONAL.search(sentence):
                yield sentence


def describe(name, table, catalog):
    read = table["endpoint_read"]
    logical = table["logical"]
    notes = list(_prose([logical["description"], table.get("notes", {}).get("table"),
                         *logical.get("efficiency_notes", []), *logical.get("navigation_notes", [])]))
    if read.get("pagination"):
        notes.append("Yields pages with items (a list of dictionaries), url (landing URL) and page (number).")
    elif single_item(table):
        notes.append(("Pass one identifier. " if table["entry_keys"] else "") + "Returns a dictionary.")
    else:
        notes.append("Returns a list of dictionaries.")
    for key, rule in controls(read).items():
        if key == "page_size":
            notes.append(f"page_size defaults to the site's maximum {rule['max_page_size']}.")
        elif key == "order_by":
            notes.append(f"order_by supports {list(rule['values'])}, direction is asc or desc.")
        elif key == "search":
            notes.append("search sends one native search string. Matches can be approximate.")
        elif "interval" in rule:
            notes.append(f"{key} is inclusive and requires {rule['requires_binding']}. Recheck approximate matches.")
        elif key.endswith("_url") and rule.get("url", {}).get("via") == "nav_index":
            label = key.removesuffix("_url")
            notes.append(f"Use the exact {key} or an unambiguous {label} name. "
                         f"Choose either {label} browsing or search.")
    if table.get("candidate_requires_any"):
        paths = [key for key, rule in controls(read).items()
                 if key == "search" or rule.get("url", {}).get("via") == "nav_index"]
        notes.append(f"Supply one of {', '.join(paths)}. Unfiltered enumeration is unavailable.")
    if read.get("script"):
        notes.append("One call runs the site's whole extraction script, including internal requests.")
    notes.append("Returned fields:")
    for field in catalog.columns[name]:
        meaning = " ".join(_prose([field.description]))
        notes.append(f"- {field.name}" + (f" — {meaning}" if meaning else ""))
    return "\n".join(notes)


def generate(catalog, module):
    """The module, its guide, and the list of functions for the prompt. The module only sends requests to service.py: the
    scripts that read the website stay outside the sandbox."""
    code = [CLIENT.read_text()]
    account = " ".join(_prose([catalog.config.get("user_context", "")]))
    index = [f"import {module}", account]
    guide = [f"# {module} Python API", account,
             "Website base URL: " + catalog.config["base_url"],
             *list(_prose([catalog.config.get("site_notes", "")])),
             "For parameters accepting a list, pass one value or a list. Multiple lists are zipped. "
             "fields selects the returned keys by name. Missing values are None. "
             "Page iterators fetch on demand. Each page may contain irrelevant items. "
             "Reads leave the browser on its original page. Navigate the supplied browser yourself for page tasks. "
             "After a direct site change call clear_cache(). IncompleteRead indicates a failed or unverified read. "
             "semantic_like(contents, topic) and satisfy(contents, constraint) accept lists of texts and return "
             "one boolean or None per text. They use a separate model."]
    for name, table in catalog.tables.items():
        if "endpoint_read" not in table:
            continue
        sig = signature(name, table)
        doc = describe(name, table, catalog)
        guide.extend([f"## {sig}", doc])
        args = [*table["entry_keys"], *controls(table["endpoint_read"])]
        paged = table["endpoint_read"].get("pagination")
        index.append(f"{function_name(name, table)}({', '.join(args)})" + (" -> pages" if paged else ""))
        body = f"_pages({name!r}, locals())" if paged else f"_call('read', resource={name!r}, args=locals())"
        code.append(f"def {sig}:\n    {doc!r}\n    return {body}\n")
    source = "\n\n".join(code)
    compile(source, f"{module}.py", "exec")
    return source, "\n\n".join(guide), "\n".join(index)


def load_catalog(site):
    """The tables of a website, from the table spec that its site config names."""
    return Catalog(load_exploration_config(site.table_spec))


def main():
    """Print what the agent gets for a website: the functions listed in its prompt, a module, or the guide."""
    from baselines.codex_functions.actions import generate_actions
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG", help="such as site_configs/shopping.yml")
    parser.add_argument("--show", choices=("index", "module", "actions", "guide"), default="index")
    args = parser.parse_args()
    catalog = load_catalog(args.site)
    source, guide, functions = generate(catalog, args.site.name)
    actions, action_functions = generate_actions(catalog, args.site.name)
    print({"module": source, "actions": actions, "guide": guide, "index": functions + "\n\n" + action_functions}[args.show])


if __name__ == "__main__":
    main()
