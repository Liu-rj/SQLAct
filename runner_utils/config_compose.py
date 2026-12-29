"""Compose the table config for several websites from the per-site configs.

table_specs/webarena_config.json, the config of the multi-site tasks, is generated: it is the composition of all six
site configs. Edit a site's tables, notes or scripts in table_specs/<site>_config.json only, then regenerate the
combined file with `python -m runner_utils.config_compose`.

A composition holds its sites' tables (names never repeat across sites), schema DDL and script libraries together,
and each site's notes and user context tagged with the site. One site composes to its own config, unchanged.

Usage: python -m runner_utils.config_compose                       (regenerate table_specs/webarena_config.json)
       python -m runner_utils.config_compose SITE [SITE ...] -o OUT.json
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMBINED = ROOT / "table_specs" / "webarena_config.json"
SITE_ORDER = ("shopping", "reddit", "gitlab", "shopping_admin", "map", "wikipedia")
HOMEPAGE = "__HOMEPAGE__"  # filled in when a spec is loaded, as in the site configs


def compose(sites, configs_dir=ROOT / "table_specs"):
    """The table config for these websites (one site: its own config, unchanged)."""
    sites = sorted(set(sites), key=SITE_ORDER.index)
    configs = {site: json.loads((Path(configs_dir) / f"{site}_config.json").read_text()) for site in sites}
    if len(configs) == 1:
        return configs[sites[0]]
    tables, libraries = {}, {}
    for site, config in configs.items():
        for name, table in config["tables"].items():
            if name in tables:
                raise ValueError(f"table {name!r} is defined by more than one of {sites}")
            tables[name] = table
        for name, library in (config.get("script_libraries") or {}).items():
            if libraries.get(name, library) != library:
                raise ValueError(f"script library {name!r} differs between the configs of {sites}")
            libraries[name] = library

    def tagged(key, separator):
        return separator.join(f"[{site}] {config[key].strip()}" for site, config in configs.items()
                              if (config.get(key) or "").strip())

    return {
        "base_url": HOMEPAGE,
        "user_context": tagged("user_context", "\n"),
        "site_notes": tagged("site_notes", "\n\n"),
        "schema": "\n".join(config["schema"].rstrip("\n") + "\n" for config in configs.values()),
        "script_libraries": libraries,
        "tables": tables,
    }


def render(config):
    return json.dumps(config, indent=2, ensure_ascii=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sites", nargs="*", help=f"websites, from {', '.join(SITE_ORDER)}")
    parser.add_argument("-o", "--output", help="where to write the composition (required with SITE)")
    args = parser.parse_args()
    if not args.sites:
        COMBINED.write_text(render(compose(SITE_ORDER)))
        return
    if set(args.sites) - set(SITE_ORDER) or not args.output:
        parser.error(f"give websites from {', '.join(SITE_ORDER)} and -o OUT.json")
    Path(args.output).write_text(render(compose(args.sites)))


if __name__ == "__main__":
    main()
