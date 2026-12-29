"""Print a table config as the model that writes the SQL sees it.

usage: python3 /engine/view.py table_specs/SITE_config.json [TABLE ...]

The model is shown the logical view only (site notes, the DDL, and per table its description, notes, column
descriptions, keys and write operations): never a binding, a selector or a script. This prints exactly that text
(`Catalog.logical_view` in /engine/sqlact/sql/catalog.py), after the user context. With table names, only the lines of
those tables. The last line gives the size of the whole view: the model reads all of it for every task.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    from sqlact.sql.catalog import Catalog
    from sqlact.sql.config_loader import load_exploration_config

    config = load_exploration_config(sys.argv[1])
    view = Catalog(config).logical_view()
    wanted = {name.casefold() for name in sys.argv[2:]}
    if wanted:
        keep, lines = False, []
        for line in view.splitlines():
            if line.startswith("Table "):
                keep = line[6:].split(":")[0].strip().casefold() in wanted
            elif not line.startswith(" "):
                keep = False
            if keep:
                lines.append(line)
        print("\n".join(lines))
    else:
        print("User / session context:", json.dumps(config.get("user_context", "")))
        print(view)
    print(f"\n[the whole logical view: {len(view):,} characters, {len(config.get('tables', {}))} tables]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
