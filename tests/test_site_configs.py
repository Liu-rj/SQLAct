import json
from pathlib import Path

import duckdb

from sqlact.sql.config_loader import load_exploration_config


CONFIG_PATHS = [
    Path("table_specs/shopping_config.json"),
    Path("table_specs/reddit_config.json"),
    Path("table_specs/gitlab_config.json"),
    Path("table_specs/shopping_admin_config.json"),
    Path("table_specs/map_config.json"),
    Path("table_specs/wikipedia_config.json"),
    Path("table_specs/webarena_config.json"),
]


def test_generated_site_configs_are_complete_and_executable():
    for path in CONFIG_PATHS:
        config = load_exploration_config(str(path))  # also rejects note fields no stage reads
        connection = duckdb.connect()
        connection.execute(config["schema"])
        declared = set(config["tables"])
        actual = {
            row[0]
            for row in connection.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'main'"
            ).fetchall()
        }
        assert actual == declared, path
        assert all((table.get("logical") or {}).get("description") for table in config["tables"].values()), path


def test_concrete_configs_do_not_contain_template_guidance_fields():
    for path in CONFIG_PATHS:
        raw = json.loads(path.read_text())
        assert "_purpose" not in raw
        assert "_discipline" not in raw
        assert "<The site's" not in raw.get("base_url", "")
