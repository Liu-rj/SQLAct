import json
from pathlib import Path

import pytest

from sqlact.sql.config_loader import load_exploration_config
from runner_utils.config_compose import COMBINED, SITE_ORDER, compose, render

ROOT = Path(__file__).resolve().parents[1]


def test_the_combined_config_is_the_composition_of_every_site():
    # table_specs/webarena_config.json is generated; edit the site configs, then regenerate it.
    assert COMBINED.read_text() == render(compose(SITE_ORDER)), "regenerate it with: python -m runner_utils.config_compose"
    load_exploration_config(str(COMBINED))


def test_two_sites_compose_to_their_own_tables(tmp_path):
    composed = compose(["reddit", "shopping"])
    shopping = json.loads((ROOT / "table_specs/shopping_config.json").read_text())
    reddit = json.loads((ROOT / "table_specs/reddit_config.json").read_text())
    assert set(composed["tables"]) == set(shopping["tables"]) | set(reddit["tables"])
    assert composed["site_notes"].startswith("[shopping] ") and "\n\n[reddit] " in composed["site_notes"]
    path = tmp_path / "reddit+shopping.json"
    path.write_text(json.dumps(composed))
    load_exploration_config(str(path))


def test_one_site_is_its_own_config():
    assert compose(["map"]) == json.loads((ROOT / "table_specs/map_config.json").read_text())


def test_a_table_defined_by_two_sites_is_refused(tmp_path):
    for site in ("map", "wikipedia"):
        config = json.loads((ROOT / f"table_specs/{site}_config.json").read_text())
        config["tables"]["places"] = {}
        (tmp_path / f"{site}_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="places"):
        compose(["map", "wikipedia"], configs_dir=tmp_path)
