"""Config notes: the planner reads the site notes, each table's note and each column's description; the
loader rejects note fields that no stage reads, and readability comes from a table's read contract."""

import json
import tempfile
import unittest


from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import CompileError, compile_agent_sql
from sqlact.sql.config_loader import load_exploration_config

READ = {"url": {"source": "fixed", "fixed": "/list/"}, "access_keys": ["page_url"], "row_selector": "li",
        "fields": {"page_url": {"selector": "a", "attr": "href"}, "name": {"selector": "a"}}}


def config(**table):
    items = {"start_url": "http://example.com/list/", "columns": ["page_url", "name", "price"],
             "logical": {"description": "Items for sale."}, "endpoint_read": READ, **table}
    return {
        "base_url": "http://example.com",
        "schema": "CREATE TABLE items (\n    page_url TEXT PRIMARY KEY,\n    name TEXT,\n    price DOUBLE\n);\n"
                  "CREATE TABLE votes (\n    page_url TEXT\n);\n",
        "site_notes": "Prices are in dollars on every page.\nA vote is final.",
        "tables": {
            "items": items,
            "votes": {"start_url": "http://example.com/vote/", "columns": ["page_url"],
                      "logical": {"description": "Write-only votes."},
                      "insert": {"columns": ["page_url"], "goal": "Vote for the item."}},
        },
    }


def load(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(cfg, handle)
    return load_exploration_config(handle.name)


class NotesLayoutTest(unittest.TestCase):
    def test_table_note_and_column_descriptions_load(self):
        cfg = load(config(notes={"table": "One row per item.", "columns": {"price": {"description": "price in dollars."}}}))
        self.assertEqual(cfg["tables"]["items"]["notes"]["table"], "One row per item.")

    def test_retired_table_keys_are_rejected(self):
        for key in ("select", "entry_goal", "max_pagination_pages"):
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, f"retired key '{key}'"):
                load(config(**{key: {}}))

    def test_retired_note_keys_are_rejected(self):
        for key in ("limit", "pagination"):
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, f"retired note '{key}'"):
                load(config(notes={key: "12 per page."}))

    def test_column_notes_hold_only_a_description(self):
        with self.assertRaisesRegex(AssertionError, "only a description is read"):
            load(config(notes={"columns": {"price": {"description": "price.", "ordering": "Sortable."}}}))

    def test_unknown_note_keys_and_undeclared_columns_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "unknown note keys"):
            load(config(notes={"summary": "x"}))
        with self.assertRaisesRegex(AssertionError, "undeclared columns"):
            load(config(notes={"columns": {"color": {"description": "x"}}}))

    def test_a_table_needs_a_read_or_write_contract(self):
        cfg = config()
        del cfg["tables"]["items"]["endpoint_read"]
        with self.assertRaisesRegex(AssertionError, "endpoint_read, insert, update, delete"):
            load(cfg)


class PlannerViewTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load(config(notes={"table": "One row per item.", "columns": {"price": {"description": "price in dollars."}}}))
        self.view = Catalog(self.cfg).logical_view()

    def test_site_notes_are_a_header_before_the_tables(self):
        lines = self.view.splitlines()
        self.assertEqual(lines[1:4], ["Site notes:", "  Prices are in dollars on every page.", "  A vote is final."])
        self.assertLess(self.view.index("A vote is final."), self.view.index("CREATE TABLE"))

    def test_the_table_note_follows_the_table_description(self):
        self.assertIn("Table items: Items for sale.\n  Note: One row per item.\n", self.view)
        self.assertIn("  price: price in dollars.", self.view)

    def test_only_tables_with_a_read_contract_are_readable(self):
        catalog = Catalog(self.cfg)
        self.assertTrue(catalog.readable("items"))
        self.assertFalse(catalog.readable("votes"))
        self.assertEqual(self.view.count("SELECT: readable"), 1)
        with self.assertRaisesRegex(CompileError, "votes is not readable"):
            compile_agent_sql(["SELECT page_url FROM votes"], catalog)


if __name__ == "__main__":
    unittest.main()
