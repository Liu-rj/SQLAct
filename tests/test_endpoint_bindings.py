import unittest

from sqlact.sql.config_loader import (
    load_exploration_config,
    validate_sql_against_config,
)
from sqlact.sql.endpoint_executor import (
    _classify_conditions,
    _compile_binding,
    _match_condition,
)

from sqlact.sql.catalog import Catalog

CONFIG = load_exploration_config("table_specs/shopping_config.json")
PRODUCTS = CONFIG["tables"]["products"]["endpoint_read"]


def comparison(left, operator, right):
    return {"type": "comparison", "left": left, "operator": operator, "right": right}


class PatternCompilerTest(unittest.TestCase):
    def test_function_form(self):
        p = _compile_binding({"match": "semantic_like(name, $kw)"})
        self.assertEqual(p["form"], "function")
        values = _match_condition(
            p,
            {
                "type": "function_call",
                "name": "semantic_like",
                "args": ["p.name", "'Sony headphones'"],
            },
        )
        self.assertEqual(values, {"$kw": "Sony headphones"})

    def test_equality_form_alias_and_case(self):
        p = _compile_binding({"match": "category = '$v'"})
        values = _match_condition(p, comparison("p.Category", "=", "'Video Games'"))
        self.assertEqual(values, {"$v": "Video Games"})

    def test_range_forms(self):
        between = _compile_binding({"match": "price BETWEEN $lo AND $hi"})
        values = _match_condition(
            between,
            {"type": "between", "raw_value": "price BETWEEN 0 AND 25"},
        )
        self.assertEqual(values, {"$lo": "0", "$hi": "25"})

        lower = _compile_binding({"match": "price >= $lo"})
        self.assertEqual(
            _match_condition(lower, comparison("price", ">=", "100")),
            {"$lo": "100"},
        )
        self.assertIsNone(_match_condition(lower, comparison("price", "<=", "100")))
        upper = _compile_binding({"match": "price <= $hi"})
        self.assertEqual(
            _match_condition(upper, comparison("price", "<", "25")),
            {"$hi": "25"},
        )

    def test_no_match_returns_none(self):
        p = _compile_binding({"match": "semantic_like(name, $kw)"})
        self.assertIsNone(
            _match_condition(
                p,
                {
                    "type": "function_call",
                    "name": "semantic_like",
                    "args": ["category", "'x'"],
                },
            )
        )


class BindingClassificationTest(unittest.TestCase):
    def test_bindings_drive_classification(self):
        bound, residual, access = _classify_conditions(
            PRODUCTS,
            [
                {
                    "type": "function_call",
                    "name": "semantic_like",
                    "args": ["name", "'Sony'"],
                },
                comparison("category", "=", "'Video Games'"),
                comparison("stars", ">=", "4"),
            ],
        )
        self.assertEqual(len(bound), 2)  # semantic_like + category
        self.assertEqual(len(residual), 1)  # stars
        self.assertEqual(access, [])

    def test_approximate_binding_stays_residual_too(self):
        bound, residual, _access = _classify_conditions(
            PRODUCTS,
            [
                {
                    "type": "function_call",
                    "name": "semantic_like",
                    "args": ["name", "'Sony'"],
                }
            ],
        )
        self.assertEqual(len(bound), 1)
        # Acquisition is approximate; the original SQL is evaluated by shared replay.
        self.assertTrue(bound[0][1].get("approximate"))


class LogicalCatalogBoundaryTest(unittest.TestCase):
    def test_endpoint_templates_stay_out_of_planning_context(self):
        text = Catalog(CONFIG).logical_view()
        self.assertIn("categories", text)
        self.assertNotIn("Endpoint read template", text)
        for internal in ("param_bindings", "row_selector", "data-price-amount", "product_list_limit"):
            self.assertNotIn(internal, text)
        # Declared navigation patterns describe answer destinations (URLs a
        # navigation task returns), not acquisition templates.
        for line in text.splitlines():
            if "product_list_order" in line:
                self.assertTrue(line.lstrip().startswith("Navigation:"), line)


class CanonicalFormValidationTest(unittest.TestCase):
    def test_split_range_is_local_replay_safe(self):
        sql = (
            "WITH Cat AS (SELECT name FROM categories WHERE name = 'Video Games') "
            "SELECT name, price FROM products "
            "WHERE category IN (SELECT name FROM Cat) AND price >= 10 AND price <= 25 "
            "LIMIT 5"
        )
        is_valid, warnings = validate_sql_against_config(sql, CONFIG)
        self.assertTrue(is_valid, warnings)
        self.assertEqual(warnings, [])

    def test_between_form_is_clean(self):
        sql = (
            "WITH Cat AS (SELECT name FROM categories WHERE name = 'Video Games') "
            "SELECT name, price FROM products "
            "WHERE category IN (SELECT name FROM Cat) AND price BETWEEN 10 AND 25 "
            "LIMIT 5"
        )
        is_valid, warnings = validate_sql_against_config(sql, CONFIG)
        self.assertTrue(is_valid, warnings)

    def test_unknown_column_is_rejected_before_acquisition(self):
        # description is not a products column; reject it before either read adapter runs.
        sql = (
            "SELECT name FROM products "
            "WHERE satisfy(description, 'fits 11 cards') LIMIT 3"
        )
        is_valid, warnings = validate_sql_against_config(sql, CONFIG)
        self.assertFalse(is_valid)


if __name__ == "__main__":
    unittest.main()


class AnchoredPatternBindingTest(unittest.TestCase):
    def pattern(self, text):
        return {"type": "pattern", "column": "name", "operator": "ILIKE", "pattern": text}

    def test_an_approximate_search_takes_a_prefix_or_suffix_patterns_text(self):
        search = _compile_binding({"match": "name ILIKE '%$v%'", "approximate": True})
        self.assertEqual(_match_condition(search, self.pattern("EYZUTAK%")), {"$v": "EYZUTAK"})
        self.assertEqual(_match_condition(search, self.pattern("%Pack of 12")), {"$v": "Pack of 12"})
        self.assertEqual(_match_condition(search, self.pattern("Sony")), {"$v": "Sony"})
        self.assertEqual(_match_condition(search, self.pattern("%Sony%")), {"$v": "Sony"})

    def test_an_exact_substring_filter_takes_only_contains_patterns(self):
        exact = _compile_binding({"match": "name ILIKE '%$v%'"})
        self.assertIsNone(_match_condition(exact, self.pattern("EYZUTAK%")))
        self.assertEqual(_match_condition(exact, self.pattern("%Sony%")), {"$v": "Sony"})
