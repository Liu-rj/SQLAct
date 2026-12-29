import unittest

from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import (
    load_exploration_config,
    validate_sql_against_config,
)

CONFIG_PATH = "table_specs/shopping_config.json"

BUY_PLAN = """
WITH Cat AS (SELECT name FROM categories WHERE name = 'Shoes'), Best AS (
    SELECT page_url, name FROM products WHERE price BETWEEN 100 AND 200 AND category IN (SELECT name FROM Cat) LIMIT 10
)
INSERT INTO shopping_cart (page_url, product_name, quantity)
SELECT page_url, name, 1 FROM Best;

INSERT INTO orders SELECT product_name, quantity FROM shopping_cart;
"""


class MultiStatementPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_exploration_config(CONFIG_PATH)

    def test_validation_covers_every_statement_in_a_block(self):
        is_valid, warnings = validate_sql_against_config(BUY_PLAN, self.config)

        self.assertTrue(is_valid, warnings)

    def test_validation_rejects_bad_provenance_in_second_statement(self):
        bad_plan = BUY_PLAN.replace("FROM shopping_cart", "FROM products")

        is_valid, warnings = validate_sql_against_config(bad_plan, self.config)

        self.assertFalse(is_valid)
        self.assertTrue(any("FROM shopping_cart" in w for w in warnings))

    def test_compiler_splits_a_block_into_one_plan_per_statement(self):
        plans = [plan.steps for plan in compile_agent_sql([BUY_PLAN], self.config)]

        self.assertEqual(len(plans), 2)
        self.assertEqual(
            [step.name for step in plans[0]], ["Cat", "Best", "write_shopping_cart"]
        )
        self.assertIn("INSERT INTO shopping_cart", plans[0][-1].sql)
        self.assertEqual([step.name for step in plans[1]], ["write_orders"])
        self.assertIn("INSERT INTO orders", plans[1][0].sql)
        self.assertIn("FROM shopping_cart", plans[1][0].sql)


class InsertFromValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_exploration_config(CONFIG_PATH)

    def test_logical_catalog_surfaces_set_action_semantics(self):
        text=Catalog(self.config).logical_view()
        self.assertIn("Consumes rows of shopping_cart",text)
        self.assertIn("One checkout consumes the whole selected set",text)
        self.assertNotIn("Proceed to Checkout",text)

    def test_routes_orders_insert_to_web(self):
        route = compile_agent_sql([
            "INSERT INTO orders SELECT product_name, quantity FROM shopping_cart"
        ], self.config)[0].steps[-1].route

        self.assertEqual(route, "web_insert")

    def test_accepts_direct_from_source(self):
        is_valid, warnings = validate_sql_against_config(
            "INSERT INTO orders SELECT product_name, quantity FROM shopping_cart",
            self.config,
        )

        self.assertTrue(is_valid, warnings)

    def test_accepts_source_read_through_cte(self):
        sql = """
        WITH Cart AS (
            SELECT product_name, quantity FROM shopping_cart
        )
        INSERT INTO orders SELECT product_name, quantity FROM Cart
        """
        is_valid, warnings = validate_sql_against_config(sql, self.config)

        self.assertTrue(is_valid, warnings)

    def test_rejects_rows_from_another_table(self):
        is_valid, warnings = validate_sql_against_config(
            "INSERT INTO orders SELECT name FROM products", self.config
        )

        self.assertFalse(is_valid)
        self.assertTrue(any("FROM shopping_cart" in w for w in warnings))

    def test_rejects_values_form_without_provenance(self):
        is_valid, warnings = validate_sql_against_config(
            "INSERT INTO orders (status) VALUES ('Pending')", self.config
        )

        self.assertFalse(is_valid)
        self.assertTrue(any("FROM shopping_cart" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
