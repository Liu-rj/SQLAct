import json
import re
import unittest
from pathlib import Path

import duckdb

from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.endpoint_executor import (
    EndpointSession,
    _bind_base_url,
    _classify_conditions,
    _resolve_keys,
    parse_rows,
    parse_single,
    fetch_candidates,
    _t_int,
    _t_url_path,
    _t_branch_from_url,
    _t_datetime,
    _t_prefix,
    _t_namespace,
    _unwrap_html_response,
    _json_records,
    _fetch_bounded,
    _inject_page_values,
)

FIXTURES = Path(__file__).parent / "fixtures" / "shopping"
CONFIG = load_exploration_config("table_specs/shopping_config.json")["tables"]


def fixture(name):
    return (FIXTURES / name).read_text()


# Shared fixture session and condition builders


class FakeSession(EndpointSession):
    """Fixture-backed session: maps URL patterns to saved pages."""

    def __init__(self):
        self.base_url = "http://shopping.invalid:7770"
        self.fetched: list[str] = []
        self._product_id_cache = {}
        self._category_index = None
        self.last_listing = None
        self._tick = 0

    def get(self, url):
        self.fetched.append(url)
        if url.startswith("/"):
            url = self.base_url + url
        if "catalogsearch/result" in url:
            return fixture("search.html")
        if "/sales/order/history" in url:
            return fixture("orders.html")
        if "/sales/order/view/order_id/170" in url:
            return fixture("order.html")
        if "listAjax" in url:
            return fixture("reviews.html")
        if url.endswith("white.html"):
            return fixture("product.html")
        raise AssertionError(f"unstubbed URL: {url}")


def make_conn():
    conn = duckdb.connect()
    conn.create_function(
        "semantic_like",
        lambda content, keyword: bool(content)
        and all(w.lower() in content.lower() for w in str(keyword).split()),
        parameters=["VARCHAR", "VARCHAR"],
        return_type="BOOLEAN",
    )
    conn.create_function(
        "satisfy",
        lambda content, constraint: True,
        parameters=["VARCHAR", "VARCHAR"],
        return_type="BOOLEAN",
    )
    return conn


def cond_comparison(left, operator, right):
    return {"type": "comparison", "left": left, "operator": operator, "right": right}


def cond_semantic(column, terms):
    return {"type": "function_call", "name": "semantic_like",
            "args": [column, f"'{terms}'"]}


# Predicate classification and access keys


class ClassificationTest(unittest.TestCase):
    def test_endpoint_session_bypasses_environment_proxy(self):
        session = EndpointSession("http://shopping.invalid:7770", None)
        self.assertFalse(session.http.trust_env)

    def test_navigation_provenance_wins_over_ambiguous_name_lookup(self):
        session = EndpointSession("http://shopping.invalid:7770", None)
        session.navigation_source = {'table':'categories','column':'name','url_column':'page_url'}
        session.remember_relation_navigation([{
            'table':'categories', 'row':{'name':'Shoes'},
            'urls':{'page_url':'/clothing-shoes-jewelry/women/shoes.html'}
        }])
        spec = CONFIG["products"]["endpoint_read"]
        binding = next(
            binding for binding in spec["param_bindings"]
            if binding["match"] == "category = '$v'"
        )
        base_url = _bind_base_url(
            spec,
            [(
                cond_comparison("category", "=", "'Shoes'"),
                binding,
                {"$v": "Shoes"},
            )],
            {},
            None,
            session,
        )
        self.assertTrue(base_url.startswith("/clothing-shoes-jewelry/women/shoes.html"))

    def test_products_classification(self):
        spec = CONFIG["products"]["endpoint_read"]
        param, residual, access = _classify_conditions(
            spec,
            [
                cond_semantic("name", "Sony"),
                cond_comparison("category", "=", "'Video Games'"),
                cond_comparison("price", "between", "0 and 25"),
                cond_comparison("stars", ">=", "4"),
            ],
        )
        self.assertEqual(len(param), 2)      # category, price-between
        self.assertEqual(len(residual), 2)   # semantic_like (approx), stars
        self.assertEqual(access, [])

    def test_unservable_column_rejects(self):
        spec = CONFIG["products"]["endpoint_read"]
        self.assertIsNone(
            _classify_conditions(
                spec, [cond_comparison("bogus_column", "=", "'x'")]
            )
        )

    def test_orders_status_is_residual(self):
        spec = CONFIG["orders"]["endpoint_read"]
        param, residual, access = _classify_conditions(
            spec, [cond_comparison("status", "=", "'Canceled'")]
        )
        self.assertEqual(param, [])
        self.assertEqual(len(residual), 1)

    def test_name_equality_is_an_approximate_endpoint_binding(self):
        spec = CONFIG["products"]["endpoint_read"]
        bound, residual, access = _classify_conditions(
            spec,
            [cond_comparison("name", "=", "'Wireless Earbuds'")],
        )
        self.assertEqual(len(bound), 1)
        self.assertTrue(bound[0][1]["approximate"])
        self.assertEqual(residual, [])
        self.assertEqual(access, [])


    def test_function_binding_preserves_case_sensitive_literal_for_endpoint(self):
        spec = {
            "param_bindings": [
                {"match": "semantic_like(labels, $kw)", "param": "label", "value": "$kw", "approximate": True}
            ],
            "fields": {"labels": {}},
        }
        condition = {
            "type": "function_call",
            "name": "semantic_like",
            "args": ["labels", "'bug'"],
            "raw_args": ["labels", "'BUG'"],
        }
        bound, _, _ = _classify_conditions(spec, [condition])
        self.assertEqual(bound[0][2], {"$kw": "BUG"})

    def test_sql_function_expression_is_a_parseable_residual(self):
        spec = {
            "param_bindings": [],
            "fields": {"created_at": {}, "sha": {}},
        }
        condition = cond_comparison(
            "strftime('%m-%d',created_at)", "=", "'03-02'"
        )
        bound, residual, access = _classify_conditions(spec, [condition])
        self.assertEqual(bound, [])
        self.assertEqual(len(residual), 1)
        self.assertEqual(access, [])

    def test_order_number_is_a_row_field_not_an_entry_key(self):
        for table in ("orders", "order_product", "order_details"):
            spec = CONFIG[table]["endpoint_read"]
            bound, residual, access = _classify_conditions(
                spec,
                [cond_comparison("order_number", "=", "'000000170'")],
            )
            self.assertEqual(bound, [])
            self.assertEqual(len(residual), 1)
            self.assertEqual(access, [])

    def test_resolve_keys_preserves_url_punctuation(self):
        spec = CONFIG["order_product"]["endpoint_read"]
        keys = _resolve_keys(
            spec,
            [
                cond_comparison(
                    "order_product_page_url",
                    "=",
                    "'http://shopping.invalid:7770/order,(a).html'",
                )
            ],
            [],
            FakeSession(),
        )
        self.assertEqual(keys, ["http://shopping.invalid:7770/order,(a).html"])

    def test_fixed_endpoint_can_replay_item_access_key_lookup(self):
        result = fetch_candidates(
            table="orders",
            table_cfg=CONFIG["orders"],
            columns=["order_number", "date"],
            conditions=[
                cond_comparison(
                    "order_number",
                    "=",
                    "'000000148'",
                )
            ],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=FakeSession(),
            conn=make_conn(),
        )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(len(result), 1)

    def test_cast_order_number_is_a_local_residual_over_fixed_listing(self):
        result = fetch_candidates(
            table="orders",
            table_cfg=CONFIG["orders"],
            columns=["order_number", "date"],
            conditions=[
                cond_comparison(
                    "CAST(order_number AS INTEGER)", "=", "187"
                )
            ],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=FakeSession(),
            conn=make_conn(),
        )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(len(result), 1)



# HTML/JSON parsing and field transformations


class ParserTest(unittest.TestCase):
    def test_integer_transform_accepts_display_counts(self):
        self.assertEqual(_t_int("#12"), 12)
        self.assertEqual(_t_int("1,234 submissions"), 1234)
        self.assertEqual(_t_int("1.5k"), 1500)
        self.assertEqual(_t_int("1.5 k users"), 1500)
        # Postmill writes a negative score with the typographic minus sign.
        self.assertEqual(_t_int("−2−"), -2)

    def test_url_path_transform_normalizes_relative_repository_links(self):
        self.assertEqual(_t_url_path("/a11yproject/a11yproject.com"), "a11yproject/a11yproject.com")

    def test_branch_transform_reads_repository_link(self):
        self.assertEqual(_t_branch_from_url("/primer/design/-/tree/gh-page"), "gh-page")

    def test_datetime_transform_normalizes_admin_display(self):
        self.assertEqual(_t_datetime("Apr 24, 2023, 2:55:10 PM"), "2023-04-24 14:55:10")

    def test_prefix_transform_normalizes_tooltip_label(self):
        self.assertEqual(_t_prefix("Public - The project can be accessed without authentication."), "Public")

    def test_namespace_transform_removes_rendered_separator(self):
        self.assertEqual(_t_namespace("The A11Y Project /"), "The A11Y Project")

    def test_json_html_response_is_unwrapped_for_row_parsing(self):
        self.assertEqual(_unwrap_html_response('{"html":"<li>ok</li>"}'), "<li>ok</li>")

    def test_json_record_mapping_and_fixed_state(self):
        spec = {
            "json_records": {"fixed_values": {"branch": "main"}},
            "fields": {
                "name": {"json_key": "author_name"},
                "commit_count": {"value": 1, "transform": "int"},
                "branch": {},
            },
        }
        rows = _json_records('[{"author_name":"Ada","date":"2023-01-01"}]', spec)
        self.assertEqual(rows, [{"name": "Ada", "commit_count": 1, "branch": "main"}])

    def test_json_record_aggregation_counts_events_per_group(self):
        spec = {
            "json_records": {"aggregate": {"group_by": ["name"], "count_column": "commit_count"}},
            "fields": {"name": {"json_key": "author"}, "commit_count": {"value": 1, "transform": "int"}},
        }
        rows = _json_records('[{"author":"Ada"},{"author":"Ada"},{"author":"Bob"}]', spec)
        self.assertEqual(rows, [{"name": "Ada", "commit_count": 2}, {"name": "Bob", "commit_count": 1}])

    def test_embedded_attribute_json_records_follow_configured_path(self):
        spec = {
            "json_records": {"embedded_attr": "data-members-data", "path": "user.members"},
            "fields": {
                "username": {"json_key": "user.username"},
                "role": {"json_key": "access_level.string_value"},
            },
        }
        payload = '<div data-members-data=\'{"user":{"members":[{"user":{"username":"yjlou"},"access_level":{"string_value":"Developer"}}]}}\'></div>'
        self.assertEqual(
            _json_records(payload, spec),
            [{"username": "yjlou", "role": "Developer"}],
        )

    def test_json_html_wrapper_still_uses_html_parser_when_json_records_declared(self):
        spec = {"json_records": {"fixed_values": {"branch": "main"}}, "fields": {"name": {"selector": "li"}}}
        self.assertEqual(_json_records('{"html":"<li>ok</li>"}', spec), None)


    def test_products_cards(self):
        rows = parse_rows(fixture("search.html"),
                          CONFIG["products"]["endpoint_read"])
        self.assertEqual(len(rows), 4)
        first = rows[0]
        self.assertEqual(first["price"], 0.01)
        self.assertTrue(first["name"])
        self.assertTrue(first["page_url"].endswith(".html"))
        self.assertEqual(first["review_page_url"], first["page_url"])

    def test_orders_rows(self):
        rows = parse_rows(fixture("orders.html"),
                          CONFIG["orders"]["endpoint_read"])
        self.assertEqual(len(rows), 5)
        first = rows[0]
        self.assertEqual(first["order_number"], "000000170")
        self.assertEqual(first["date"], "2023-05-17")
        self.assertEqual(first["grand_total"], 365.42)
        self.assertEqual(first["status"], "Canceled")
        self.assertTrue(first["page_url"].endswith("order_id/170/"))
        self.assertEqual(first["order_product_page_url"], first["page_url"])

    def test_order_details_single(self):
        row = parse_single(fixture("order.html"),
                           CONFIG["order_details"]["endpoint_read"])
        self.assertEqual(row["order_number"], "000000170")
        self.assertEqual(row["subtotal"], 350.42)
        self.assertEqual(row["shipping_fee"], 15.0)
        self.assertEqual(row["grand_total"], 365.42)
        self.assertEqual(row["shipping_method"], "Flat Rate - Fixed")
        self.assertEqual(row["payment_method"], "Check / Money order")
        self.assertIn("San Mateo", row["shipping_address"])

    def test_order_product_rows(self):
        rows = parse_rows(fixture("order.html"),
                          CONFIG["order_product"]["endpoint_read"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["SKU"], "B087QSCXGT")
        self.assertEqual(rows[0]["unit_price"], 250.8)
        self.assertEqual(rows[0]["quantity"], 1)
        self.assertEqual(rows[0]["order_number"], "000000170")

    def test_product_details_single(self):
        row = parse_single(fixture("product.html"),
                           CONFIG["product_details"]["endpoint_read"])
        self.assertEqual(row["SKU"], "B09RB14X4D")
        self.assertIn("Wireless Earbuds", row["name"])
        self.assertIn("Product Quick Look", row["description"])

    def test_review_rows(self):
        rows = parse_rows(fixture("reviews.html"),
                          CONFIG["product_review"]["endpoint_read"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["reviewer_name"], "Ada Miller")
        self.assertEqual(rows[0]["rating"], 5)
        self.assertEqual(rows[0]["summary"], "Great")


# Candidate acquisition, pagination and SQL bounds


class CandidateAcquisitionTest(unittest.TestCase):
    def test_candidate_only_keyed_read_does_not_apply_sql_limit_before_replay(self):
        class KeyedSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if url.endswith("/one"):
                    return "<article><span class='value'>1</span></article><article><span class='value'>2</span></article>"
                raise AssertionError(url)

        spec = {
            "url": {"source": "access_key", "key": "page_url"},
            "access_keys": ["page_url"],
            "param_bindings": [],
            "fields": {"value": {"selector": ".value", "transform": "int"}},
            "row_selector": "article",
        }
        session = KeyedSession()
        frame = fetch_candidates(
            table="values",
            table_cfg={"endpoint_read": spec},
            columns=["page_url", "value"],
            conditions=[
                cond_comparison("page_url", "=", "'http://shopping.invalid:7770/one'"),
                cond_comparison("value", ">=", "0"),
            ],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=session,
            conn=make_conn(),
            sql="SELECT page_url, value FROM values WHERE page_url = 'http://shopping.invalid:7770/one' AND value >= 0 LIMIT 1",
        )
        self.assertIsNotNone(frame)
        self.assertEqual(len(frame), 2)

    def test_complete_candidate_scan_does_not_slice_offset_or_limit(self):
        class PaginatedSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if "page=1" in url:
                    return "<article><span class='value'>1</span></article><article><span class='value'>2</span></article>"
                if "page=2" in url:
                    return "<article><span class='value'>3</span></article>"
                return ""

        spec = {
            "row_selector": "article",
            "fields": {"value": {"selector": ".value", "transform": "int"}},
        }
        session = PaginatedSession()
        rows = _fetch_bounded(
            session,
            make_conn(),
            spec,
            [],
            lambda page, last_html=None: f"/values?page={page}",
            scan_limit=1,
            scan_offset=1,
            complete_scan=True,
        )
        self.assertEqual([row["value"] for row in rows], [1, 2, 3])

    def test_path_template_pagination_follows_path_page_numbers(self):
        from sqlact.sql.endpoint_executor import _pagination_url_fn, _fetch_bounded

        class PathSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.endswith("/forums/by_submissions/1"):
                    return "<article><span class='value'>1</span></article>"
                if url.endswith("/forums/by_submissions/2"):
                    return "<article><span class='value'>2</span></article>"
                return ""

        spec = {
            "row_selector": "article",
            "fields": {"value": {"selector": ".value", "transform": "int"}},
        }
        session = PathSession()
        url_for_page = _pagination_url_fn(
            {"path_template": "/forums/by_submissions/{page}"},
            "/forums", session,
        )
        rows = _fetch_bounded(
            session, make_conn(), spec, [], url_for_page,
            scan_limit=None, scan_offset=0, complete_scan=True,
        )
        self.assertEqual([row["value"] for row in rows], [1, 2])

    def test_next_link_pagination_follows_cursor_links_until_absent(self):
        from sqlact.sql.endpoint_executor import _pagination_url_fn, _fetch_bounded

        PAGE1 = ("<article><span class='value'>1</span></article>"
                 "<a href='/f/x?next%5Bid%5D=5'>More</a>")
        PAGE2 = ("<article><span class='value'>2</span></article>")

        class CursorSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if url == self.base_url + "/f/x":
                    return PAGE1
                if "next%5Bid%5D=5" in url:
                    return PAGE2
                raise AssertionError(url)

        spec = {
            "row_selector": "article",
            "fields": {"value": {"selector": ".value", "transform": "int"}},
        }
        session = CursorSession()
        url_for_page = _pagination_url_fn(
            {"next_link": {"selector": "a", "text": "More"}},
            "/f/x", session,
        )
        rows = _fetch_bounded(
            session, make_conn(), spec, [], url_for_page,
            scan_limit=None, scan_offset=0, complete_scan=True,
        )
        self.assertEqual([row["value"] for row in rows], [1, 2])
        self.assertEqual(len(session.fetched), 2)

    def test_next_selector_reads_json_wrapped_pages(self):
        import json
        from sqlact.sql.endpoint_executor import _pagination_url_fn, _fetch_bounded

        # GitLab's issues.json wraps the list HTML in {"html": ...} with < and > escaped; its last
        # page keeps a disabled Next link (href '#'), and a page past the end answers with the last page.
        def page(value, next_href):
            html = (f"<article><span class='value'>{value}</span></article>"
                    f"<a rel='next' href='{next_href}'>Next</a>")
            return json.dumps({"html": html}).replace("<", "\\u003c").replace(">", "\\u003e")

        class WrappedSession(FakeSession):
            strict_reads = True
            read_diagnostics = []

            def get(self, url):
                self.fetched.append(url)
                return page(1, "/issues.json?page=2") if "page=1" in url else page(2, "#")

        spec = {
            "row_selector": "article",
            "fields": {"value": {"selector": ".value", "transform": "int"}},
            "pagination": {"page_param": "page", "next_selector": "a[rel=next]:not([href='#'])"},
        }
        session = WrappedSession()
        url_for_page = _pagination_url_fn(spec["pagination"], "/issues.json", session)
        rows = _fetch_bounded(
            session, make_conn(), spec, [], url_for_page,
            scan_limit=None, scan_offset=0, complete_scan=True,
        )
        self.assertEqual([row["value"] for row in rows], [1, 2])
        self.assertEqual(session.read_diagnostics[-1]["reason"], "no_next_control")

    def test_declared_end_status_terminates_path_template_pagination(self):
        import requests
        from sqlact.sql.endpoint_executor import _pagination_url_fn, _fetch_bounded

        class EndStatusSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.endswith("/forums/by_submissions/{n}".format(n=1)):
                    return "<article><span class='value'>1</span></article>"
                if url.endswith("/forums/by_submissions/2"):
                    return "<article><span class='value'>2</span></article>"
                response = requests.models.Response()
                response.status_code = 404
                response.url = url
                raise requests.HTTPError(response=response)

        spec = {
            "row_selector": "article",
            "fields": {"value": {"selector": ".value", "transform": "int"}},
        }
        session = EndStatusSession()
        url_for_page = _pagination_url_fn(
            {"path_template": "/forums/by_submissions/{page}", "end_on_status": [404]},
            "/forums", session,
        )
        rows = _fetch_bounded(
            session, make_conn(), spec, [], url_for_page,
            scan_limit=None, scan_offset=0, complete_scan=True,
            end_statuses={404},
        )
        self.assertEqual([row["value"] for row in rows], [1, 2])
        with self.assertRaises(requests.HTTPError):
            _fetch_bounded(
                session, make_conn(), spec, [], url_for_page,
                scan_limit=None, scan_offset=0, complete_scan=True,
            )

    def test_endpoint_can_record_human_landing_separately_from_fetch_url(self):
        class LandingSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if "/ajax" in url:
                    return "<article><span class='name'>A</span></article>"
                raise AssertionError(url)

        spec = {
            "url": {"source": "fixed", "fixed": "/ajax", "landing": "/human"},
            "param_bindings": [
                {"match": "name = '$v'", "param": "q", "value": "$v", "approximate": True}
            ],
            "access_keys": [],
            "fields": {"name": {"selector": ".name"}},
            "row_selector": "article",
        }
        session = LandingSession()
        frame = fetch_candidates(
            table="values",
            table_cfg={"endpoint_read": spec},
            columns=["name"],
            conditions=[cond_comparison("name", "=", "'A'")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=session,
            conn=make_conn(),
            sql="SELECT name FROM values WHERE name = 'A' LIMIT 1",
        )
        self.assertIsNotNone(frame)
        self.assertEqual(session.last_listing[0], "http://shopping.invalid:7770/human?q=A")
        self.assertIn("/ajax", session.fetched[0])

    def test_exact_binding_fills_a_page_wide_null_column(self):
        class StateSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if "/issues.json" in url:
                    return "<li class='issue'><span class='title'>A</span></li>"
                raise AssertionError(url)

        spec = {
            "url": {"source": "fixed", "fixed": "/issues.json"},
            "param_bindings": [
                {"match": "state = '$v'", "param": "state", "value": "$v", "approximate": False}
            ],
            "access_keys": [],
            "fields": {
                "title": {"selector": ".title"},
                "state": {"selector": ".missing"},
            },
            "row_selector": "li.issue",
        }
        frame = fetch_candidates(
            table="issues",
            table_cfg={"endpoint_read": spec},
            columns=["title", "state"],
            conditions=[cond_comparison("state", "=", "'opened'")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=StateSession(),
            conn=make_conn(),
            sql="SELECT title, state FROM issues WHERE state = 'opened'",
        )
        self.assertEqual(frame.to_dict("records"), [{"title": "A", "state": "opened"}])

    def test_page_values_use_request_parameter_or_default(self):
        rows = [{"state": None}, {"state": "closed"}]
        spec = {"page_values": {"state": {"param": "state", "default": "opened"}}}
        self.assertEqual(
            _inject_page_values(rows, spec, "/issues.json?state=closed"),
            [{"state": "closed"}, {"state": "closed"}],
        )
        rows = [{"state": None}]
        self.assertEqual(
            _inject_page_values(rows, spec, "/issues.json"),
            [{"state": "opened"}],
        )

    def test_binding_value_map_is_used_for_fetch_and_landing(self):
        spec = {
            "url": {"source": "fixed", "fixed": "/ajax", "landing": "/orders"},
            "param_bindings": [
                {
                    "match": "status = '$v'",
                    "param": "status",
                    "value": "$v",
                    "value_map": {"Suspected Fraud": "fraud"},
                    "approximate": False,
                }
            ],
            "access_keys": [],
            "fields": {"status": {"selector": ".status"}},
            "row_selector": "article",
        }
        session = FakeSession()
        session.get = lambda url: "<article><span class='status'>fraud</span></article>"
        frame = fetch_candidates(
            table="orders",
            table_cfg={"endpoint_read": spec},
            columns=["status"],
            conditions=[cond_comparison("status", "=", "'Suspected Fraud'")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=session,
            conn=make_conn(),
            sql="SELECT status FROM orders WHERE status = 'Suspected Fraud' LIMIT 1",
        )
        self.assertEqual(frame.to_dict("records"), [{"status": "fraud"}])
        self.assertEqual(session.last_listing[0], "http://shopping.invalid:7770/orders?status=fraud")

    def test_resolve_endpoint_can_bind_a_branch_path(self):
        class BranchSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if url.endswith("/repo"):
                    return '<div data-project-root-path="/repo"></div>'
                if "/graphs/php52?format=json" in url:
                    return '[{"author_name":"Ada","author_email":"ada@example.com"}]'
                raise AssertionError(url)

        spec = {
            "url": {
                "source": "resolve",
                "resolve": {
                    "via_page": "project_page_url",
                    "extract": r'data-project-root-path="([^"]+)"',
                    "template": "{id}/-/graphs/{branch}?format=json",
                },
                "landing": "{id}/-/graphs/{branch}",
            },
            "param_bindings": [
                {
                    "match": "branch = '$v'",
                    "url": {"via": "path", "placeholder": "branch"},
                    "value": "$v",
                    "approximate": False,
                }
            ],
            "access_keys": ["project_page_url"],
            "json_records": {"embedded_items": False},
            "fields": {
                "name": {"json_key": "author_name"},
                "email": {"json_key": "author_email"},
                "branch": {"json_key": "branch"},
            },
        }
        session = BranchSession()
        frame = fetch_candidates(
            table="contributors",
            table_cfg={"endpoint_read": spec},
            columns=["name", "email", "branch"],
            conditions=[
                cond_comparison("project_page_url", "=", "'http://shopping.invalid:7770/repo'"),
                cond_comparison("branch", "=", "'php52'"),
            ],
            start_url_entries=[],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=session,
            conn=make_conn(),
            sql="SELECT name, email, branch FROM contributors WHERE project_page_url = 'http://shopping.invalid:7770/repo' AND branch = 'php52'",
        )
        self.assertEqual(frame.to_dict("records"), [{"name": "Ada", "email": "ada@example.com", "branch": "php52"}])
        self.assertIn("/graphs/php52?format=json", session.fetched[-1])
        self.assertEqual(session.last_listing[0], "http://shopping.invalid:7770/repo/-/graphs/php52")

    def test_empty_approximate_narrowing_retries_without_search_parameter(self):
        class ApproximateSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if "q=help+needed" in url:
                    return ""
                return "<article><span class='name'>help wanted</span></article>"

        spec = {
            "url": {"source": "fixed", "fixed": "/issues"},
            "param_bindings": [
                {"match": "semantic_like(name, $kw)", "param": "q", "value": "$kw", "approximate": True}
            ],
            "access_keys": [],
            "fields": {"name": {"selector": ".name"}},
            "row_selector": "article",
        }
        session = ApproximateSession()
        frame = fetch_candidates(
            table="issues",
            table_cfg={"endpoint_read": spec},
            columns=["name"],
            conditions=[cond_semantic("name", "help needed")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=1,
            scan_offset=0,
            session=session,
            conn=make_conn(),
            sql="SELECT name FROM issues WHERE semantic_like(name, 'help needed') LIMIT 1",
        )
        self.assertEqual(frame.to_dict("records"), [{"name": "help wanted"}])
        self.assertGreaterEqual(len(session.fetched), 2)

    def test_fixed_single_page_endpoint_uses_parse_single(self):
        class SingleSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                if url.startswith("/"):
                    url = self.base_url + url
                if "/profile" in url:
                    return "<h1 class='name'>Byte Blaze</h1>"
                raise AssertionError(url)

        spec = {
            "url": {"source": "fixed", "fixed": "/profile"},
            "param_bindings": [],
            "access_keys": [],
            "fields": {"name": {"selector": "h1.name"}},
        }
        frame = fetch_candidates(
            table="profile",
            table_cfg={"endpoint_read": spec},
            columns=["name"],
            conditions=[],
            start_url_entries=[],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=SingleSession(),
            conn=make_conn(),
            sql="SELECT name FROM profile",
        )
        self.assertEqual(frame.to_dict("records"), [{"name": "Byte Blaze"}])

    def test_products_search_with_limit_and_sort(self):
        session = FakeSession()
        df = fetch_candidates(
            table="products",
            table_cfg=CONFIG["products"],
            columns=["name", "price"],
            conditions=[cond_semantic("name", "headphones")],
            start_url_entries=[],
            order_terms=[{"expression": "price", "direction": "ASC",
                          "raw": "price ASC"}],
            scan_limit=5,
            scan_offset=0,
            session=session,
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 4)
        self.assertEqual(df.iloc[0]["price"], 0.01)
        prices = list(df["price"])
        self.assertEqual(prices, sorted(prices))
        url = session.fetched[0]
        self.assertIn("q=headphones", url)
        # semantic residual + ORDER BY + LIMIT: sort is applied locally over
        # the q-narrowed candidate set, keeping the relevance fetch order
        self.assertIn("product_list_order", url)
        self.assertIn("product_list_limit=36", url)

    def test_orders_listing_natural_order(self):
        session = FakeSession()
        df = fetch_candidates(
            table="orders",
            table_cfg=CONFIG["orders"],
            columns=["order_number", "date", "grand_total", "status"],
            conditions=[cond_comparison("status", "=", "'Canceled'")],
            start_url_entries=[],
            order_terms=[{"expression": "date", "direction": "DESC",
                          "raw": "date DESC"}],
            scan_limit=1,
            scan_offset=0,
            session=session,
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 1)
        self.assertEqual(df.iloc[0]["order_number"], "000000170")
        self.assertEqual(df.iloc[0]["status"], "Canceled")

    def test_orders_asc_is_left_for_local_replay(self):
        df = fetch_candidates(
            table="orders",
            table_cfg=CONFIG["orders"],
            columns=["order_number"],
            conditions=[],
            start_url_entries=[],
            order_terms=[{"expression": "date", "direction": "ASC",
                          "raw": "date ASC"}],
            scan_limit=1,
            scan_offset=0,
            session=FakeSession(),
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 1)

    def test_order_detail_fanout(self):
        session = FakeSession()
        df = fetch_candidates(
            table="order_details",
            table_cfg=CONFIG["order_details"],
            columns=["order_number", "grand_total", "shipping_method"],
            conditions=[],
            start_url_entries=[
                ("http://shopping.invalid:7770/sales/order/view/order_id/170/", {})
            ],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=session,
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["grand_total"], 365.42)

    def test_review_fanout(self):
        session = FakeSession()
        df = fetch_candidates(
            table="product_review",
            table_cfg=CONFIG["product_review"],
            columns=["reviewer_name", "summary", "content", "rating"],
            conditions=[],
            start_url_entries=[("http://shopping.invalid:7770/x-white.html", {})],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=session,
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 3)
        self.assertTrue(
            any("review/product/post/id/" in u or "white.html" in u
                for u in session.fetched)
        )

    def test_unservable_condition_returns_none(self):
        df = fetch_candidates(
            table="products",
            table_cfg=CONFIG["products"],
            columns=["name"],
            conditions=[cond_comparison("bogus", "=", "'x'")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=None,
            scan_offset=0,
            session=FakeSession(),
            conn=make_conn(),
        )
        self.assertIsNone(df)

    def test_candidate_fetch_does_not_apply_semantic_filter(self):
        session = FakeSession()
        df = fetch_candidates(
            table="products",
            table_cfg=CONFIG["products"],
            columns=["name", "price"],
            conditions=[cond_semantic("name", "zzznomatch")],
            start_url_entries=[],
            order_terms=[],
            scan_limit=3,
            scan_offset=0,
            session=session,
            conn=make_conn(),
        )
        self.assertIsNotNone(df)
        self.assertEqual(len(df), 4)


# URL filter and numeric interval bindings


class UrlFilterBindingTest(unittest.TestCase):
    """url_filter bindings merge field filters into the base64 grid contract."""

    def test_binding_decodes_merges_and_reencodes_filter(self):
        class GridSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                return "<table><tbody><tr title='x'><td class='col-detail'>hello</td></tr></tbody></table>"

        baked = "from=01%2F01%2F2020&to=12%2F31%2F2029"
        import base64 as b64
        from urllib.parse import quote, unquote
        fixed = f"/grid/?filter={quote(b64.b64encode(baked.encode()).decode())}&limit=200"
        spec = {
            "url": {"source": "fixed", "fixed": fixed},
            "param_bindings": [
                {"match": "semantic_like(detail, $kw)",
                 "url_filter": {"param": "detail", "value": "$kw"},
                 "approximate": False},
            ],
            "access_keys": [],
            "row_selector": "tbody tr[title]",
            "fields": {"detail": {"selector": ".col-detail"}},
        }
        session = GridSession()
        df = fetch_candidates(
            table="g", table_cfg={"endpoint_read": spec}, columns=["detail"],
            conditions=[cond_semantic("detail", "disappointed")],
            start_url_entries=[], order_terms=[], scan_limit=None, scan_offset=0,
            session=session, conn=make_conn(),
            sql="SELECT detail FROM g WHERE semantic_like(detail, 'disappointed')",
        )
        self.assertEqual(len(df), 1)
        url = session.fetched[0]
        m = re.search(r"filter=([^&]*)", url)
        self.assertIsNotNone(m)
        inner = b64.b64decode(unquote(m.group(1))).decode()
        self.assertIn("detail=disappointed", inner)
        self.assertIn("from=01%2F01%2F2020", inner)

    def test_binding_creates_filter_when_absent(self):
        class GridSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                return "<table><tbody><tr title='x'><td class='col-detail'>n</td></tr></tbody></table>"

        spec = {
            "url": {"source": "fixed", "fixed": "/grid/?filter="},
            "param_bindings": [
                {"match": "semantic_like(detail, $kw)",
                 "url_filter": {"param": "detail", "value": "$kw"},
                 "approximate": False},
            ],
            "access_keys": [],
            "row_selector": "tbody tr[title]",
            "fields": {"detail": {"selector": ".col-detail"}},
        }
        session = GridSession()
        df = fetch_candidates(
            table="g", table_cfg={"endpoint_read": spec}, columns=["detail"],
            conditions=[cond_semantic("detail", "hello world")],
            start_url_entries=[], order_terms=[], scan_limit=None, scan_offset=0,
            session=session, conn=make_conn(),
            sql="SELECT detail FROM g WHERE semantic_like(detail, 'hello world')",
        )
        self.assertIsNotNone(df)
        import base64 as b64
        from urllib.parse import unquote
        url = session.fetched[0]
        inner = b64.b64decode(unquote(re.search(r"filter=([^&]*)", url).group(1))).decode()
        self.assertEqual(inner, "detail=hello%20world")


# Multi-value navigation key resolution


class KeyResolutionInListTest(unittest.TestCase):
    """key_resolution handles both key = 'v' and key IN ('a', 'b')."""

    def _serve_with(self, condition, expected_paths):
        class KeyedSession(FakeSession):
            def get(self, url):
                self.fetched.append(url)
                return "<article class='comment'><span class='comment__body'>x</span></article>"

        spec = {
            "url": {"source": "access_key", "key": "author"},
            "key_resolution": {"author": {"template": "/user/{value}/comments"}},
            "access_keys": ["author"],
            "param_bindings": [],
            "row_selector": "article.comment",
            "fields": {"body": {"selector": ".comment__body"}},
        }
        session = KeyedSession()
        df = fetch_candidates(
            table="user_comments", table_cfg={"endpoint_read": spec},
            columns=["author", "body"], conditions=[condition],
            start_url_entries=[], order_terms=[], scan_limit=None, scan_offset=0,
            session=session, conn=make_conn(),
            sql="SELECT author, body FROM user_comments",
        )
        self.assertIsNotNone(df)
        self.assertEqual(len(df), len(expected_paths))
        for path in expected_paths:
            self.assertIn(path, session.fetched)

    base_url_placeholder = "http://shopping.invalid:7770"

    def test_equality_resolution(self):
        self._serve_with(
            cond_comparison("author", "=", "'alice'"), ["/user/alice/comments"]
        )

    def test_in_list_resolution(self):
        self._serve_with(
            {"type": "in_list", "column": "author", "values": ["alice", "bob"]},
            ["/user/alice/comments", "/user/bob/comments"],
        )


if __name__ == "__main__":
    unittest.main()
