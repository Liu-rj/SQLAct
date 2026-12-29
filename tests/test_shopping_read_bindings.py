"""Reads of the Shopping tables, over short pages in the site's markup."""

from copy import deepcopy
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import duckdb
import pytest
import requests
import sqlglot

from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession, parse_rows
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from runner_utils.llm_config import LLMConfig


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_exploration_config("table_specs/shopping_config.json")
CART_HTML = (ROOT / "tests/fixtures/shopping/cart.html").read_text()
PRODUCT_HTML = '''<ol class="products list items product-items">
<li class="product product-item"><a class="product-item-link" href="/switch-case.html">Switch game card case</a><span data-price-amount="12.99"></span></li>
<li class="product product-item"><a class="product-item-link" href="/switch-console.html">Switch console</a><span data-price-amount="299"></span></li>
</ol>'''


def run_http_read(table, sql, html, monkeypatch, config=None, semantic=None):
    cfg = deepcopy(config or CONFIG)
    catalog, conn = Catalog(cfg), duckdb.connect()
    if semantic:
        conn.create_function("semantic_like", semantic, ["VARCHAR", "VARCHAR"], "BOOLEAN")
    plan = plan_read(table, sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    context = ExecutionContext(read_only=True)
    session = EndpointSession(cfg["base_url"], None)
    requests_seen = []

    class HTTP:
        def request(self, method, url, **kwargs):
            assert method == "GET"
            requests_seen.append(url)
            response = requests.Response()
            response.status_code, response.url = 200, url
            response._content = html.encode()
            return response

    session.http = HTTP()
    actor = EndpointReader(context)

    actor.trust_empty = True      # a page without rows is an empty result, as the agent would accept it
    outcome = actor.execute_read(plan, catalog, conn, session)
    assert outcome.status == "complete"
    data = replay_read(conn, plan, outcome.relation).data.to_pylist()
    conn.close()
    return data, requests_seen


def test_cart_binding_extracts_actual_quantity_unit_price_and_line_total(monkeypatch):
    rows, urls = run_http_read("shopping_cart", "SELECT product_name,quantity,unit_price,total_price FROM shopping_cart", CART_HTML, monkeypatch)
    assert len(urls) == len(rows) == 1
    assert urlsplit(urls[0]).path == "/checkout/cart/"
    assert rows[0]["quantity"] == 3
    assert rows[0]["unit_price"] == 9.99
    assert rows[0]["total_price"] == 29.97
    assert "EYZUTAK" in rows[0]["product_name"]


def test_cart_total_replays_locally_and_empty_cart_is_an_empty_relation(monkeypatch):
    rows, _ = run_http_read("shopping_cart", "SELECT SUM(total_price) AS amount FROM shopping_cart", CART_HTML, monkeypatch)
    assert rows == [{"amount": 29.97}]
    empty = '<div class="cart-empty"><p>You have no items in your shopping cart.</p></div>'
    rows, urls = run_http_read("shopping_cart", "SELECT COUNT(*) AS items FROM shopping_cart", empty, monkeypatch)
    assert rows == [{"items": 0}] and len(urls) == 1


def test_search_category_is_sql_null_and_never_an_invented_membership(monkeypatch):
    rows, _ = run_http_read("products", "SELECT name,category FROM products WHERE name ILIKE '%Switch%'", PRODUCT_HTML, monkeypatch)
    assert len(rows) == 2 and all(row["category"] is None for row in rows)


def test_exact_category_context_still_populates_the_category_column(monkeypatch):
    monkeypatch.setattr(EndpointSession, "category_url", lambda self, name: CONFIG["base_url"] + "/video-game.html")
    rows, urls = run_http_read("products", "SELECT name,category FROM products WHERE category='Video Game'", PRODUCT_HTML, monkeypatch)
    assert len(rows) == 2 and all(row["category"] == "Video Game" for row in rows)
    assert urlsplit(urls[0]).path == "/video-game.html"


def test_literal_anchor_and_semantic_hint_form_one_ranked_search(monkeypatch):
    rows, urls = run_http_read("products", "SELECT name FROM products WHERE name ILIKE '%Switch%' AND semantic_like(name,'game card storage')", PRODUCT_HTML, monkeypatch,
                              semantic=lambda name, keyword: 'card case' in name.lower())
    assert parse_qs(urlsplit(urls[0]).query)["q"] == ["Switch game card storage"]
    # Narrower acquisition hints must not remove residual semantic evaluation.
    assert rows == [{"name": "Switch game card case"}]


def test_bindings_without_declared_priority_keep_existing_query_combination(monkeypatch):
    cfg = deepcopy(CONFIG)
    for binding in cfg["tables"]["products"]["endpoint_read"]["param_bindings"]:
        binding.pop("priority", None)
    _, urls = run_http_read("products", "SELECT name FROM products WHERE name ILIKE '%Switch%' AND semantic_like(name,'game card storage')", PRODUCT_HTML, monkeypatch, config=cfg,
                            semantic=lambda name, keyword: True)
    assert parse_qs(urlsplit(urls[0]).query)["q"] == ["Switch game card storage"]


def test_null_constant_preserves_missing_context_and_shared_catalog_matches():
    spec = deepcopy(CONFIG["tables"]["products"]["endpoint_read"])
    spec["_required_fields"] = ["name", "category"]
    assert all(row["category"] is None for row in parse_rows(PRODUCT_HTML, spec))
    merged = load_exploration_config("table_specs/webarena_config.json")
    for table in ("products", "shopping_cart"):
        assert merged["tables"][table] == CONFIG["tables"][table]


def test_purchased_item_resolves_to_catalog_product_by_sku_search(monkeypatch):
    html = '''<ol class="products list items product-items">
<li class="product product-item"><a class="product-item-link" href="/speaker.html">wangliwer Mini Wireless Bluetooth Speaker</a>
<span data-price-amount="56.35"></span><form data-role="tocart-form" data-product-sku="B09P7BFL4H"></form></li>
</ol>'''
    rows, requests_seen = run_http_read(
        "products",
        "SELECT review_page_url, SKU FROM products WHERE SKU = 'B09P7BFL4H'",
        html,
        monkeypatch,
    )
    assert parse_qs(urlsplit(requests_seen[0]).query)["q"] == ["B09P7BFL4H"]
    assert rows == [
        {"review_page_url": "http://shopping.invalid:7770/speaker.html", "SKU": "B09P7BFL4H"}
    ]


def read_without_model(table, sql, page, monkeypatch, satisfy=None, config=None):
    """A read the bindings must finish alone: the endpoint model loop may not run."""
    catalog, conn = Catalog(deepcopy(config or CONFIG)), duckdb.connect()
    if satisfy:
        conn.create_function("satisfy", satisfy, ["VARCHAR", "VARCHAR"], "BOOLEAN")
        conn.create_function("semantic_like", satisfy, ["VARCHAR", "VARCHAR"], "BOOLEAN")
    plan = plan_read(table, sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    session = EndpointSession(CONFIG["base_url"], None)
    seen = []

    class HTTP:
        def request(self, method, url, **kwargs):
            seen.append(url)
            response = requests.Response()
            response.status_code, response.url = 200, url
            response._content = page(url).encode()
            return response

    session.http = HTTP()
    outcome = EndpointReader(ExecutionContext(read_only=True)).execute_read(plan, catalog, conn, session)
    assert outcome.status == "complete"
    rows = replay_read(conn, plan, outcome.relation).data.to_pylist()
    conn.close()
    return rows, seen, outcome


def search_terms(url):
    return parse_qs(urlsplit(url).query).get("q")


def test_a_satisfy_only_product_read_searches_with_the_constraint_text(monkeypatch):
    constraint = "a game card case for Nintendo Switch"
    rows, seen, _ = read_without_model(
        "products", f"SELECT name FROM products WHERE satisfy(name, '{constraint}') LIMIT 1",
        lambda url: PRODUCT_HTML, monkeypatch, satisfy=lambda text, _c: "case" in text)
    assert search_terms(seen[0]) == [constraint] and rows == [{"name": "Switch game card case"}]


def test_a_semantic_search_hint_takes_precedence_over_the_satisfy_fallback(monkeypatch):
    _, seen, _ = read_without_model(
        "products", "SELECT name FROM products WHERE semantic_like(name, 'switch case') "
                    "AND satisfy(name, 'holds at least 40 cards') LIMIT 1",
        lambda url: PRODUCT_HTML, monkeypatch, satisfy=lambda text, _c: "case" in text)
    assert search_terms(seen[0]) == ["switch case"]


def test_a_pattern_with_inner_wildcards_searches_its_words(monkeypatch):
    rows, seen, _ = read_without_model(
        "products", "SELECT name FROM products WHERE name ILIKE '%switch%case%'", lambda url: PRODUCT_HTML, monkeypatch)
    assert search_terms(seen[0]) == ["switch case"] and rows == [{"name": "Switch game card case"}]


def test_an_empty_review_listing_is_confirmed_by_its_blank_body(monkeypatch):
    product = f"{CONFIG['base_url']}/switch-case.html"
    page = lambda url: "" if "/review/product/listAjax/" in url else '<a href="/review/product/post/id/42/">Add review</a>'
    rows, seen, outcome = read_without_model(
        "product_review", f"SELECT rating FROM product_review WHERE review_page_url = '{product}'", page, monkeypatch)
    assert rows == [] and any("/review/product/listAjax/id/42/" in url for url in seen)
    assert [e["completion"] for e in outcome.evidence] == ["declared_empty"]


def test_a_search_without_results_is_confirmed_by_its_message(monkeypatch):
    page = lambda url: '<div class="message notice"><div>Your search returned no results.</div></div>'
    rows, _, outcome = read_without_model(
        "products", "SELECT name FROM products WHERE name ILIKE '%zzqx%'", page, monkeypatch)
    assert rows == [] and [e["completion"] for e in outcome.evidence] == ["declared_empty"]


def test_cart_options_are_read_and_null_for_items_without_them(monkeypatch):
    import re

    rows, _ = run_http_read("shopping_cart", "SELECT product_name, options FROM shopping_cart", CART_HTML, monkeypatch)
    assert rows[0]["options"]
    # A checkout reads every cart column; an item without options must not fail the read.
    plain = re.sub(r'<dl class="item-options">.*?</dl>', "", CART_HTML, flags=re.S)
    rows, _ = run_http_read("shopping_cart", "SELECT * FROM shopping_cart", plain, monkeypatch)
    assert rows[0]["options"] is None and rows[0]["quantity"] == 3


def test_a_column_written_in_another_case_reads_the_declared_column(monkeypatch):
    html = '''<ol class="products list items product-items">
<li class="product product-item"><a class="product-item-link" href="/speaker.html">Mini Speaker</a>
<span data-price-amount="56.35"></span><form data-role="tocart-form" data-product-sku="B09P7BFL4H"></form></li>
</ol>'''
    rows, _ = run_http_read(
        "products", "SELECT p.page_url, p.sku FROM products AS p WHERE p.SKU = 'B09P7BFL4H'", html, monkeypatch
    )
    assert rows == [{"page_url": "http://shopping.invalid:7770/speaker.html", "SKU": "B09P7BFL4H"}]


def test_a_binding_value_may_compute_with_a_subquery_but_not_with_the_current_row():
    from sqlact.sql.contracts import UnsupportedRead
    from sqlact.sql.read_planner import _value

    conn = duckdb.connect()
    conn.execute("CREATE TABLE orig AS SELECT 100.0 AS price")
    assert _value(sqlglot.parse_one("0.9 * (SELECT price FROM orig)", read="duckdb"), conn) == 90
    with pytest.raises(UnsupportedRead, match="depends on the current row"):
        _value(sqlglot.parse_one("0.9 * price", read="duckdb"), conn)


def test_detail_text_drops_invisible_formatting_marks():
    from sqlact.sql.endpoint_executor import parse_single

    html = ('<h1 class="page-title"><span>Duracell CR2</span></h1><div class="product attribute description">'
            '<table><tr><th>Date First Available ‏ : ‎</th><td>May 23, 2006</td></tr></table></div>')
    row = parse_single(html, CONFIG["tables"]["product_details"]["endpoint_read"])
    assert "‏" not in row["description"] and "‎" not in row["description"]
    assert "Date First Available" in row["description"] and "May 23, 2006" in row["description"]


def test_product_details_reads_the_attribute_table_as_label_value_pairs():
    from sqlact.sql.endpoint_executor import parse_single

    html = ('<h1 class="page-title"><span>Duracell CR2</span></h1><div class="product attribute description">'
            '<table id="productDetails_detailBullets_sections1"><tbody>'
            '<tr><th> Item Weight\n </th><td> 0.32 ounces </td></tr>'
            '<tr><th>Date First Available\n                    ‏: ‎\n</th><td>\n May 23, 2006 </td></tr>'
            '<tr><th> Manufacturer </th><td> Duracell </td></tr></tbody></table></div>')
    row = parse_single(html, CONFIG["tables"]["product_details"]["endpoint_read"])
    assert row["details"] == "Item Weight: 0.32 ounces; Date First Available: May 23, 2006; Manufacturer: Duracell"
    assert parse_single('<h1 class="page-title"><span>X</span></h1>',
                        CONFIG["tables"]["product_details"]["endpoint_read"])["details"] is None


def test_a_category_page_read_sends_no_search_query_and_filters_names_locally(monkeypatch):
    # Category pages ignore q, so a relevance scan over one would stop on dry pages of
    # unrelated products; the listing is read in its own order instead.
    monkeypatch.setattr(EndpointSession, "category_url", lambda self, name: CONFIG["base_url"] + "/video-game.html")
    rows, urls = run_http_read(
        "products", "SELECT name FROM products WHERE category='Video Game' AND name ILIKE '%case%'", PRODUCT_HTML, monkeypatch
    )
    assert urlsplit(urls[0]).path == "/video-game.html"
    assert "q" not in parse_qs(urlsplit(urls[0]).query)
    assert rows == [{"name": "Switch game card case"}]


def test_listing_products_reads_exactly_the_given_listing_page(monkeypatch):
    listing = CONFIG["base_url"] + "/grocery/snack-gifts.html?p=2&product_list_limit=5&product_list_mode=list"
    rows, seen, _ = read_without_model(
        "listing_products",
        f"SELECT name, price FROM listing_products WHERE listing_url = '{listing}' ORDER BY price",
        lambda url: PRODUCT_HTML,
        monkeypatch,
    )
    assert seen == [listing]
    assert rows == [{"name": "Switch game card case", "price": 12.99}, {"name": "Switch console", "price": 299.0}]


def test_category_sizes_reads_the_listing_total_from_the_toolbar():
    from sqlact.sql.endpoint_executor import parse_single

    spec = CONFIG["tables"]["category_sizes"]["endpoint_read"]
    many = ('<p class="toolbar-amount" id="toolbar-amount">Items <span class="toolbar-number">1</span>-'
            '<span class="toolbar-number">12</span> of <span class="toolbar-number">17241</span></p>')
    few = '<p class="toolbar-amount" id="toolbar-amount"><span class="toolbar-number">5</span> Items</p>'
    assert parse_single(many, spec)["product_count"] == 17241
    assert parse_single(few, spec)["product_count"] == 5
    assert parse_single("<div class='message info empty'>No products</div>", spec)["product_count"] is None


def _review(review_id, title, author, stars, text):
    # One review as the listing shows it; its rating element's id carries the review id.
    return (f'<li class="item review-item"><div class="review-title">{title}</div>'
            f'<div class="rating-result" id="review_{review_id}_vote_{review_id + 900}" title="{stars * 20}%"></div>'
            f'<div class="review-content">{text}</div><strong itemprop="author">{author}</strong></li>')


def test_reviews_of_several_products_are_read_together(monkeypatch):
    # Each product's review listing is its own source; the row identity lets their rows be merged (two
    # identical reviews on different products stay two rows).
    products = {f"{CONFIG['base_url']}/vr-headset.html": 7, f"{CONFIG['base_url']}/vr-case.html": 8}

    def page(url):
        if "/review/product/listAjax/id/7/" in url:
            return _review(11, "Broke fast", "Ann", 1, "Stopped working.") + _review(12, "Great", "Bo", 5, "Love it.")
        if "/review/product/listAjax/id/8/" in url:
            return _review(13, "Broke fast", "Ann", 1, "Stopped working.")
        return f'<a href="/review/product/post/id/{products[url.split("?")[0]]}/">Add review</a>'

    urls = ", ".join(f"'{url}'" for url in products)
    rows, _seen, _outcome = read_without_model(
        "product_review", f"SELECT review_page_url, summary FROM product_review WHERE review_page_url IN ({urls}) "
        "AND rating <= 2 ORDER BY review_page_url", page, monkeypatch)
    assert rows == [{"review_page_url": url, "summary": "Broke fast"} for url in sorted(products)]


def test_a_review_the_site_lists_twice_counts_twice(monkeypatch):
    # The site lists some reviews twice under different review ids, and its own review counter counts both.
    url = f"{CONFIG['base_url']}/denture-case.html"

    def page(requested):
        if "/review/product/listAjax/id/7/" in requested:
            return (_review(21002, "Great combination", "Kim", 5, "Works well.") + _review(987, "Great combination", "Kim",
                    5, "Works well.") + _review(21003, "It's okay", "Lee", 2, "Fine."))
        return '<a href="/review/product/post/id/7/">Add review</a>'

    rows, _seen, _outcome = read_without_model(
        "product_review", f"SELECT rating, COUNT(*) AS n FROM product_review WHERE review_page_url = '{url}' "
        "GROUP BY rating ORDER BY rating", page, monkeypatch)
    assert rows == [{"rating": 2, "n": 1}, {"rating": 5, "n": 2}]


def test_an_excluded_word_is_never_sent_as_a_search_word(monkeypatch):
    # sqlglot parses 'name NOT ILIKE ...' as ILike(negate=True); the exclusion is replayed locally.
    rows, seen, _ = read_without_model(
        "products", "SELECT name FROM products WHERE name ILIKE '%switch%' AND name NOT ILIKE '%console%'",
        lambda url: PRODUCT_HTML, monkeypatch)
    assert search_terms(seen[0]) == ["switch"] and rows == [{"name": "Switch game card case"}]


def test_a_title_prefix_searches_its_word(monkeypatch):
    # A starts-with pattern narrows a contains pattern: the search takes its word, the replay keeps the prefix.
    rows, seen, _ = read_without_model(
        "products", "SELECT name FROM products WHERE name ILIKE 'switch%' AND satisfy(name, 'a case')",
        lambda url: PRODUCT_HTML, monkeypatch, satisfy=lambda text, _c: "case" in text)
    assert search_terms(seen[0])[0].startswith("switch") and rows == [{"name": "Switch game card case"}]


def category_sources(sql, monkeypatch):
    from sqlact.sql.read_acquisition import prepare_sources

    monkeypatch.setattr(EndpointSession, "category_url", lambda self, name: CONFIG["base_url"] + "/shoes.html")
    catalog, conn = Catalog(deepcopy(CONFIG)), duckdb.connect()
    conn.create_function("semantic_like", lambda text, keyword: True, ["VARCHAR", "VARCHAR"], "BOOLEAN")
    plan = plan_read("products", sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    return prepare_sources(plan, catalog, EndpointSession(CONFIG["base_url"], None))


def test_identical_category_reads_are_prepared_once(monkeypatch):
    # SKU IN (...) and category IN (...) expand into one branch per pair. A category page cannot carry a SKU, so
    # the pairs of one category prepare the same request; one copy of each is kept.
    sources = category_sources(
        "SELECT SKU FROM products WHERE SKU IN ('A1', 'B2', 'C3') AND category IN ('Shoes', 'Boots')", monkeypatch)
    assert sorted(s.context_values.get("category") for s in sources) == ["Boots", "Shoes"]
    assert [s.id for s in sources] == [0, 1]


def test_a_category_read_proves_no_limit_prefix_before_its_name_filter_ran(monkeypatch):
    # The category listing ignores the search query, so the name filter is only replayed:
    # page 1's cheapest row is no answer until the filter has passed it.
    for name_filter in ("name ILIKE '%6.5%'", "semantic_like(name, 'size 6.5')"):
        sources = category_sources(
            f"SELECT name, price FROM products WHERE category = 'Shoes' AND {name_filter} ORDER BY price LIMIT 1", monkeypatch)
        assert len(sources) == 1 and sources[0].safe_prefix is None
        assert sources[0].ordered and sources[0].ordered["needed"] == 1
    plain = category_sources("SELECT name, price FROM products WHERE category = 'Shoes' ORDER BY price LIMIT 1", monkeypatch)
    assert plain[0].safe_prefix == 1


def test_a_tie_breaker_keeps_the_site_sort_on_the_leading_key(monkeypatch):
    from sqlact.sql.endpoint_executor import _endpoint_order_params, ordered_landing_url

    sources = category_sources("SELECT name, price FROM products WHERE category = 'Shoes' ORDER BY price DESC, name", monkeypatch)
    query = parse_qs(urlsplit(sources[0].landing_url).query)
    assert query["product_list_order"] == ["price"] and query["product_list_dir"] == ["desc"]
    spec = CONFIG["tables"]["products"]["endpoint_read"]
    terms = [{"expression": "price", "direction": "DESC"}, {"expression": "name", "direction": "ASC"}]
    landing = parse_qs(urlsplit(ordered_landing_url(CONFIG["base_url"] + "/shoes.html", spec, terms)).query)
    assert landing["product_list_order"] == ["price"] and landing["product_list_dir"] == ["desc"]
    # The site sort cannot prove the tie order, so it never proves a LIMIT prefix alone.
    assert _endpoint_order_params(spec, terms) == ({"product_list_order": "price", "product_list_dir": "desc"}, False)


def test_a_column_kept_under_its_own_name_still_allows_page_checks():
    from types import SimpleNamespace

    from sqlact.sql.read_acquisition import _page_checkable

    def checkable(sql):
        return _page_checkable(SimpleNamespace(ast=sqlglot.parse_one(sql, read="duckdb")))

    assert checkable("SELECT p.name AS name, p.price AS price FROM products AS p WHERE p.name IN (SELECT name FROM wanted)")
    assert checkable("SELECT name AS title FROM products WHERE EXISTS (SELECT 1 FROM wanted WHERE wanted.title = 'x')")
    # A WHERE that uses a computed SELECT alias is replayed only in full.
    assert not checkable("SELECT price * 2 AS doubled FROM products WHERE doubled > 10")


def test_a_review_posted_without_stars_is_read_with_null_rating_and_id(monkeypatch):
    # The site renders such a review with no rating block and no review id anywhere in it.
    cfg = deepcopy(CONFIG)
    fields = cfg["tables"]["product_review"]["endpoint_read"]["fields"]
    fields["rating"]["missing_is_null"] = fields["review_id"]["missing_is_null"] = True
    url = f"{CONFIG['base_url']}/crates.html"
    unrated = ('<li class="item review-item"><div class="review-title">Nice</div>'
               '<div class="review-content">Sturdy.</div><strong itemprop="author">Ann</strong></li>')

    def page(requested):
        if "/review/product/listAjax/id/7/" in requested:
            # Listed twice, like the site's duplicate reviews: both count.
            return _review(31, "Good", "Bo", 4, "Works.") + unrated + unrated
        return '<a href="/review/product/post/id/7/">Add review</a>'

    rows, _seen, _outcome = read_without_model(
        "product_review", f"SELECT reviewer_name, rating, review_id FROM product_review WHERE review_page_url = '{url}' "
        "ORDER BY reviewer_name", page, monkeypatch, config=cfg)
    assert rows == [{"reviewer_name": "Ann", "rating": None, "review_id": None}] * 2 + [
        {"reviewer_name": "Bo", "rating": 4, "review_id": 31}]
