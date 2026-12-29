"""Codex with a table spec as Python functions: what is generated, and how the functions read and write a website."""

import inspect
import json
import re
import sys
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from baselines.agent import load_config
from baselines.codex_functions import client
from baselines.codex_functions.actions import generate_actions
from baselines.codex_functions.agent import ALL_SITES, Agent
from baselines.codex_functions.generator import function_name, generate, load_catalog
from baselines.codex_functions.service import Service
from runner_utils.site_config import find_site
from sqlact.sql.catalog import Catalog
from sqlact.sql.contracts import ExecutionContext, IncompleteRead
from sqlact.sql.udf import SemanticError
from tests.test_shopping_write_scripts import BASE, FakeMagento, FakePage

SQL_WORDS = r"\b(pandas|dataframes?|tables?|duckdb|sql|columns?|schema|primary key|foreign key|join)\b"


def module(source, service):
    """The generated functions, connected to the service without a socket."""
    namespace = {}
    exec(source, namespace)
    namespace["_call"] = lambda op, **values: service.dispatch({"op": op, **values})
    return SimpleNamespace(**namespace)


# ----- what the agent gets

@pytest.mark.parametrize("site", ALL_SITES)
def test_every_table_becomes_a_function(site):
    catalog = load_catalog(find_site(site))
    source, guide, index = generate(catalog, site)
    namespace = {}
    exec(source, namespace)
    for name, table in catalog.tables.items():
        if "endpoint_read" in table:
            function = function_name(name, table)
            assert f"## {function}(" in guide and f"{function}(" in index
            assert set(table["entry_keys"]) <= set(inspect.signature(namespace[function]).parameters)


def test_the_functions_follow_the_spec():
    def render(table, parameter):
        return generate(Catalog({"base_url": "https://example.test", "tables": {table: {
            "entry_keys": [], "logical": {"description": "Public library."}, "columns": ["title"],
            "endpoint_read": {"row_selector": ".book", "param_bindings": [{"param": parameter}]}}}}), "library")
    source, guide, index = render("books", "author")
    assert "list_books(author)" in index and "author:" in guide and "- title" in guide
    library = module(source, SimpleNamespace(dispatch=lambda request: request))
    assert library.list_books(author="Le Guin") == {
        "op": "read", "resource": "books", "args": {"author": "Le Guin", "fields": None}}
    source, _, index = render("magazines", "publisher")
    assert "list_magazines(publisher)" in index and "list_books" not in source


@pytest.mark.parametrize("sites, task_id, files", [
    (["shopping"], 21, ["SITE_API.md", "shopping.py", "task.json"]),
    (["shopping"], 431, ["SITE_API.md", "shopping.py", "shopping_actions.py", "task.json"]),
    (["wikipedia"], 1, ["SITE_API.md", "task.json", "wikipedia.py"]),
    (["gitlab", "reddit"], 1, sorted(["SITE_API.md", "task.json", *(f"{site}.py" for site in ALL_SITES),
                                      *(f"{site}_actions.py" for site in ALL_SITES[:4])]))])
def test_the_files_and_the_prompt_of_a_task(tmp_path, monkeypatch, sites, task_id, files):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    agent = Agent(load_config("codex_functions"), api_key=True)
    browser = SimpleNamespace(endpoint="ws://127.0.0.1:9222/x", initial_target_id="TARGET")
    task = {"sites": sites, "task_id": task_id, "intent": "Example intent", "start_url": "http://site.test/"}
    prompt = agent.prompt(SimpleNamespace(work=tmp_path), task, browser, 1200)
    assert sorted(path.name for path in tmp_path.iterdir()) == files
    assert "Example intent" in prompt
    for file in files:
        if file.endswith(".py"):
            assert f"import {file[:-3]}\n" in prompt, file
    assert not re.search(SQL_WORDS, (tmp_path / f"{sites[0]}.py").read_text(), re.I)


# ----- reading

@pytest.fixture
def service(monkeypatch):
    """The service for Shopping, whose pages are service.html(url, params)."""
    service = Service({"shopping": load_catalog(find_site("shopping"))}, ExecutionContext(read_only=True), None, None)
    service.calls = []

    def request(method, url, **options):
        assert method == "GET"
        service.calls.append((url, options["params"]))
        response = requests.Response()
        response.status_code, response.url = 200, url
        response._content = service.html(url, options["params"]).encode()
        return response

    monkeypatch.setattr(service.sessions[0].http, "request", request)
    yield service
    service.close()


def listing(url, params):
    """A category with three pages of five products. Every second one has more than four stars."""
    if urlsplit(url).path == "/":
        return '<div class="navigation"><ul><li class="level0"><a href="/e.html">Electronics</a></li></ul></div>'
    page = int(parse_qs(urlsplit(url).query)["p"][0])
    first = (page - 1) * 5 + 1
    return "".join(f'<li class="product product-item"><a class="product-item-link" href="/{i}.html">Item {i}</a>'
                   f'<span data-price-amount="{i}"></span><span class="rating-result" '
                   f'title="{90 if i % 2 == 0 else 20}%"></span></li>'
                   for i in range(first, first + 5)) + ('<a class="action next">Next</a>' if page < 3 else "")


def test_a_listing_is_read_page_by_page(service):
    service.html = listing
    shop = module(generate(load_catalog(find_site("shopping")), "shopping")[0], service)
    assert shop.list_categories()[0]["name"] == "Electronics"
    service.calls.clear()
    pages = shop.list_products(category="Electronics", order_by="price", direction="asc", price_max=55,
                               fields=["price", "stars"])
    page = next(pages)
    assert [item["price"] for item in page["items"]] == [1, 2, 3, 4, 5] and set(page["items"][0]) == {"price", "stars"}
    assert json.loads(json.dumps(page, allow_nan=False)) == page
    fetched = [url for url, _ in service.calls if "/e.html" in url]
    assert len(fetched) == 1        # no page is fetched before the agent asks for it
    query = parse_qs(urlsplit(fetched[0]).query)
    assert query["price"] == ["0-55.01"] and query["product_list_order"] == ["price"]
    assert len(list(pages)) == 2


def test_only_the_website_s_own_controls(service):
    reader = service.readers["products"]
    for args in ({"search": "a", "price_max": 10}, {"limit": 3}, {"category": "a", "search": "a"},
                 {"search": "a", "order_by": "stars"}, {"search": "a", "page_size": 99}):
        with pytest.raises(ValueError):
            list(reader.read("products", args))
    with pytest.raises(ValueError):
        list(service.readers["order_product"].read("order_product", {"order_product_page_url": "https://example.org/x"}))
    assert not service.calls


def test_equal_lines_of_an_order_are_kept(service):
    line = '<tr><td class="col sku">ABC</td><td class="col qty">2</td></tr>'
    service.html = lambda *_: f'<table id="my-orders-table"><tbody>{line * 2}</tbody></table>'
    args = {"order_product_page_url": ["/orders/1", "/orders/1"], "fields": ["SKU", "quantity"]}
    assert service.dispatch({"op": "read", "resource": "order_product", "args": args}) == [{"SKU": "ABC", "quantity": 2}] * 2
    assert len(service.calls) == 1


def test_no_result_is_not_a_page_that_cannot_be_read(service):
    reader = service.readers["products"]
    service.html = lambda *_: '<div class="message notice">Nothing</div>'
    assert next(reader.read("products", {"search": "missing"}))[0] == []
    service.html = lambda *_: "<h1>broken listing</h1>"
    with pytest.raises(IncompleteRead):
        list(reader.read("products", {"search": "other"}))


def test_semantic_functions(service):
    calls = []

    def judge(function, pairs):
        calls.append((function, pairs))
        return [True] * len(pairs)
    service.semantic = SimpleNamespace(judge_many=judge)
    assert service.dispatch({"op": "semantic_like", "contents": ["green apple", "pear"], "text": "fruit"}) == [True, True]
    assert calls == [("semantic_like", [("green apple", "fruit"), ("pear", "fruit")])]
    with pytest.raises(ValueError):
        service.dispatch({"op": "satisfy", "contents": "not a list", "text": "fruit"})


# ----- writing

@pytest.fixture
def store(monkeypatch):
    """(The functions that change Shopping, a small fake of the website, the service.)"""
    catalog = load_catalog(find_site("shopping"))
    source, index = generate_actions(catalog, "shopping")
    assert not re.search(SQL_WORDS, source + index, re.I)
    service = Service({"shopping": catalog}, ExecutionContext(), SimpleNamespace(page=FakePage()), None)
    website = FakeMagento()
    service.sessions[0].http.cookies = website.cookies
    monkeypatch.setattr(service.sessions[0].http, "request", website.request)
    monkeypatch.setitem(sys.modules, "shopping", client)        # the module of the reading functions
    yield module(source, service), website, service
    service.close()


def test_an_item_that_an_earlier_call_sent_is_not_sent_again(store):
    shop, website, service = store
    item = {"page_url": BASE + "/tide.html", "quantity": 1}
    assert [receipt["status"] for receipt in shop.add_to_cart([item, item])] == ["confirmed", "confirmed"]
    assert website.cart[item["page_url"]] == 2
    result = shop.add_to_cart([item, {**item, "quantity": 2}])
    assert [receipt["reused"] for receipt in result] == [True, False] and website.cart[item["page_url"]] == 4
    assert service.summary()["write_receipts"] == {"confirmed": 3}


def test_one_order_for_several_items(store):
    shop, website, _ = store
    items = [{"page_url": BASE + name, "quantity": 1} for name in ("/a.html", "/b.html")]
    assert shop.place_order([]) == [] and not website.calls
    assert [receipt["returned_values"]["order_id"] for receipt in shop.place_order(items)] == [201, 201]
    assert all(receipt["reused"] for receipt in shop.place_order(items)) and website.orders == [201]


def test_a_write_with_an_unknown_outcome_is_not_repeated(store):
    shop, website, _ = store
    website.broken_cart = True
    assert shop.add_to_cart(page_url=BASE + "/tide.html")[0]["status"] == "unknown"
    sent = len(website.calls)
    assert shop.add_to_cart(page_url=BASE + "/tide.html")[0]["reused"] and len(website.calls) == sent


def test_a_draft_stays_in_the_browser(store):
    shop, website, service = store
    assert shop.draft_contact_message(comment="A draft")[0]["status"] == "confirmed"
    assert service.env.page.fields["#contact-form #comment"] == "A draft" and not website.calls


def test_the_functions_reach_only_their_website(store):
    shop, website, service = store
    for bad in ({"page_url": "https://other.test/"}, {"quantity": 0}, {"script": "custom"}):
        with pytest.raises(ValueError):
            shop.add_to_cart([{"page_url": BASE + "/tide.html"}, bad])
    with pytest.raises(KeyError):
        service.dispatch({"op": "write", "action": "unregistered", "items": [{}]})
    assert not website.calls
    transport = service.sessions[0].http.get_adapter(BASE)
    with pytest.raises(ValueError):         # a change outside of a write
        transport.send(requests.Request("POST", BASE).prepare())
    transport.writing = True
    with pytest.raises(ValueError):
        transport.send(requests.Request("POST", "https://other.test/").prepare())
    service.context.read_only = True
    with pytest.raises(ValueError):
        shop.subscribe_to_newsletter()


def test_a_used_up_semantic_account_stops_the_run(service):
    from run_baseline import account_error

    record = {"execution_status": "completed", "agent": {"functions": {"semantic_errors": []}}}
    assert account_error(record) is None
    record["agent"]["functions"]["semantic_errors"].append(str(SemanticError("Insufficient credits")))
    assert account_error(record) == "Insufficient credits"
