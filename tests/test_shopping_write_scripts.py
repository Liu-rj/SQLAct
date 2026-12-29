"""Shopping write scripts against a small fake Magento and a fake page: confirm, hand off, reconcile."""

import json
import textwrap
from urllib.parse import parse_qs, quote, urlsplit

import pyarrow as pa
import pytest
import requests

from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext, ExecutionResult, MutationBatch
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.mutation import execute_mutation

BASE = "http://shopping.invalid:7770"
CATALOG = Catalog(load_exploration_config("table_specs/shopping_config.json"))


class FakeMagento:
    ORDERS = {  # order id -> lines (name, SKU, quantity, product path)
        "156": [("Table Lamp", "B0LAMP", 1, "/lamp.html")],
        "157": [("Table Lamp", "B0LAMP", 1, "/lamp.html"), ("Shade", "B0SHADE", 2, "/shade.html")],
    }
    NAMES = {"/lamp.html": "Table Lamp", "/shade.html": "Shade"}

    def __init__(self, broken_cart=False, options=False, broken_reorder=False):
        self.cookies = requests.cookies.RequestsCookieJar()
        self.cookies.set("form_key", "KEY123", domain="shopping.invalid", path="/")
        self.cart, self.wishlist, self.reviews, self.subscribed = {}, [], [], False
        self.broken_cart, self.options, self.calls, self.orders = broken_cart, options, [], []
        self.broken_reorder = broken_reorder
        self.addresses = {26: "101 S San Mateo Dr<br>San Mateo, California, 94010<br>United States",
                          27: "1 Billing Way<br>Austin, Texas, 73301<br>United States"}
        self.defaults, self.posted = {"shipping": 26, "billing": 26}, []
        self.last_product, self.added = "/tide.html", {}

    def _response(self, status=200, body="", url="", location=None, json_body=None):
        r = requests.Response()
        r.status_code, r.url = status, url
        r._content = (json.dumps(json_body) if json_body is not None else body).encode()
        r.encoding = "utf-8"
        if location:
            r.headers["Location"] = location
        return r

    def product_page(self, slug):
        # Magento custom options: a required radio group and a required select.
        options = (
            '<div id="product-options-wrapper"><div class="fieldset">'
            '<div class="field required"><label class="label"><span>Color</span></label><div class="control">'
            '<div class="options-list nested">'
            '<div class="field choice"><input type="radio" name="options[1]" id="o11" value="11"><label for="o11"><span>Black</span></label></div>'
            '<div class="field choice"><input type="radio" name="options[1]" id="o12" value="12"><label for="o12"><span>Blue</span></label></div>'
            '</div></div></div>'
            '<div class="field required"><label class="label"><span>Size</span></label><div class="control">'
            '<select name="options[2]"><option value="">-- Please Select --</option><option value="21">S</option>'
            '<option value="22">M</option></select></div></div></div></div>'
        ) if self.options or "lamp" in slug else ""
        self.last_product = slug
        sku = '<div class="product attribute sku"><div class="value">' + ("B0LAMP" if "lamp" in slug else "B0TIDE") + "</div></div>"
        post = json.dumps({"action": f"{BASE}/wishlist/index/add/", "data": {"product": 7, "uenc": "abc"}})
        return (f'<h1 class="page-title"><span>Tide &amp; Pods {slug}</span></h1>'
                f'<form id="product_addtocart_form" action="{BASE}/checkout/cart/add/uenc/x/product/7/">'
                f'<input name="product" value="7"><input name="form_key" value="PAGEKEY"></form>{options}{sku}'
                f"<a class=\"action towishlist\" data-post='{post}'>Add</a>"
                f'<form id="review-form" action="{BASE}/review/product/post/id/7/"><input name="form_key" value="PAGEKEY">'
                + "".join(f'<input name="ratings[4]" value="{v}">' for v in range(16, 21)) + "</form>")

    def cart_page(self):
        rows = "".join(
            f'<tbody class="cart item"><tr><td><strong class="product-item-name"><a href="{url}">{self.NAMES.get(urlsplit(url).path, "P")}</a></strong></td>'
            f'<td><input class="qty" value="{qty}"></td><td class="col price"><span class="price">$1.00</span></td>'
            f'<td class="col subtotal"><span class="price">$1.00</span></td></tr></tbody>'
            for url, qty in self.cart.items())
        return f'<table id="shopping-cart-table">{rows}</table>'

    def request(self, method, url, **kwargs):
        self.calls.append((method, url))
        path = urlsplit(url).path
        form, body = kwargs.get("data") or {}, kwargs.get("json")
        if method == "GET" and path.endswith(".html"):
            return self._response(body=self.product_page(path), url=url)
        if method == "POST" and path.startswith("/checkout/cart/add/"):
            assert form["form_key"] == "KEY123"
            self.added = {k: v for k, v in form.items() if k.startswith("options[")}
            if (self.options or "lamp" in self.last_product) and set(self.added) != {"options[1]", "options[2]"}:
                return self._response(302, url=url, location=f"{BASE}{self.last_product}")  # required options missing
            if not self.broken_cart:
                key = f"{BASE}{self.last_product}"
                self.cart[key] = self.cart.get(key, 0) + int(form["qty"])
            return self._response(302, url=url, location=f"{BASE}/checkout/cart/")
        if method == "GET" and path == "/checkout/cart/":
            return self._response(body=self.cart_page(), url=url)
        if method == "POST" and path == "/wishlist/index/add/":
            self.wishlist.append("Tide & Pods /tide.html")
            message = [{"type": "success", "text": "Tide & Pods /tide.html has been added to your Wish List."}]
            self.cookies.set("mage-messages", quote(json.dumps(message)), domain="shopping.invalid", path="/")
            return self._response(302, url=url, location=f"{BASE}/wishlist/")
        if method == "GET" and path == "/wishlist/":
            # One page of 50: an item added to a long wishlist is not on it.
            shown = self.wishlist[:50]
            return self._response(body="".join(f"<li><a class='product-item-link'>{n.replace('&', '&amp;')}</a></li>" for n in shown), url=url)
        if method == "POST" and path.startswith("/review/product/post/"):
            self.reviews.append(form)
            self.cookies.set("mage-messages", quote(json.dumps([{"type": "success", "text": "You submitted your review for moderation."}])),
                             domain="shopping.invalid", path="/")
            return self._response(302, url=url, location=f"{BASE}/")
        if method == "GET" and path == "/":
            return self._response(body="home", url=url)
        if path == "/newsletter/manage/":
            checked = " checked" if self.subscribed else ""
            return self._response(body=f'<form id="form-validate" action="{BASE}/newsletter/manage/save/"><input name="form_key" value="PAGEKEY"><input name="is_subscribed"{checked}></form>', url=url)
        if method == "POST" and path == "/newsletter/manage/save/":
            self.subscribed = form.get("is_subscribed") == "1"
            return self._response(302, url=url, location=f"{BASE}/newsletter/manage/")
        if path == "/rest/default/V1/carts/mine":
            return self._response(url=url, json_body={"id": 55, "items": [{"sku": "B07SKU1"}, {"sku": "B07SKU2"}]})
        if path == "/rest/default/V1/customers/me":
            address = {"id": 9, "firstname": "Emma", "lastname": "Lopez", "street": ["101 S San Mateo Dr"], "city": "San Mateo",
                       "country_id": "US", "postcode": "94010", "telephone": "6505551212", "region_id": 12, "customer_id": 27,
                       "region": {"region": "California", "region_code": "CA"}}
            return self._response(url=url, json_body={"default_shipping": "9", "default_billing": "9", "addresses": [address]})
        if path.endswith("estimate-shipping-methods-by-address-id"):
            assert body == {"addressId": "9"}
            return self._response(url=url, json_body=[{"carrier_code": "flatrate", "method_code": "flatrate", "available": True}])
        if path.endswith("/shipping-information"):
            shipping = body["addressInformation"]["shipping_address"]
            assert shipping["region"] == "California" and shipping["customer_address_id"] == 9
            return self._response(url=url, json_body={"payment_methods": [{"code": "checkmo"}]})
        if path.endswith("/payment-information"):
            assert body["paymentMethod"] == {"method": "checkmo"} and body["cartId"] == 55
            self.orders.append(201)
            return self._response(url=url, json_body=201)
        if path == "/customer/account/":
            def box(role, address_id):
                text = self.addresses[address_id]
                return (f'<div class="box box-{role}-address"><address>Emma Lopez<br>{text}<br>T: 6505551212</address>'
                        f'<a class="action edit" href="{BASE}/customer/address/edit/id/{address_id}/">Edit</a></div>')
            return self._response(body=box("shipping", self.defaults["shipping"]) + box("billing", self.defaults["billing"]), url=url)
        if method == "GET" and path.startswith("/customer/address/edit/id/"):
            address_id = int(path.rstrip("/").rsplit("/", 1)[1])
            return self._response(url=url, body=(
                f'<form id="form-validate" action="{BASE}/customer/address/formPost/id/{address_id}/">'
                '<input name="form_key" value="PAGEKEY"><input name="firstname" value="Emma">'
                '<input name="lastname" value="Lopez"><input name="company" value="">'
                '<input name="telephone" value="6505551212"><select name="country_id">'
                '<option value="CA">Canada</option><option value="US" selected="selected">United States</option></select></form>'))
        if path == "/rest/default/V1/directory/countries/US":
            return self._response(url=url, json_body={"id": "US", "available_regions": [
                {"id": "23", "code": "IL", "name": "Illinois"}, {"id": "32", "code": "MA", "name": "Massachusetts"}]})
        if method == "POST" and path.startswith("/customer/address/formPost/id/"):
            assert form["form_key"] == "KEY123"
            address_id = int(path.rstrip("/").rsplit("/", 1)[1])
            self.posted.append(form)
            region = {"23": "Illinois", "32": "Massachusetts"}[form["region_id"]]
            lines = " ".join(x for x in (form["street[0]"], form["street[1]"]) if x)
            self.addresses[address_id] = f"{lines}<br>{form['city']}, {region}, {form['postcode']}<br>United States"
            return self._response(302, url=url, location=f"{BASE}/customer/address/index/")
        if method == "GET" and path == "/customer/address/index/":
            return self._response(body="You saved the address.", url=url)
        if method == "GET" and path in ("/sales/order/view/order_id/156/", "/sales/order/view/order_id/157/"):
            order = path.rstrip("/").rsplit("/", 1)[1]
            post = json.dumps({"action": f"{BASE}/sales/order/reorder/order_id/{order}/", "data": {"uenc": "U" + order}})
            lamp_options = '<dl class="item-options"><dt>Color</dt><dd>Blue</dd><dt>Size</dt><dd>M</dd></dl>' if order == "157" else ""
            rows = "".join(f'<tr><td class="col name"><strong class="product name product-item-name">{n}</strong>{lamp_options if k == "B0LAMP" else ""}</td>'
                           f'<td class="col sku">{k}</td><td class="col qty">Ordered{q}</td></tr>'
                           for n, k, q, _ in self.ORDERS[order])
            return self._response(url=url, body=(f'<h1 class="page-title"><span>Order # 000000{order}</span></h1>'
                                                 f"<a class=\"action order\" data-post='{post}'>Reorder</a>"
                                                 f'<input name="form_key" value="PAGEKEY"><table class="order-items"><tbody>{rows}</tbody></table>'))
        if method == "GET" and path == "/catalogsearch/result/":
            sku = parse_qs(urlsplit(url).query)["q"][0]
            found = {"B0LAMP": "/lamp.html"}.get(sku)
            items = f'<li class="product-item"><a class="product-item-link" href="{BASE}{found}">P</a></li>' if found else ""
            return self._response(body=f"<ol>{items}</ol>", url=url)
        if method == "POST" and path.startswith("/sales/order/reorder/order_id/"):
            assert form["form_key"] == "KEY123" and form["uenc"].startswith("U")
            for name, _, qty, product in self.ORDERS[path.rstrip("/").rsplit("/", 1)[1]]:
                if not (self.broken_reorder and name == "Shade"):  # e.g. out of stock
                    self.cart[f"{BASE}{product}"] = self.cart.get(f"{BASE}{product}", 0) + qty
            return self._response(302, url=url, location=f"{BASE}/checkout/cart/")
        if path == "/sales/order/view/order_id/201/":
            return self._response(body="<td class='col sku'>B07SKU1</td><td class='col sku'>B07SKU2</td>", url=url)
        raise AssertionError(f"unexpected {method} {url}")


def batch(table, **values):
    rows = pa.table({k: [v] for k, v in values.items()})
    return MutationBatch("INSERT", table, rows, {}, {k: k for k in values})


def write(site, b, monkeypatch, unfinished=None, env=None):
    session = EndpointSession(BASE, None)
    session.http = site
    context = ExecutionContext()
    from sqlact.sql import table_scripts

    real = getattr(table_scripts.run_write_script, "real", table_scripts.run_write_script)   # the script runner itself

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        if out[1]:
            if unfinished is None:
                pytest.fail("the script should finish every row")
            unfinished.append((len(out[1]), out[2]))
        return out

    spy.real = real
    monkeypatch.setattr(table_scripts, "run_write_script", spy)

    env = env or type("Env", (), {"config": {}})()
    result = execute_mutation(b, CATALOG, session, env, context)
    return result, context


def test_cart_script_confirms_the_quantity_increase(monkeypatch):
    site = FakeMagento()
    site.cart[f"{BASE}/tide.html"] = 1  # already in the cart from an earlier task
    result, context = write(site, batch("shopping_cart", page_url=f"{BASE}/tide.html", product_name="Tide", quantity=2), monkeypatch)
    assert result.status == "complete" and site.cart[f"{BASE}/tide.html"] == 3
    assert [e["backend"] for e in context.trace if e["phase"] == "mutation_start"] == ["script"]


def test_product_options_default_to_the_first_value_of_each_required_group(monkeypatch):
    site = FakeMagento(options=True)
    result, _ = write(site, batch("shopping_cart", page_url=f"{BASE}/tide.html", product_name="Tide", quantity=1), monkeypatch)
    assert result.status == "complete" and site.added == {"options[1]": "11", "options[2]": "21"}


def test_requested_product_options_are_honored(monkeypatch):
    site = FakeMagento(options=True)
    result, _ = write(site, batch("shopping_cart", page_url=f"{BASE}/tide.html", product_name="Tide", quantity=1,
                                  options="Color: Blue; Size: M"), monkeypatch)
    assert result.status == "complete" and site.added == {"options[1]": "12", "options[2]": "22"}


def test_an_unavailable_requested_option_is_handed_to_the_agent_before_any_write(monkeypatch):
    calls = []
    site = FakeMagento(options=True)
    write(site, batch("shopping_cart", page_url=f"{BASE}/tide.html", product_name="Tide", quantity=1, options="Color: Red"),
          monkeypatch, calls)
    assert calls == [(1, [])]  # no reconcile note: nothing was written
    assert not any(m == "POST" for m, _ in site.calls)


def test_unconfirmed_effect_hands_off_with_a_reconcile_note(monkeypatch):
    calls = []
    site = FakeMagento(broken_cart=True)
    write(site, batch("shopping_cart", page_url=f"{BASE}/tide.html", product_name="Tide", quantity=1), monkeypatch, calls)
    assert len(calls) == 1 and "do not repeat a change" in calls[0][1][0]


def test_a_single_item_order_is_reordered_by_the_script(monkeypatch):
    site = FakeMagento()
    result, context = write(site, batch("shopping_cart", page_url=f"{BASE}/sales/order/view/order_id/156/",
                                        product_name="Table Lamp", quantity=1), monkeypatch)
    assert result.status == "complete" and site.cart == {f"{BASE}/lamp.html": 1}
    assert ("POST", f"{BASE}/sales/order/reorder/order_id/156/") in site.calls
    assert [e["backend"] for e in context.trace if e["phase"] == "mutation_start"] == ["script"]


def test_one_item_of_a_multi_item_order_is_added_by_sku_with_its_ordered_options(monkeypatch):
    site = FakeMagento()
    result, context = write(site, batch("shopping_cart", page_url=f"{BASE}/sales/order/view/order_id/157/",
                                        product_name="Table Lamp", quantity=1), monkeypatch)
    assert result.status == "complete" and site.cart == {f"{BASE}/lamp.html": 1}
    assert site.added == {"options[1]": "12", "options[2]": "22"}  # Blue, M as ordered
    assert not any("/reorder/" in u for m, u in site.calls if m == "POST")  # the whole order is not reordered
    assert [e["backend"] for e in context.trace if e["phase"] == "mutation_start"] == ["script"]


def test_an_item_missing_from_the_order_page_is_handed_to_the_agent(monkeypatch):
    calls = []
    site = FakeMagento()
    write(site, batch("shopping_cart", page_url=f"{BASE}/sales/order/view/order_id/157/", product_name="Desk", quantity=1),
          monkeypatch, calls)
    assert calls == [(1, [])] and not any(m == "POST" for m, _ in site.calls)


def cart_rows(*rows):
    names = ("page_url", "product_name", "quantity", "options")
    return MutationBatch("INSERT", "shopping_cart", pa.table({n: [r[i] for r in rows] for i, n in enumerate(names)}),
                         {}, {n: n for n in names})


def test_rows_covering_a_whole_order_are_reordered_with_one_click(monkeypatch):
    order = f"{BASE}/sales/order/view/order_id/157/"
    site = FakeMagento()
    # The shade has no quantity: a row from an order asks for the ordered quantity.
    result, context = write(site, cart_rows((order, "Shade", None, None), (order, "Table Lamp", 1, "Color: Blue; Size: M")),
                            monkeypatch)
    assert result.status == "complete" and site.cart == {f"{BASE}/lamp.html": 1, f"{BASE}/shade.html": 2}
    assert [u for m, u in site.calls if m == "POST"] == [f"{BASE}/sales/order/reorder/order_id/157/"]
    receipts = [e for e in context.trace if e["phase"] == "mutation_receipt"]
    assert sorted(r["target_index"] for r in receipts) == [0, 1]
    assert receipts[0]["landing_url"] == f"{BASE}/checkout/cart/"


@pytest.mark.parametrize("rows", [
    [("156", "Table Lamp", 3, None)],  # another quantity
    [("156", "Table Lamp", 1, "Color: Black")],  # other options
])
def test_rows_that_change_an_order_line_are_added_by_sku(monkeypatch, rows):
    site = FakeMagento()
    batch_rows = [(f"{BASE}/sales/order/view/order_id/{o}/", *rest) for o, *rest in rows]
    result, _ = write(site, cart_rows(*batch_rows), monkeypatch)
    assert result.status == "complete" and site.cart == {f"{BASE}/lamp.html": rows[0][2]}
    assert not any("/reorder/" in u for m, u in site.calls if m == "POST")
    assert site.added == {"options[1]": "11", "options[2]": "21"}  # Black (asked or first), first size


def test_a_reorder_that_misses_a_line_hands_the_whole_order_over_with_a_reconcile_note(monkeypatch):
    order = f"{BASE}/sales/order/view/order_id/157/"
    site, calls = FakeMagento(broken_reorder=True), []
    _, context = write(site, cart_rows((order, "Table Lamp", 1, None), (order, "Shade", 2, None)), monkeypatch, calls)
    assert calls == [(2, [calls[0][1][0]])] and "do not repeat a change" in calls[0][1][0]
    handoff = next(e for e in context.trace if e["phase"] == "script_handoff")
    assert handoff["committed"] == [0, 1] and "Shade" in handoff["reason"]


def test_product_and_order_rows_mix_in_one_write(monkeypatch):
    site = FakeMagento()
    result, _ = write(site, cart_rows((f"{BASE}/tide.html", "Tide", 2, None),
                                            (f"{BASE}/sales/order/view/order_id/156/", "Table Lamp", 1, None)), monkeypatch)
    assert result.status == "complete" and site.cart == {f"{BASE}/tide.html": 2, f"{BASE}/lamp.html": 1}
    # One read up front; each POST redirects to the cart, which serves as its after-state.
    assert sum(1 for m, u in site.calls if m == "GET" and u.endswith("/checkout/cart/")) == 3


def test_review_wishlist_and_newsletter_scripts_confirm(monkeypatch):
    site = FakeMagento()
    result, _ = write(site, batch("product_review", review_page_url=f"{BASE}/tide.html", reviewer_name="SimpleEmma",
                                  rating=2.0, content="Rated 2 out of 5", summary="Rated 2 out of 5"), monkeypatch)
    assert result.status == "complete" and site.reviews[0]["ratings[4]"] == "17" and site.reviews[0]["nickname"] == "SimpleEmma"
    result, _ = write(site, batch("wishlist", page_url=f"{BASE}/tide.html", product_name="Tide"), monkeypatch)
    assert result.status == "complete" and site.wishlist
    result, _ = write(site, batch("newsletter_subscriptions", status="subscribed"), monkeypatch)
    assert result.status == "complete" and site.subscribed


def test_several_newsletter_rows_send_one_subscription(monkeypatch):
    site = FakeMagento()
    rows = pa.table({"status": ["subscribed", "subscribed"]})
    result, _ = write(site, MutationBatch("INSERT", "newsletter_subscriptions", rows, {}, {"status": "status"}), monkeypatch)
    assert result.status == "complete" and [m for m, _ in site.calls].count("POST") == 1


def test_wishlist_add_beyond_the_first_page_is_confirmed_by_the_success_message(monkeypatch):
    site = FakeMagento()
    site.wishlist = [f"Other product {i}" for i in range(50)]
    result, _ = write(site, batch("wishlist", page_url=f"{BASE}/tide.html", product_name="Tide"), monkeypatch)
    assert result.status == "complete" and len(site.wishlist) == 51


def test_checkout_script_places_one_order_and_checks_its_skus(monkeypatch):
    site = FakeMagento()
    rows = pa.table({"page_url": [f"{BASE}/a.html", f"{BASE}/b.html"], "product_name": ["A", "B"], "quantity": [1, 1]})
    b = MutationBatch("INSERT", "orders", rows, {}, {})
    result, context = write(site, b, monkeypatch)
    assert result.status == "complete" and site.orders == [201]
    receipts = [e for e in context.trace if e["phase"] == "mutation_receipt"]
    assert {r["target_index"] for r in receipts} == {0, 1}
    assert receipts[0]["landing_url"] == f"{BASE}/sales/order/view/order_id/201/"



# ---------------------------------------------------------------- the runner
def use_script(monkeypatch, table, operation, text, library=None):
    """Give one operation another script text for a test."""
    spec = dict(CATALOG.tables[table][operation])
    spec["script"] = {"source": textwrap.dedent(text).strip("\n").split("\n"), **({"library": library} if library else {})}
    monkeypatch.setitem(CATALOG.tables[table], operation, spec)


def test_config_script_text_becomes_its_one_public_function():
    from sqlact.sql.config_loader import _validate_script
    from sqlact.sql.table_scripts import load_script

    libraries = {"lib": ["def _helper(x):", "    return x + 1"]}
    script = {"library": "lib", "source": ["import math", "", "def entry(site, rows):", "    return _helper(math.floor(2.5))",
                                           "", "def _private(site, rows):", "    pass"]}
    function = load_script(script, libraries, "t.insert")
    assert function.__name__ == "entry" and function(None, []) == 3
    assert load_script(script, libraries, "t.insert") is function  # compiled once per text
    bad_scripts = [
        "shopping.add_to_cart",  # a name, not a script
        {"source": []},
        {"source": ["def a(site, rows):", "    pass", "def b(site, rows):", "    pass"]},  # two entry points
        {"source": ["def _a(site, rows):", "    pass"]},  # none
        {"source": ["def a(site, rows)", "    pass"]},  # syntax error
        {"library": "missing", "source": ["def a(site, rows):", "    pass"]},
        {"source": ["raise RuntimeError('at definition')", "def a(site, rows):", "    pass"]},
    ]
    for bad in bad_scripts:
        with pytest.raises(AssertionError):
            _validate_script("t", "insert", bad, libraries)


def test_a_failing_script_line_shows_in_its_traceback():
    import traceback

    from sqlact.sql.table_scripts import load_script

    function = load_script({"source": ["def entry(site, rows):", "    return rows['missing']"]}, {}, "t.update")
    with pytest.raises(TypeError) as failure:
        function(None, [])
    text = "".join(traceback.format_exception(failure.value))
    assert '<script t.update>", line 2' in text and "return rows['missing']" in text


def test_a_script_error_keeps_confirmed_rows_and_hands_over_the_rest(monkeypatch):
    use_script(monkeypatch, "wishlist", "insert", """
        def partial(site, rows):
            site.get('/')
            site.confirm(rows[0], landing_url='/')
            rows[1]['no_such_column']
    """)
    rows = pa.table({"page_url": [f"{BASE}/a.html", f"{BASE}/b.html"], "product_name": ["A", "B"]})
    calls = []
    result, context = write(FakeMagento(), MutationBatch("INSERT", "wishlist", rows, {}, {"page_url": "page_url", "product_name": "product_name"}),
                            monkeypatch, calls)
    assert calls == [(1, [])]  # nothing was sent for the second row
    assert sorted(r["target_index"] for r in result.relation.data.to_pylist()) == [0, 1]
    handoff = next(e for e in context.trace if e["phase"] == "script_handoff")
    assert (handoff["targets"], handoff["error"], handoff["committed"]) == ([1], "KeyError", [])


def test_a_second_commit_for_the_same_row_is_refused_before_it_is_sent(monkeypatch):
    use_script(monkeypatch, "newsletter_subscriptions", "insert", """
        def twice(site, rows):
            for _ in range(2):
                site.post('/newsletter/manage/save/', rows=rows, form={'form_key': _form_key(site, None), 'is_subscribed': '1'})
    """, library="shopping")
    site, calls = FakeMagento(), []
    _, context = write(site, batch("newsletter_subscriptions", status="subscribed"), monkeypatch, calls)
    assert [m for m, _ in site.calls].count("POST") == 1 and "do not repeat a change" in calls[0][1][0]
    handoff = next(e for e in context.trace if e["phase"] == "script_handoff")
    assert handoff["error"] == "ScriptFailed" and handoff["committed"] == [0]


def test_a_form_value_that_is_missing_stops_before_the_post(monkeypatch):
    site, calls = FakeMagento(), []
    write(site, batch("product_review", review_page_url=f"{BASE}/tide.html", reviewer_name="Emma", rating=4,
                      content=None, summary="Rated 4 out of 5"), monkeypatch, calls)
    assert calls == [(1, [])] and not site.reviews


def test_page_forms_submit_what_a_browser_would():
    from sqlact.sql.table_scripts import Page

    response = requests.Response()
    response.status_code, response.url, response.encoding = 200, f"{BASE}/x/", "utf-8"
    response._content = (b'<form id="f" action="/save/"><input name="a" value="1"><input type="checkbox" name="b" value="2">'
                         b'<input type="radio" name="c" value="3" checked><select name="d"><option value="x">X</option>'
                         b'<option value="y" selected>Y</option></select><textarea name="e">hi</textarea>'
                         b'<input type="submit" name="go" value="Go"></form>')
    form = Page(response, "r1").form("form#f")
    assert form == {"a": "1", "c": "3", "d": "y", "e": "hi"} and form.action == f"{BASE}/save/"


# ------------------------------------------------------------- browser steps
class FakeLocator:
    def __init__(self, page, selector):
        self.page, self.selector = page, selector
        self.first = self

    def count(self):
        return 1 if self.selector in self.page.fields else 0

    def fill(self, value, timeout=None):
        if self.selector not in self.page.fields:
            raise TimeoutError(f"no element {self.selector}")
        self.page.fields[self.selector] = value

    def input_value(self):
        return self.page.fields[self.selector]

    def inner_text(self):
        return self.page.fields[self.selector]


class FakePage:
    def __init__(self):
        self.url = f"{BASE}/"
        self.fields = {}
        self.visits = []

    def goto(self, url, wait_until=None, timeout=None):
        self.url = url
        self.visits.append(url)
        if url.rstrip("/").endswith("/contact"):
            self.fields = {"#contact-form #name": "Emma Lopez", "#contact-form #email": "emma.lopez@gmail.com",
                           "#contact-form #telephone": "", "#contact-form #comment": ""}

    def locator(self, selector):
        return FakeLocator(self, selector)


def browser_env(page):
    env = type("Env", (), {})()
    env.config, env.url = {}, f"{BASE}/"
    env.webarena_env = type("Inner", (), {"page": page})()
    return env


def contact_batch(**values):
    defaults = {"name": None, "email": None, "telephone": None, "comment": None}
    return batch("contact_messages", **(defaults | values))


def test_contact_draft_script_fills_only_given_fields_and_stays_unsent(monkeypatch):
    page = FakePage()
    env = browser_env(page)
    message = "I want a refund: it broke after three days of use. Order 000000180."
    result, context = write(FakeMagento(), contact_batch(comment=message), monkeypatch, env=env)
    assert result.status == "complete"
    assert page.fields["#contact-form #comment"] == message
    assert page.fields["#contact-form #name"] == "Emma Lopez"  # prefilled default kept
    assert page.visits == [f"{BASE}/contact"] and env.url == f"{BASE}/contact"
    receipt = next(e for e in context.trace if e["phase"] == "mutation_receipt")
    assert receipt["landing_url"] == f"{BASE}/contact"


def test_two_contact_drafts_go_to_the_agent_unfilled(monkeypatch):
    page, calls = FakePage(), []
    rows = pa.table({"comment": ["one", "two"]})
    write(FakeMagento(), MutationBatch("INSERT", "contact_messages", rows, {}, {"comment": "comment"}), monkeypatch, calls,
          env=browser_env(page))
    assert calls == [(2, [])] and page.visits == []


def test_contact_draft_without_a_page_goes_to_the_agent(monkeypatch):
    calls = []
    write(FakeMagento(), contact_batch(comment="hello"), monkeypatch, calls)
    assert calls == [(1, [])]


def test_browser_steps_stay_on_the_site():
    from sqlact.sql.table_scripts import BrowserSteps, WriteFailed

    with pytest.raises(WriteFailed):
        BrowserSteps(FakePage(), ExecutionContext(), BASE).run({"browser": "goto", "url": "http://evil.example/x"})



# ---------------------------------------------------------- address update
def address_update(**values):
    old = {"name": "Emma Lopez", "shipping_address": "old ship", "billing_address": "old bill"}
    columns = {f"old_{k}": [v] for k, v in old.items()} | {f"new_{k}": [v] for k, v in values.items()}
    return MutationBatch("UPDATE", "users", pa.table(columns), {k: f"old_{k}" for k in old},
                         {k: f"new_{k}" for k in values})


@pytest.mark.parametrize("address,lines", [
    ("231 Willow Way, Suite 100, Chicago, IL, 60601", ("231 Willow Way", "Suite 100")),
    ("987 Sycamore Circle, Chicago, Illinois, 60601", ("987 Sycamore Circle", "")),
])
def test_address_script_parses_and_saves_both_default_roles(monkeypatch, address, lines):
    site = FakeMagento()
    result, context = write(site, address_update(shipping_address=address, billing_address=address), monkeypatch)
    assert result.status == "complete"
    (form,) = site.posted
    assert (form["street[0]"], form["street[1]"]) == lines
    assert (form["city"], form["region_id"], form["region"], form["postcode"]) == ("Chicago", "23", "Illinois", "60601")
    assert (form["firstname"], form["telephone"], form["country_id"]) == ("Emma", "6505551212", "US")
    receipt = next(e for e in context.trace if e["phase"] == "mutation_receipt")
    assert receipt["landing_url"] == f"{BASE}/customer/address/"


@pytest.mark.parametrize("values,defaults", [
    ({"shipping_address": "231 Willow Way, Chicago, IL 60601", "billing_address": "231 Willow Way, Chicago, IL 60601"}, None),
    ({"shipping_address": "231 Willow Way, Chicago, IL, 60601"}, None),  # one role of a shared address
    ({"shipping_address": "1 A St, Boston, MA, 02110", "billing_address": "2 B St, Boston, MA, 02110"}, None),
    ({"shipping_address": "1 A St, Springfield, ZZ, 02110", "billing_address": "1 A St, Springfield, ZZ, 02110"}, None),
])
def test_address_script_hands_unusual_requests_to_the_agent_before_writing(monkeypatch, values, defaults):
    site, calls = FakeMagento(), []
    write(site, address_update(**values), monkeypatch, calls)
    assert calls == [(1, [])] and site.posted == []


def test_address_script_edits_only_the_requested_role_of_separate_addresses(monkeypatch):
    site = FakeMagento()
    site.defaults = {"shipping": 26, "billing": 27}
    result, _ = write(site, address_update(shipping_address="1 A St, Boston, MA, 02110"), monkeypatch)
    assert result.status == "complete" and len(site.posted) == 1
    assert "Boston" in site.addresses[26] and "Austin" in site.addresses[27]


def test_an_exact_search_binding_does_not_take_inner_wildcard_patterns():
    from sqlact.sql.endpoint_executor import _compile_binding, _match_condition

    condition = {"type": "pattern", "operator": "ILIKE", "column": "name", "pattern": "%amazon%basic%"}
    approximate = _compile_binding({"match": "name ILIKE '%$v%'", "approximate": True})
    exact = _compile_binding({"match": "name ILIKE '%$v%'", "approximate": False})
    assert _match_condition(approximate, condition) == {"$v": "amazon basic"}
    assert _match_condition(exact, condition) is None
    assert _match_condition(approximate, {**condition, "pattern": "%y_s%"}) is None  # no word of 3+ letters


def test_choose_reads_labelled_and_bare_preferences():
    from sqlact.sql.table_scripts import WriteFailed, choose

    groups = [{"name": "o[1]", "required": True, "values": [{"value": "1", "label": "Pack of 2, Blue"}, {"value": "2", "label": "Red"}]},
              {"name": "o[2]", "required": True, "values": [{"value": "3", "label": "S"}, {"value": "4", "label": "M"}]},
              {"name": "o[3]", "required": False, "values": [{"value": "5", "label": "Gift wrap"}]}]
    assert choose(groups, None) == {"o[1]": "1", "o[2]": "3"}  # required groups only, first values
    assert choose(groups, "Style: Pack of 2, Blue; Size: M") == {"o[1]": "1", "o[2]": "4"}  # a value may hold a comma
    assert choose(groups, "Red, M") == {"o[1]": "2", "o[2]": "4"}
    assert choose(groups, "Gift wrap")["o[3]"] == "5"  # an optional group only when asked
    with pytest.raises(WriteFailed):
        choose(groups, "Size: XL")
