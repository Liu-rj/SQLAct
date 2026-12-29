"""Shopping Admin write scripts against a small fake Magento Admin: review status and delete mass actions, and an
order comment on an order whose status list is empty."""

import json
from urllib.parse import parse_qs, urlsplit

import pyarrow as pa
import pytest
import requests

from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext, ExecutionResult, MutationBatch
from sqlact.sql.endpoint_reader import EndpointReader
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.mutation import execute_mutation

BASE = "http://shopping-admin.invalid:7780"
CATALOG = Catalog(load_exploration_config("table_specs/shopping_admin_config.json"))
GRID = f"{BASE}/admin/review/product/index/"


def review_url(review_id):
    return f"{BASE}/admin/review/product/edit/id/{review_id}/"


class FakeAdmin:
    STATUS = {"1": "Approved", "2": "Pending", "3": "Not Approved"}

    def __init__(self, reviews=250, ignore_delete=()):
        self.cookies = requests.cookies.RequestsCookieJar()
        self.reviews = {str(i): "2" for i in range(1, reviews + 1)}  # review id -> status code
        self.ignore_delete, self.posts, self.comments = set(ignore_delete), [], []

    def _response(self, status=200, body="", url="", location=None, json_body=None):
        r = requests.Response()
        r.status_code, r.url = status, url
        r._content = (json.dumps(json_body) if json_body is not None else body).encode()
        r.encoding = "utf-8"
        if location:
            r.headers["Location"] = location
        return r

    def grid(self, page):
        ids = sorted(self.reviews, key=int, reverse=True)
        pages = max(1, -(-len(ids) // 200))
        page = page if 1 <= page <= pages else 1  # a page past the last shows the first one again
        rows = "".join(
            f'<tr title="{review_url(i)}"><td class="col-review_id">{i}</td><td class="col-name">Tee</td>'
            f'<td class="col-sku">MS01</td><td class="col-name col-nickname">Ann</td>'
            f'<td class="col-status">{self.STATUS[self.reviews[i]]}</td><td class="col-title">Nice</td>'
            f'<td class="col-detail">Good</td><td class="col-visible_in">Main Website</td>'
            f'<td class="col-created_at">2023-04-19 12:15:18</td></tr>'
            for i in ids[(page - 1) * 200: page * 200])
        items = {"delete": {"label": "Delete", "url": f"{BASE}/admin/review/product/massDelete/ret/index/"},
                 "update_status": {"label": "Update Status", "url": f"{BASE}/admin/review/product/massUpdateStatus/ret/index/"}}
        return (f"<script>var FORM_KEY = 'ADMINKEY';</script>"
                f'<span id="reviewGrid-total-count"> {len(ids)} </span>'
                f'<table id="reviewGrid_table"><tbody>{rows}</tbody></table>'
                f"<script>reviewGrid_massactionJsObject.setItems({json.dumps(items)});</script>")

    def order_page(self):
        latest = self.comments[-1] if self.comments else ""
        statuses = [{"value": "canceled", "label": "Canceled"}, {"value": "pending", "label": "Pending"},
                    {"value": "processing", "label": "Processing"}]
        return (f"<script>var FORM_KEY = 'ADMINKEY'; var options = {json.dumps(statuses, separators=(',', ':'))};</script>"
                '<span id="order_status">Pending</span>'
                '<select id="history_status" name="history[status]"></select>'
                f'<div id="order_history_block"><ul class="note-list"><li><div class="note-list-comment">{latest}'
                "</div></li></ul></div>")

    def request(self, method, url, **kwargs):
        path, form = urlsplit(url).path, kwargs.get("data") or {}
        query = {k: v[-1] for k, v in parse_qs(urlsplit(url).query).items()}
        query.update({k: str(v) for k, v in (kwargs.get("params") or {}).items()})
        if method == "GET" and path == "/admin/review/product/index/":
            return self._response(body=self.grid(int(query.get("page") or 1)), url=url)
        if method == "POST" and path.startswith("/admin/review/product/mass"):
            assert form["form_key"] == "ADMINKEY" and form["massaction_prepare_key"] == "reviews"
            ids = form["reviews"].split(",")
            self.posts.append((path, ids, form.get("status")))
            for review_id in ids:
                if "massDelete" in path and review_id not in self.ignore_delete:
                    self.reviews.pop(review_id)
                elif "massUpdateStatus" in path:
                    self.reviews[review_id] = form["status"]
            return self._response(302, url=url, location=GRID)
        if method == "GET" and path == "/admin/sales/order/view/order_id/299/":
            return self._response(body=self.order_page(), url=url)
        if method == "POST" and path == "/admin/sales/order/addComment/order_id/299/":
            # Magento refuses a comment that names no status, and keeps the order's status otherwise.
            if form.get("history[status]") != "pending":
                return self._response(json_body={"error": True, "message": "We cannot add order history."}, url=url)
            self.comments.append(form["history[comment]"])
            return self._response(body="<div>history</div>", url=url)
        raise AssertionError(f"unexpected {method} {url}")


def run(site, b, monkeypatch, unfinished=None):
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
            unfinished.append(len(out[1]))
        return out

    spy.real = real
    monkeypatch.setattr(table_scripts, "run_write_script", spy)

    env = type("Env", (), {"config": {}})()
    result = execute_mutation(b, CATALOG, session, env, context)
    return result, context


def review_batch(operation, ids, statuses=None):
    columns = {"old_review_page_url": [review_url(i) for i in ids]}
    values = {}
    if statuses is not None:
        columns["status"], values = list(statuses), {"status": "status"}
    return MutationBatch(operation, "admin_reviews", pa.table(columns),
                         {"review_page_url": "old_review_page_url"}, values)


def receipts(context):
    return [r for r in context.mutation_receipts if r["status"] == "confirmed"]


def test_review_statuses_are_set_with_one_mass_action_per_status_and_read_back_from_the_grid(monkeypatch):
    site = FakeAdmin(reviews=250)
    ids = ["240", "12", "3"]
    result, context = run(site, review_batch("UPDATE", ids, ["Approved", "approved", "Not Approved"]), monkeypatch)
    assert result.status == "complete"
    assert sorted((ids, status) for _, ids, status in site.posts) == [(["240", "12"], "1"), (["3"], "3")]
    assert site.reviews["240"] == site.reviews["12"] == "1" and site.reviews["3"] == "3"
    assert {r["landing_url"] for r in receipts(context)} == {GRID}


def test_a_few_hundred_reviews_fit_the_request_budget(monkeypatch):
    site = FakeAdmin(reviews=350)
    ids = [str(i) for i in range(1, 283)]
    result, context = run(site, review_batch("UPDATE", ids, ["Approved"] * len(ids)), monkeypatch)
    assert result.status == "complete" and len(receipts(context)) == 282
    assert all(site.reviews[i] == "1" for i in ids) and len(site.posts) == 1


def test_one_review_update_lands_on_its_edit_page(monkeypatch):
    site = FakeAdmin(reviews=5)
    _, context = run(site, review_batch("UPDATE", ["4"], ["Pending"]), monkeypatch)
    assert [r["landing_url"] for r in receipts(context)] == [review_url("4")]


def test_reviews_are_deleted_with_the_grid_mass_action_and_gone_from_the_grid(monkeypatch):
    site = FakeAdmin(reviews=250)
    result, context = run(site, review_batch("DELETE", ["249", "7"]), monkeypatch)
    assert result.status == "complete" and len(receipts(context)) == 2
    assert "249" not in site.reviews and "7" not in site.reviews and len(site.reviews) == 248
    assert {r["landing_url"] for r in receipts(context)} == {GRID}


def test_a_pending_order_comment_sends_the_order_status_its_empty_status_list_omits(monkeypatch):
    site = FakeAdmin(reviews=1)
    url = f"{BASE}/admin/sales/order/view/order_id/299/"
    b = MutationBatch("UPDATE", "admin_orders", pa.table({"old_order_page_url": [url], "notify_message": ["Ready soon!"]}),
                      {"order_page_url": "old_order_page_url"}, {"notify_message": "notify_message"})
    result, context = run(site, b, monkeypatch)
    assert result.status == "complete" and site.comments == ["Ready soon!"]
    assert [r["landing_url"] for r in receipts(context)] == [url]
