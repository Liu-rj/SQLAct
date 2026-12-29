"""Reddit write scripts against a small fake Postmill: posts (including a URL post that answers 500 but is
saved), forums, subscriptions, the biography, comments and replies, each confirmed on the page it created."""

import re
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

BASE = "http://reddit.invalid:9999"
CATALOG = Catalog(load_exploration_config("table_specs/reddit_config.json"))
ME = "MarvelsGrantMan136"
NAV = f'<nav><a class="menu-item" href="/user/{ME}">{ME}</a></nav>'


def slug(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


class FakePostmill:
    FORUMS = {"10067": "nyc", "10010": "earthporn", "10002": "MachineLearning"}

    def __init__(self, subscribed=()):
        self.cookies = requests.cookies.RequestsCookieJar()
        self.posts, self.forums, self.comments, self.calls = [], {}, [], []
        self.subscribed, self.biography = set(subscribed), ""

    def _response(self, status=200, body="", url="", location=None):
        r = requests.Response()
        r.status_code, r.url = status, url
        r._content = body.encode()
        r.encoding = "utf-8"
        if location:
            r.headers["Location"] = location
        return r

    def _article(self, post):
        link = f'<a class="submission__link" href="{post["url"] or post["path"]}">{post["title"]}</a>'
        return (f'<article class="submission"><h1 class="submission__title">{link}</h1>'
                f'<div class="submission__body"><p>{post["body"]}</p></div>'
                f'<nav class="submission__nav"><a href="{post["path"]}">No comments</a></nav></article>')

    def request(self, method, url, **kwargs):
        path, form = urlsplit(url).path, kwargs.get("data") or {}
        self.calls.append((method, path))
        if method == "GET" and path == "/submit":
            options = "".join(f'<option value="{k}">{v}</option>' for k, v in self.FORUMS.items())
            return self._response(url=url, body=NAV + (
                '<form name="submission" method="post"><input type="radio" name="submission[mediaType]" value="url">'
                '<input name="submission[url]"><textarea name="submission[title]"></textarea>'
                '<textarea name="submission[body]"></textarea>'
                f'<select name="submission[forum]"><option value="">Choose one</option>{options}</select>'
                '<input type="hidden" name="submission[_token]" value="T"></form>'))
        if method == "POST" and path == "/submit":
            assert form["submission[_token]"] == "T" and form["submission[mediaType]"] == "url"
            forum = self.FORUMS[form["submission[forum]"]]
            post = {"title": form["submission[title]"], "body": form["submission[body]"],
                    "url": form["submission[url]"], "path": f"/f/{forum}/{len(self.posts) + 2}/{slug(form['submission[title]'])}"}
            self.posts.append(post)
            if post["url"]:  # Postmill answers a URL post with 500 though it saved it
                return self._response(500, body="500 Internal Server Error", url=url)
            return self._response(302, url=url, location=post["path"])
        if method == "GET" and path == f"/user/{ME}":
            listing = "".join(self._article(p) for p in reversed(self.posts))
            bio = f'<div class="user-bio__biography"><p>{self.biography}</p></div>' if self.biography else ""
            return self._response(url=url, body=NAV + bio + listing)
        for post in self.posts:
            if method == "GET" and path == post["path"]:
                thread = re.match(r"/f/[^/]+/(\d+)", path).group(1)
                return self._response(url=url, body=NAV + self._article(post) + (
                    f'<form name="reply_to_submission_{thread}" action="/f/x/{thread}/-/comment" method="post">'
                    f'<textarea name="reply_to_submission_{thread}[comment]"></textarea>'
                    f'<input type="hidden" name="reply_to_submission_{thread}[_token]" value="T"></form>'))
        if method == "GET" and path == "/create_forum":
            return self._response(url=url, body=NAV + (
                '<form name="forum" method="post"><input name="forum[name]"><input name="forum[title]">'
                '<textarea name="forum[description]"></textarea><textarea name="forum[sidebar]"></textarea>'
                '<input type="hidden" name="forum[_token]" value="T"></form>'))
        if method == "POST" and path == "/create_forum":
            if form["forum[name]"] in self.forums:
                return self._response(url=url, body='<ul class="form-error-list"><li>A forum by that name already exists.</li></ul>')
            self.forums[form["forum[name]"]] = form
            self.subscribed.add(form["forum[name]"])
            return self._response(302, url=url, location=f"/f/{form['forum[name]']}")
        match = re.fullmatch(r"/f/(\w+)(/edit|/subscribe)?", path)
        if match and method == "GET" and match.group(2) == "/edit":
            saved = self.forums[match.group(1)]
            return self._response(url=url, body=(f'<textarea id="forum_description">{saved["forum[description]"]}</textarea>'
                                                 f'<textarea id="forum_sidebar">{saved["forum[sidebar]"]}</textarea>'))
        if match and method == "GET" and not match.group(2):
            name = match.group(1)
            action = f"/f/{name}/unsubscribe" if name in self.subscribed else f"/f/{name}/subscribe"
            return self._response(url=url, body=NAV + f'<form action="{action}" method="POST"><input name="token" value="T"></form>')
        if match and method == "POST" and match.group(2) == "/subscribe":
            self.subscribed.add(match.group(1))
            return self._response(302, url=url, location=f"/f/{match.group(1)}")
        if path == f"/user/{ME}/edit_biography":
            if method == "POST":
                self.biography = form["user_biography[biography]"]
                return self._response(302, url=url, location=path)
            return self._response(url=url, body=NAV + (
                '<form name="user_biography" method="post"><textarea name="user_biography[biography]">old</textarea>'
                '<input type="hidden" name="user_biography[_token]" value="T"></form>'))
        if method == "GET" and re.fullmatch(r"/f/books/59421/-/comment/1235250", path):
            return self._response(url=url, body=(
                '<article class="comment"><div class="comment__body">I am the manager</div></article>'
                '<form name="reply_to_comment_1235250" method="post"><textarea name="reply_to_comment_1235250[comment]"></textarea>'
                '<input type="hidden" name="reply_to_comment_1235250[_token]" value="T"></form>'))
        if method == "POST" and (path.endswith("/-/comment") or path == "/f/books/59421/-/comment/1235250"):
            body = next(v for k, v in form.items() if k.endswith("[comment]"))
            self.comments.append(body)
            return self._response(302, url=url, location=f"/f/books/59421/thread/comment/{len(self.comments)}")
        if method == "GET" and re.fullmatch(r"/f/books/59421/thread/comment/\d+", path):
            body = self.comments[int(path.rsplit("/", 1)[1]) - 1]
            return self._response(url=url, body=f'<article class="comment"><div class="comment__body"><p>{body}</p></div></article>')
        raise AssertionError(f"unexpected {method} {url}")


def insert(table, **values):
    return MutationBatch("INSERT", table, pa.table({k: [v] for k, v in values.items()}), {}, {k: k for k in values})


def write(site, batch, monkeypatch, unfinished=None):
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

    env = type("Env", (), {"config": {}})()
    result = execute_mutation(batch, CATALOG, session, env, context)
    return result, context


def landing(context):
    return [r["landing_url"] for r in context.mutation_receipts]


def test_a_text_post_is_confirmed_on_its_own_page(monkeypatch):
    site = FakePostmill()
    result, context = write(site, insert("posts", forum="NYC", title="is car necessary in NYC", body="Asking", external_url=None), monkeypatch)
    assert result.status == "complete" and site.posts[0]["path"] == "/f/nyc/2/is-car-necessary-in-nyc"
    assert landing(context) == [f"{BASE}/f/nyc/2/is-car-necessary-in-nyc"]


def test_a_url_post_answered_with_500_is_found_on_the_account_page(monkeypatch):
    site = FakePostmill()
    image = f"{BASE}/submission_images/abc.jpg"
    result, context = write(site, insert("posts", forum="earthporn", title="Bald Eagle", body="from /f/pics", external_url=image), monkeypatch)
    assert result.status == "complete" and len(site.posts) == 1
    assert landing(context) == [f"{BASE}/f/earthporn/2/bald-eagle"]


def test_a_post_to_a_forum_the_site_lacks_goes_to_the_agent_before_any_write(monkeypatch):
    site, calls = FakePostmill(), []
    write(site, insert("posts", forum="games", title="meetup", body="Dec 15th", external_url=None), monkeypatch, calls)
    assert calls == [(1, [])] and not site.posts and ("POST", "/submit") not in site.calls


def test_a_forum_is_created_and_its_edit_page_shows_description_and_sidebar(monkeypatch):
    site = FakePostmill()
    result, context = write(site, insert("forums", name="sci_fi", title=None, description="A wild place",
                                         sidebar="New\nClassic"), monkeypatch)
    assert result.status == "complete" and site.forums["sci_fi"]["forum[title]"] == "sci_fi"
    assert landing(context) == [f"{BASE}/f/sci_fi"]
    calls = []
    write(site, insert("forums", name="sci_fi", title="t", description="d", sidebar="s"), monkeypatch, calls)
    assert calls and "already exists" in calls[0][1][0]  # sent, then handed over with a reconcile note


@pytest.mark.parametrize("subscribed,posts", [((), 1), (("space",), 0)])
def test_subscribing_posts_only_when_the_forum_shows_subscribe(monkeypatch, subscribed, posts):
    site = FakePostmill(subscribed)
    result, context = write(site, insert("forum_subscriptions", forum_page_url=f"{BASE}/f/space"), monkeypatch)
    assert result.status == "complete" and "space" in site.subscribed
    assert [m for m, _ in site.calls].count("POST") == posts and landing(context) == [f"{BASE}/f/space"]


def test_the_biography_is_saved_and_confirmed_on_the_profile(monkeypatch):
    site = FakePostmill()
    batch = MutationBatch("UPDATE", "reddit_user_profile", pa.table({"old_username": [ME], "new_biography": ["I am a robot"]}),
                          {"username": "old_username"}, {"biography": "new_biography"})
    result, context = write(site, batch, monkeypatch)
    assert result.status == "complete" and site.biography == "I am a robot"
    assert landing(context) == [f"{BASE}/user/{ME}"]


def test_a_comment_and_a_reply_land_on_their_own_comment_pages(monkeypatch):
    site = FakePostmill()
    write(site, insert("posts", forum="nyc", title="Friendly reminder", body="b", external_url=None), monkeypatch)
    thread = f"{BASE}{site.posts[0]['path']}"
    result, context = write(site, insert("post_comments", post_page_url=thread, body="I am a big fan"), monkeypatch)
    assert result.status == "complete" and landing(context) == [f"{BASE}/f/books/59421/thread/comment/1"]
    result, context = write(site, insert("comment_replies", comment_page_url=f"{BASE}/f/books/59421/-/comment/1235250",
                                         body="thanks!"), monkeypatch)
    assert result.status == "complete" and site.comments == ["I am a big fan", "thanks!"]
    assert landing(context) == [f"{BASE}/f/books/59421/thread/comment/2"]
