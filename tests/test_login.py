"""Signing in with the `login` fields of a site config, in a real browser against small fake websites."""

import http.server
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs

import pytest
from playwright.sync_api import sync_playwright

import run
from runner_utils.login import LoginError, ensure_signed_in
from runner_utils.site_config import load_site

FORM = """<form method="post" action="/login"><input id="user" name="user"><input id="pass" name="pass" type="password">
<button type="submit">Sign in</button></form>"""
# A page that signs in with a script: the answer comes later, and then the script leads to the account.
SCRIPT = """<div><input id="user"><input id="pass" type="password"><button>Sign in</button></div><script>
document.querySelector("button").onclick = async () => {
  const body = new URLSearchParams({user: document.querySelector("#user").value, pass: document.querySelector("#pass").value});
  await new Promise(done => setTimeout(done, 300));
  if ((await fetch("/login", {method: "POST", body, redirect: "manual"})).type === "opaqueredirect") location = "/account/";
};</script>"""


@pytest.fixture(autouse=True)
def chromium():
    with sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).is_file():
            pytest.skip("Requires Playwright's Chromium")


@contextmanager
def website(tmp_path, name, form=FORM, form_in_place=False):
    """A site config and the log-ins of a website. Signed-out users get the login form at the address of the account
    (form_in_place) or are led to /login."""
    logins, sessions = [], set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def answer(self, status, text="", **headers):
            self.send_response(status)
            for key, value in {"Content-Type": "text/html", **headers}.items():
                self.send_header(key.replace("_", "-"), value)
            self.end_headers()
            self.wfile.write(text.encode())

        def do_GET(self):
            signed_in = any(session in self.headers.get("Cookie", "") for session in sessions)
            if self.path == "/login":
                self.answer(200, form)
            elif self.path == "/account":
                self.answer(302, Location="/account/")
            elif signed_in:
                self.answer(200, "Your account")
            elif form_in_place:
                self.answer(200, form)
            else:
                self.answer(302, Location="/login")

        def do_POST(self):
            given = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
            logins.append((given["user"][0], given["pass"][0]))
            if logins[-1] != ("ann", "secret"):
                return self.answer(200, form)
            sessions.add(f"{name}={len(logins)}-{time.time_ns()}")
            self.answer(302, Location="/account/", Set_Cookie=f"{sorted(sessions)[-1]}; Path=/")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    path = tmp_path / f"{name}.yml"
    path.write_text(f"""
name: {name}
url: http://127.0.0.1:{server.server_port}
table_prefix: {name}_
login:
  page: /login
  username: ann
  password: secret
  username_field: "#user"
  password_field: "#pass"
  submit: button
  check: /account
""")
    try:
        yield load_site(path), logins, sessions
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("form, form_in_place", [(FORM, False), (FORM, True), (SCRIPT, False)])
def test_it_signs_in_once_and_again_when_the_login_has_expired(tmp_path, form, form_in_place):
    state = tmp_path / ".auth/books_state.json"
    with website(tmp_path, "books", form, form_in_place) as (site, logins, sessions):
        ensure_signed_in(state, [site])
        assert logins == [("ann", "secret")] and json.loads(state.read_text())["cookies"][0]["name"] == "books"
        ensure_signed_in(state, [site])
        assert len(logins) == 1
        sessions.clear()
        ensure_signed_in(state, [site])
        assert len(logins) == 2


def test_a_task_on_two_websites_gets_the_cookies_of_both(tmp_path):
    state = tmp_path / "books.films_state.json"
    with website(tmp_path, "books") as (books, *_), website(tmp_path, "films") as (films, *_):
        ensure_signed_in(state, [books, films])
        assert {cookie["name"] for cookie in json.loads(state.read_text())["cookies"]} == {"books", "films"}


@pytest.mark.parametrize("old, new, message", [
    ("secret", "wrong", "Are the user name and the password right"),
    ("#pass", "#pasword", "fill in password_field, '#pasword'"),
    ("submit: button", "submit: '#send'", "click submit, '#send'"),
    ("check: /account", "check: /login", "Check the user name, the password and the field `check`"),
])
def test_a_failed_login_names_the_step(tmp_path, monkeypatch, old, new, message):
    monkeypatch.setattr("runner_utils.login.TIMEOUT_MS", 500)
    with website(tmp_path, "books") as (site, *_):
        site.path.write_text(site.path.read_text().replace(old, new))
        with pytest.raises(LoginError, match=message.replace("(", r"\(")):
            ensure_signed_in(tmp_path / "books_state.json", [load_site(site.path)])


def test_the_runner_signs_in_to_the_websites_in_the_name_of_the_login_state(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "ensure_signed_in", lambda state, sites: calls.append((str(state), [s.name for s in sites])))
    states = ["./.auth/gitlab.shopping_admin_state.json", None, "./.auth/books_state.json", "./.auth/books_state.json"]
    for number, state in enumerate(states):
        (tmp_path / f"{number}.json").write_text(json.dumps({"storage_state": state}))
    with website(tmp_path, "books") as (books, *_):
        run._sign_in(sorted(tmp_path.glob("*.json")), books)
    assert calls == [(".auth/books_state.json", ["books"]),
                     (".auth/gitlab.shopping_admin_state.json", ["gitlab", "shopping_admin"])]
    with pytest.raises(LoginError, match="map.yml has no login fields"):
        ensure_signed_in(tmp_path / "map_state.json", [run.find_site("map")])
