"""The files in site_configs/, which describe the websites."""

import argparse

import pytest

from browser_env import env_config
from runner_utils.site_config import find_site, load_site
from sqlact.sql.config_loader import load_exploration_config


def write(tmp_path, text):
    path = tmp_path / "site.yml"
    path.write_text(text)
    return path


SHORT = "name: books\nurl: https://books.example\ntable_prefix: books_\n"
LOGIN = SHORT + """login:
  page: /login
  username: ann
  password: secret
  username_field: '#user'
  password_field: '#pass'
  submit: button
  check: /account
"""


def test_a_short_file_gives_a_read_only_website_without_a_login(tmp_path):
    site = load_site(write(tmp_path, SHORT))
    assert (site.name, site.url, site.addresses) == ("books", "https://books.example", ("https://books.example",))
    assert site.read_only and not site.login and "every form" in site.survey_places
    assert site.variables == () and site.table_spec == "" and site.session_spec == "table_specs/books_config.json"


def test_the_address_variables_are_filled_in():
    site = load_site("site_configs/shopping.yml")
    assert (site.url, site.variables) == (env_config.SHOPPING, (("SHOPPING", env_config.SHOPPING),))
    assert not site.read_only and site.address(site.login.check) == f"{env_config.SHOPPING}/wishlist/"
    site = load_site("site_configs/map.yml")
    assert site.other_addresses[1:] == tuple(f"http://map.invalid:{port}" for port in (5000, 5001, 5002))
    assert [name for name, _value in site.variables] == ["MAP", "MAP_SEARCH", "MAP_CAR", "MAP_BIKE", "MAP_FOOT"]


@pytest.mark.parametrize("name", ["shopping", "shopping_admin", "gitlab", "reddit", "map", "wikipedia", "quotes"])
def test_a_site_config_fits_the_released_spec_of_its_website(name):
    site = load_site(f"site_configs/{name}.yml")
    assert site.table_spec == f"table_specs/{name}_config.json"
    config = load_exploration_config(site.table_spec)
    writes = any(operation in table for table in config["tables"].values() for operation in ("insert", "update", "delete"))
    assert site.name == name and site.url.startswith(config["base_url"]) and site.read_only != writes


def test_a_password_can_come_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOKS_PASSWORD", "s3cret ${x}")
    site = load_site(write(tmp_path, LOGIN.replace("password: secret", "password: ${BOOKS_PASSWORD}")))
    assert site.login.password == "s3cret ${x}" and ("BOOKS_PASSWORD", "s3cret ${x}") in site.variables
    assert "s3cret" not in repr(site)


def test_a_task_finds_its_website_by_name(tmp_path):
    books = load_site(write(tmp_path, LOGIN))
    assert find_site("books", books) is books
    assert find_site("reddit", books).login.username == "MarvelsGrantMan136"
    with pytest.raises(argparse.ArgumentTypeError, match="site_configs/books.yml: there is no such file"):
        find_site("books")


def test_a_bare_name_points_to_the_folder():
    with pytest.raises(argparse.ArgumentTypeError, match="no such file.*site_configs/"):
        load_site("shopping")


@pytest.mark.parametrize("text, message", [
    ("name: books\n", "missing fields: table_prefix, url"),
    (SHORT + "logn: true\n", "unknown fields: logn"),
    (SHORT + "read_only: 'no'\n", "read_only must be true or false"),
    (SHORT + "login: true\n", "login must be a group of fields: page, username, password"),
    (SHORT + "login: {page: /login, usrname: ann}\n", "unknown fields: login.usrname"),
    (SHORT + "login: {page: /login}\n", "missing fields: login.check, login.password, "),
    (LOGIN.replace("password: secret", "password: 1234"), "login.password must be a text \\(a number needs quotes"),
    (LOGIN.replace("'#pass'", "#pass"), "login.password_field is empty \\(a value that starts with # needs quotes"),
    (LOGIN.replace("/account", "account"), "the page 'account' must start with /"),
    (SHORT + "hide_specs: shopping\n", "hide_specs must be a list"),
    (SHORT.replace("https://", ""), "not an address"),
    (SHORT.replace("https://books.example", "${NO_SUCH_ADDRESS}"), "NO_SUCH_ADDRESS is not set"),
    (SHORT.replace("name: books", "name: ../books"), "name must hold only small letters"),
    ("- a list", "it holds no fields"),
])
def test_a_mistake_in_the_file_is_named(tmp_path, monkeypatch, text, message):
    monkeypatch.delenv("NO_SUCH_ADDRESS", raising=False)
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        load_site(write(tmp_path, text))
