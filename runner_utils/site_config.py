"""A website, described by a file in site_configs/. site_configs/README.md explains the fields."""

import argparse
import os
import re
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path

import yaml

from browser_env import env_config
from sqlact.sql.config_loader import site_addresses

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Login:
    """A page with a form for signing in, and a page that only signed-in users can open."""
    page: str
    username: str
    password: str = field(repr=False)
    username_field: str
    password_field: str
    submit: str
    check: str


@dataclass(frozen=True)
class Site:
    name: str
    url: str
    table_prefix: str
    table_spec: str = ""
    read_only: bool = True
    login: Login = None
    survey_places: str = ("the navigation and every section it leads to, the search, the pages of single records, and "
                          "every form")
    other_addresses: tuple = ()
    hide_specs: tuple = ()
    reset_time: str = "a minute or two"
    ready_pages: tuple = ()
    # Not fields of the file:
    path: Path = None
    variables: tuple = field(default=(), repr=False)  # (name, value) of each environment variable the file names

    @property
    def addresses(self):
        return (self.url, *self.other_addresses)

    @property
    def session_spec(self):
        """The path of the table spec that a builder's session writes, in its folder /work."""
        return f"table_specs/{self.name}_config.json"

    def address(self, page):
        """The full address of a page that the file names, such as /login."""
        return page if page.startswith("http") else self.url.rstrip("/") + page


def variable(name):
    """The value of ${NAME}: for WebArena's websites the address that the runner uses too, defaults included."""
    value = getattr(env_config, name, None) or site_addresses().get(f"__{name}__") or os.environ.get(name)
    if not value:
        raise ValueError(f"the environment variable {name} is not set")
    return value


def read_fields(kind, given, variables, group=""):
    """Check the fields of a Site or of its Login, and fill in the environment variables they name."""
    known = {item.name: item for item in fields(kind) if item.name not in ("path", "variables")}
    if unknown := given.keys() - known.keys():
        raise ValueError(f"unknown fields: {', '.join(sorted(group + str(name) for name in unknown))}")
    if missing := {name for name in known if known[name].default is MISSING} - given.keys():
        raise ValueError(f"missing fields: {', '.join(sorted(group + name for name in missing))}")

    def fill(match):
        variables[match[1]] = variable(match[1])
        return variables[match[1]]

    values = {}
    for name, value in given.items():
        expected = known[name].type
        if value is None:
            raise ValueError(f"{group}{name} is empty (a value that starts with # needs quotes)")
        if not isinstance(value, {tuple: list, Login: dict}.get(expected, expected)):
            raise ValueError(f"{group}{name} must be " + {
                tuple: "a list", bool: "true or false", str: "a text (a number needs quotes)",
                Login: f"a group of fields: {', '.join(item.name for item in fields(Login))}"}[expected])
        if expected is Login:
            value = Login(**read_fields(Login, value, variables, "login."))
        elif expected is tuple:
            value = tuple(re.sub(r"\$\{(\w+)\}", fill, str(item)) for item in value)
        elif expected is str:
            value = re.sub(r"\$\{(\w+)\}", fill, value)
        values[name] = value
    return values


def load_site(path):
    """Read a site config. It is the type of the scripts' SITE_CONFIG argument."""
    try:
        if not Path(path).is_file():
            raise ValueError("there is no such file. The files of the websites are in site_configs/")
        given, variables = yaml.safe_load(Path(path).read_text()), {}
        if not isinstance(given, dict):
            raise ValueError("it holds no fields")
        values = read_fields(Site, given, variables)
        site = Site(**values, path=Path(path).resolve(), variables=tuple(variables.items()))
        for name in ("name", "table_prefix"):
            if not re.fullmatch(r"[a-z][a-z0-9_]*", getattr(site, name)):
                raise ValueError(f"{name} must hold only small letters, digits and _")
        for address in site.addresses:
            if not re.match(r"https?://[^/]", address):
                raise ValueError(f"{address!r} is not an address that starts with http:// or https://")
        for page in (*site.ready_pages, *((site.login.page, site.login.check) if site.login else ())):
            if not re.match(r"/|https?://[^/]", page):
                raise ValueError(f"the page {page!r} must start with /, or be a full address")
        return site
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise argparse.ArgumentTypeError(f"cannot use the site config {path}: {error}") from error


def find_site(name, given=None):
    """The website that a task file calls by this name: the given one, or the one of site_configs/<name>.yml."""
    return given if given and given.name == name else load_site(ROOT / f"site_configs/{name}.yml")
