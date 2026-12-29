"""The table spec of run_example.py against fake pages: a join over two pages of quotes and their authors' pages."""

import duckdb
import pytest
import requests

from sqlact.sql.catalog import Catalog
from sqlact.sql.compiler import compile_agent_sql
from sqlact.sql.config_loader import load_exploration_config
from sqlact.sql.contracts import ExecutionContext
from sqlact.sql.repair import RepairableEmpty
from sqlact.sql.runtime import Runtime

CATALOG = Catalog(load_exploration_config("table_specs/quotes_config.json"))
SITE = "https://quotes.toscrape.com"


def quote(text, author, link):
    return (f'<div class="quote"><span class="text">{text}</span><span>by <small class="author">{author}</small> '
            f'<a href="/author/{link}">(about)</a></span><meta class="keywords" content="sea,ships"></div>')


def author(name, born):
    return (f'<div class="author-details"><h3 class="author-title">{name}</h3>'
            f'<span class="author-born-date">{born}</span><span class="author-born-location">in Hull</span>'
            '<div class="author-description">A sailor.</div></div>')


PAGES = {
    "/tag/sea/": quote("Calm.", "Ann Old", "Ann-Old") + quote("Storm.", "Bo New", "Bo-New")
    + '<li class="next"><a href="/tag/sea/page/2/">Next <span aria-hidden="true">&rarr;</span></a></li>',
    "/tag/sea/page/2/": quote("Wind.", "Cy Older", "Cy-Older") + quote("Waves.", "Ann Old", "Ann-Old"),
    "/author/Ann-Old/": author("Ann Old", "May 09, 1860"),
    "/author/Bo-New/": author("Bo New", "June 01, 1926"),
    "/author/Cy-Older/": author("Cy Older", "December 16, 1775"),
    "/tag/nothing/": '<div class="col-md-8">No quotes found!</div>',
}


class Env:
    config = {"start_url": SITE + "/"}

    def get_url(self):
        return SITE + "/"


@pytest.fixture
def engine():
    runtime, requested = Runtime(CATALOG, duckdb.connect(), Env(), ExecutionContext(), objective=""), []

    class HTTP(requests.Session):
        def request(self, method, url, **kwargs):
            requested.append(url.removeprefix(SITE))
            response = requests.Response()
            response.url, response.status_code, response.encoding = url, 200, "utf-8"
            response._content = PAGES[requested[-1]].encode()
            response.headers["Content-Type"] = "text/html"
            return response

    runtime.session.http = HTTP()
    return lambda sql: runtime.execute(compile_agent_sql([sql], CATALOG)).data.to_pylist(), requested


def test_the_join_reads_every_page_of_the_tag_and_each_author_once(engine):
    run, requested = engine
    rows = run("""
        WITH tagged AS (SELECT author_page_url FROM quotes WHERE tag = 'sea'),
             people AS (SELECT author_page_url, name, born FROM authors
                        WHERE author_page_url IN (SELECT author_page_url FROM tagged))
        SELECT name, CAST(born AS TEXT) AS born, count(*) AS quotes FROM tagged JOIN people USING (author_page_url)
        WHERE born < DATE '1900-01-01' GROUP BY ALL ORDER BY born""")
    assert rows == [{"name": "Cy Older", "born": "1775-12-16", "quotes": 1},
                    {"name": "Ann Old", "born": "1860-05-09", "quotes": 2}]
    assert sorted(requested) == sorted(path for path in PAGES if path != "/tag/nothing/")


def test_a_tag_without_quotes_is_an_empty_result_and_not_a_failed_read(engine):
    run, _ = engine
    with pytest.raises(RepairableEmpty):
        run("SELECT quote FROM quotes WHERE tag = 'nothing'")
