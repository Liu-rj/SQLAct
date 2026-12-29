"""Wikipedia read scripts against a fake Kiwix mirror: search results in rank order, an article's lead, infobox and
text, and its sections with their exact headings (article pages say only 'text/html' but are UTF-8), with a line per
paragraph, list item and table row."""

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
from sqlact.sql.endpoint_executor import EndpointSession
from sqlact.sql.read_planner import plan_read
from sqlact.sql.relational import replay_read
from runner_utils.llm_config import LLMConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_exploration_config("table_specs/wikipedia_config.json")
BASE = CONFIG["base_url"]
ARTICLE = f"{BASE}/wikipedia_en_all_maxi_2022-05/A/Ada_Lovelace"

SEARCH = """<div class="header">Results 1-2 of 2 for "Ada Lovelace"</div><div class="results"><ul>
<li><a href="/wikipedia_en_all_maxi_2022-05/A/Ada_Lovelace_Day">Ada Lovelace Day</a><cite>...a day of the year...</cite>
<div class="informations">1,204 words</div></li>
<li><a href="/wikipedia_en_all_maxi_2022-05/A/Ada_Lovelace">Ada Lovelace</a><cite>...an English mathematician...</cite>
<div class="informations">12,345 words</div></li></ul></div>"""
PAGE = """<div id="mw-content-text"><h1 class="section-heading"><span class="mw-headline">Ada Lovelace</span></h1>
<div id="mf-section-0"><div class="hatnote">For the film, see elsewhere.</div>
<table class="infobox"><tr><th>Born</th><td>10 December 1815<br>London</td></tr><tr><th>Known for</th><td>Notes on the
<i>Analytical Engine</i></td></tr></table>
<p><b>Ada Lovelace</b> was an English mathematician<span class="mw-ref reference"><a>[1]</a></span> (1815–1852).</p></div>
<details data-level="2"><summary class="section-heading"><h2 id="Life">Life</h2></summary>
  <details data-level="3"><summary class="section-heading"><h3>1815–1835: Childhood</h3></summary><p>Early years.</p></details>
  <details data-level="3"><summary class="section-heading"><h3>1835–1852: Marriage</h3></summary><p>Later years.</p></details>
</details>
<details data-level="2"><summary class="section-heading"><h2>Work</h2></summary><p>Her notes, <i>Sketch</i>, appeared.</p>
<ul><li>Note G</li></ul></details></div>"""

FILMS = f"{BASE}/wikipedia_en_all_maxi_2022-05/A/Films"
FILMS_PAGE = """<div id="mw-content-text"><div id="mf-section-0"><p>First paragraph.</p><p>Second paragraph.</p></div>
<details data-level="2"><summary class="section-heading"><h2>Film</h2></summary><p>Feature films:</p>
<table class="wikitable"><tr><th rowspan="2">Year</th><th rowspan="2">Title</th><th colspan="2">Credited as</th></tr>
<tr><th>Director</th><th>Writer</th></tr>
<tr><td rowspan="2">2014</td><td><i>Interstellar</i></td><td>Yes</td><td>Yes<sup class="mw-ref reference">[3]</sup></td></tr>
<tr><td><i>Transcendence</i></td><td colspan="2">Executive producer</td></tr></table>
<ul><li>Shorts<ul><li>Doodlebug</li></ul></li><li>Documentaries</li></ul></details></div>"""


def respond(url, params):
    path = urlsplit(url).path
    if path == "/search":
        assert params["content"] == "wikipedia_en_all_maxi_2022-05" and params["pageLength"] == 25
        return 200, SEARCH if params["pattern"] == "Ada Lovelace" else '<div class="results"><ul></ul></div>'
    if url == ARTICLE:
        return 200, PAGE
    if url == FILMS:
        return 200, FILMS_PAGE
    return 404, "Not found"


def read(table, sql):
    catalog, conn = Catalog(deepcopy(CONFIG)), duckdb.connect()
    plan = plan_read(table, sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    session = EndpointSession(BASE, None)

    class HTTP:
        def request(self, method, url, params=None, **kwargs):
            assert method == "GET"
            response = requests.Response()
            response.url, (response.status_code, text) = url, respond(url, dict(params or {}))
            response._content = text.encode("utf-8")
            response.headers["Content-Type"] = "text/html"
            response.encoding = "ISO-8859-1"  # what requests assumes for text/html without a charset
            return response

    session.http = HTTP()
    outcome = EndpointReader(ExecutionContext(read_only=True)).execute_read(plan, catalog, conn, session)
    assert outcome.status == "complete"
    rows = replay_read(conn, plan, outcome.relation).data.to_pylist()
    conn.close()
    return rows




def test_search_results_are_in_rank_order_with_their_urls_and_lengths():
    rows = read("articles", "SELECT query, result_rank, title, page_url, word_count FROM articles "
                "WHERE query IN ('Ada Lovelace', 'Nothing here') ORDER BY result_rank")
    assert rows == [
        {"query": "Ada Lovelace", "result_rank": 1, "title": "Ada Lovelace Day",
         "page_url": f"{BASE}/wikipedia_en_all_maxi_2022-05/A/Ada_Lovelace_Day", "word_count": 1204},
        {"query": "Ada Lovelace", "result_rank": 2, "title": "Ada Lovelace", "page_url": ARTICLE, "word_count": 12345},
    ]


def test_an_article_has_its_lead_infobox_and_text_without_reference_marks():
    [row] = read("article_details", f"SELECT title, summary, infobox, content FROM article_details WHERE page_url = '{ARTICLE}'")
    assert row["title"] == "Ada Lovelace"
    assert row["summary"] == "Ada Lovelace was an English mathematician (1815–1852)."
    assert row["infobox"] == "Born: 10 December 1815 London\nKnown for: Notes on the Analytical Engine"
    assert row["content"].startswith("Ada Lovelace was") and "1835–1852: Marriage\nLater years." in row["content"]


def test_sections_keep_their_headings_order_and_parent_section():
    rows = read("article_sections", f"SELECT section_rank, level, heading, parent_heading, text FROM article_sections "
                f"WHERE page_url = '{ARTICLE}' ORDER BY section_rank")
    assert [(r["section_rank"], r["level"], r["heading"], r["parent_heading"]) for r in rows] == [
        (0, 1, None, None), (1, 2, "Life", None), (2, 3, "1815–1835: Childhood", "Life"),
        (3, 3, "1835–1852: Marriage", "Life"), (4, 2, "Work", None)]
    assert rows[1]["text"] is None and rows[4]["text"] == "Her notes, Sketch, appeared.\n- Note G"


def test_tables_read_a_row_per_line_with_merged_cells_repeated_and_lists_an_item_per_line():
    rows = read("article_sections", f"SELECT section_rank, text FROM article_sections WHERE page_url = '{FILMS}' "
                "ORDER BY section_rank")
    assert [r["text"] for r in rows] == [
        "First paragraph.\nSecond paragraph.",
        "Feature films:\n"
        "Year | Title | Credited as | Credited as\n"
        "Year | Title | Director | Writer\n"
        "2014 | Interstellar | Yes | Yes\n"
        "2014 | Transcendence | Executive producer | Executive producer\n"
        "- Shorts\n"
        "  - Doodlebug\n"
        "- Documentaries"]
    [article] = read("article_details", f"SELECT content FROM article_details WHERE page_url = '{FILMS}'")
    assert "Film\nFeature films:\nYear | Title | Credited as | Credited as\n" in article["content"]


def test_a_missing_article_has_no_rows():
    assert read("article_details", f"SELECT title FROM article_details WHERE page_url = '{BASE}/wikipedia_en_all_maxi_2022-05/A/Nope'") == []
