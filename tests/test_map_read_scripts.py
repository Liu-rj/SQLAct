"""Map read scripts: Nominatim places, OSRM routes and directions pages, run through the endpoint agent on a fake site."""

from copy import deepcopy
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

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
from sqlact.sql.table_scripts import load_script
from runner_utils.llm_config import LLMConfig

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_exploration_config("table_specs/map_config.json")
LIBRARY = CONFIG["script_libraries"]
PLACES = {
    "Hunt Library Pittsburgh": [{
        "osm_type": "way", "osm_id": 27574204, "lat": "40.441111", "lon": "-79.94374",
        "display_name": "Hunt Library, 4909, Frew Street, Squirrel Hill North, Pittsburgh, Allegheny County, 15213, "
                        "United States",
        "category": "amenity", "type": "library", "namedetails": {"name": "Hunt Library"},
        "address": {"amenity": "Hunt Library", "house_number": "4909", "road": "Frew Street",
                    "neighbourhood": "Squirrel Hill North", "city": "Pittsburgh", "county": "Allegheny County",
                    "postcode": "15213", "country": "United States"},
        "extratags": {"opening_hours": "Mo-Su 00:00+", "contact:phone": "+1 412 268 2444"},
    }],
    "cafes near Hunt Library": [
        {"osm_type": "node", "osm_id": 1, "lat": "40.4511", "lon": "-79.9344", "display_name": "Cappy's Cafe, Shadyside",
         "category": "amenity", "type": "cafe", "namedetails": {"name": "Cappy's Cafe"},
         "address": {"town": "Shadyside Town"}, "extratags": {}},
        {"osm_type": "node", "osm_id": 2, "lat": "40.4411", "lon": "-79.9439",
         "display_name": "Corner Coffee & Tea, 4909, Frew Street", "category": "amenity", "type": "cafe",
         "address": {}, "extratags": {"brand": "Corner"}},
    ],
}
# OSRM answers per destination longitude: (distance m, duration s), or None for no route.
ROUTES = {-79.95: (748.4, 780.0), -79.9: (1659.7, 5700.0), -80.2: (12345.0, 3599.0), -79.0: None}


def place(osm_id, lat, lon, name):
    return {"osm_type": "node", "osm_id": osm_id, "lat": str(lat), "lon": str(lon), "display_name": name,
            "category": "amenity", "type": "cafe", "namedetails": {"name": name}, "address": {}, "extratags": {}}


def bounded(params):
    """A bounded search: the places of the query inside the viewbox, at most 50 (the geocoder's cap)."""
    west, north, east, south = (float(value) for value in params["viewbox"].split(","))
    if params["q"] == "Starbucks":
        # About 0.5 km, 1.4 km and 2.6 km (inside the box's corner, outside a 2 km radius) from (40.44, -79.94).
        found = [place(3, 40.4568, -79.9165, "Starbucks far"), place(2, 40.449, -79.951, "Starbucks mid"),
                 place(1, 40.4445, -79.9394, "Starbucks near")]
    else:
        # 60 cafes on a grid around the point: the whole box answers only the cap.
        found = [place(100 + i, 40.43 + (i // 10) * 0.004, -79.955 + (i % 10) * 0.003, f"Cafe {i}") for i in range(60)]
    inside = [p for p in found if south <= float(p["lat"]) <= north and west <= float(p["lon"]) <= east]
    return inside[:50]


def respond(url, params):
    split = urlsplit(url)
    if split.port == 8085 and params.get("bounded") == 1:
        return 200, json.dumps(bounded(params))
    if split.port == 8085:
        assert params["format"] == "jsonv2" and params["extratags"] == 1 and params["namedetails"] == 1
        return 200, json.dumps(PLACES.get(params["q"], []))
    if split.port == 3000:
        return 200, "<html><div id='sidebar_content'></div></html>"
    points = [float(value) for pair in split.path.rsplit("/", 1)[1].split(";") for value in pair.split(",")]
    route = ROUTES[points[2]]
    if route is None:
        return 400, json.dumps({"code": "NoRoute", "message": "Impossible route between points"})
    return 200, json.dumps({"code": "Ok", "routes": [{"distance": route[0], "duration": route[1]}]})


def read(table, sql):
    catalog, conn = Catalog(deepcopy(CONFIG)), duckdb.connect()
    plan = plan_read(table, sqlglot.parse_one(sql, read="duckdb"), catalog, conn)
    session = EndpointSession(CONFIG["base_url"], None)
    seen = []

    class HTTP:
        def request(self, method, url, params=None, **kwargs):
            assert method == "GET"
            params = dict(params or {})
            seen.append((urlsplit(url).netloc, urlsplit(url).path, params))
            response = requests.Response()
            response.url = url + ("?" + urlencode(params) if params else "")
            response.status_code, text = respond(url, params)
            response._content = text.encode()
            return response

    session.http = HTTP()
    outcome = EndpointReader(ExecutionContext(read_only=True)).execute_read(plan, catalog, conn, session)
    rows = replay_read(conn, plan, outcome.relation).data.to_pylist() if outcome.status == "complete" else None
    conn.close()
    return rows, seen




def test_places_are_nominatim_results_in_rank_order_with_address_parts_and_tags():
    rows, seen = read("map_places", "SELECT query, result_rank, name, road, city, phone, opening_hours, osm_id, "
                      "search_page_url FROM map_places WHERE query = 'Hunt Library Pittsburgh'")
    assert rows == [{
        "query": "Hunt Library Pittsburgh", "result_rank": 1, "name": "Hunt Library", "road": "Frew Street",
        "city": "Pittsburgh", "phone": "+1 412 268 2444", "opening_hours": "Mo-Su 00:00+", "osm_id": "way/27574204",
        "search_page_url": "http://map.invalid:3000/search?query=Hunt%20Library%20Pittsburgh",
    }]
    assert seen[0][:2] == ("map.invalid:8085", "/search")


def test_several_phrasings_are_read_at_once_and_a_query_without_results_has_no_rows():
    rows, seen = read("map_places", "SELECT query, result_rank, name, city, brand FROM map_places "
                      "WHERE query IN ('cafes near Hunt Library', 'Hunt Library CMU') ORDER BY query, result_rank")
    assert rows == [
        {"query": "cafes near Hunt Library", "result_rank": 1, "name": "Cappy's Cafe", "city": "Shadyside Town",
         "brand": None},
        {"query": "cafes near Hunt Library", "result_rank": 2, "name": None, "city": None, "brand": "Corner"},
    ]
    assert sorted(params["q"] for _host, _path, params in seen) == ["Hunt Library CMU", "cafes near Hunt Library"]


def test_routes_are_requested_per_coordinate_pair_from_the_mode_engine():
    rows, seen = read("map_foot_routes", "SELECT to_longitude, distance_m, distance_text, duration_minutes, "
                      "duration_text FROM map_foot_routes WHERE (from_latitude, from_longitude, to_latitude, "
                      "to_longitude) IN ((40.44, -79.94, 40.45, -79.95), (40.44, -79.94, 40.46, -79.9), "
                      "(40.44, -79.94, 40.5, -80.2), (40.44, -79.94, 41.0, -79.0)) ORDER BY to_longitude")
    assert rows == [
        {"to_longitude": -80.2, "distance_m": 12345.0, "distance_text": "12km", "duration_minutes": 60,
         "duration_text": "1h 0min"},
        {"to_longitude": -79.95, "distance_m": 748.4, "distance_text": "748m", "duration_minutes": 13,
         "duration_text": "13min"},
        {"to_longitude": -79.9, "distance_m": 1659.7, "distance_text": "1.7km", "duration_minutes": 95,
         "duration_text": "1h 35min"},
        # OSRM answers 400 NoRoute when no route joins the points.
        {"to_longitude": -79.0, "distance_m": None, "distance_text": None, "duration_minutes": None,
         "duration_text": None},
    ]
    assert {host for host, _path, _params in seen} == {"map.invalid:5002"}
    assert ("map.invalid:5002", "/route/v1/driving/-79.94,40.44;-79.95,40.45", {"overview": "false"}) in seen


def test_route_texts_round_like_the_directions_panel():
    script = CONFIG["tables"]["map_car_routes"]["endpoint_read"]["script"]
    helpers = load_script(script, LIBRARY).__globals__
    distance, duration = helpers["distance_text"], helpers["duration_text"]
    assert [distance(m) for m in (999.4, 999.5, 1250.0, 9949.0, 9950.0, 10500.0)] == [
        "999m", "1000m", "1.3km", "9.9km", "9.9km", "11km"]
    assert [duration(s) for s in (29.0, 30.0, 3570.0, 20820.0)] == ["0min", "1min", "1h 0min", "5h 47min"]


def test_a_directions_page_fills_both_endpoints_and_selects_the_mode_engine():
    rows, seen = read("map_directions_pages", "SELECT directions_page_url FROM map_directions_pages "
                      "WHERE mode = 'foot' AND route_from = 'Hunt Library, Pittsburgh' AND route_to = 'A & B'")
    url = rows[0]["directions_page_url"]
    assert url.startswith("http://map.invalid:3000/directions?")
    assert parse_qs(urlsplit(url).query) == {"engine": ["fossgis_osrm_foot"], "from": ["Hunt Library, Pittsburgh"],
                                             "to": ["A & B"]}
    assert "%20" in url and "+" not in url
    assert seen[0][:2] == ("map.invalid:3000", "/directions")


def test_nearby_places_are_the_bounded_search_nearest_first_within_the_radius():
    rows, seen = read("map_places_nearby", "SELECT result_rank, name, distance_m FROM map_places_nearby "
                      "WHERE query = 'Starbucks' AND near_latitude = 40.44 AND near_longitude = -79.94 "
                      "AND radius_km = 2 ORDER BY result_rank")
    assert [(row["result_rank"], row["name"]) for row in rows] == [(1, "Starbucks near"), (2, "Starbucks mid")]
    assert 400 < rows[0]["distance_m"] < 600 and 1300 < rows[1]["distance_m"] < 1500
    (host, path, params), = seen
    assert (host, path, params["bounded"]) == ("map.invalid:8085", "/search", 1)
    west, north, east, south = (float(value) for value in params["viewbox"].split(","))
    assert west < -79.94 < east and south < 40.44 < north


def test_a_bounded_search_at_the_result_cap_is_searched_again_in_quarters():
    rows, seen = read("map_places_nearby", "SELECT name FROM map_places_nearby WHERE query = 'cafe' "
                      "AND near_latitude = 40.45 AND near_longitude = -79.94 AND radius_km = 5")
    # The whole box answers its first 50 cafes; its quarters answer the other ten.
    assert len(rows) == 60 and len({row["name"] for row in rows}) == 60
    assert len(seen) == 5
