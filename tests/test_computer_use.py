"""OpenAI's computer tool: the model loop, the token counts, and the browser driver on local pages. No model is called."""

import io
import json
import re
import subprocess
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import sync_playwright

from baselines.agent import load_config
from baselines.computer_use.agent import HERE, Agent, token_use

sys.path.insert(0, str(HERE))       # in the sandbox, these two are scripts and not a package
import browser_driver  # noqa: E402
import computer_task  # noqa: E402
from browser_driver import Browser, function_tools, normalize_key  # noqa: E402

PAGES = Path(__file__).parent / "fixtures/computer_use"
VIEWPORT = {"width": 1440, "height": 900}
SIZE = (1440, 900)


# ----- the prompt, the requests and the token counts

def test_the_prompt_asks_for_the_same_as_the_other_baselines(tmp_path, monkeypatch):
    def words(path):
        return " ".join(path.read_text().split())
    for sentence in (
            "Task: $intent Starting URLs: $start_urls Time available for your execution: $timeout seconds.",
            "Leave navigation tasks on the requested page.",
            "Your final response must contain your answer to the task. It is evaluated as-is.",
            "If the task is not achievable, explain this in the final response.", "Work only on the task website(s)."):
        assert sentence in words(HERE / "prompt.txt") and sentence in words(HERE.parent / "prompt.txt"), sentence
    monkeypatch.setenv("OPENAI_API_KEY", "secret-key")
    agent = Agent(load_config("computer_use"))
    prompt = agent.prompt(None, {"intent": "Find $5 items", "start_url": "http://a/ |AND| http://b/"}, None, 1200.0)
    assert "Task: Find $5 items" in prompt and '["http://a/", "http://b/"]' in prompt
    assert all(tool["name"] + "(" in prompt for tool in function_tools())
    assert agent.redact("HTTP 401 for key secret-key") == "HTTP 401 for key <redacted>"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        Agent(load_config("computer_use"))


def test_a_request_has_no_sampling_settings():
    body = computer_task.request_body({"name": "gpt-6.1-sol", "effort": "low", "max_output_tokens": 65536},
                                      [{"type": "computer"}], input="task")
    assert body == {"model": "gpt-6.1-sol", "tools": [{"type": "computer"}], "max_output_tokens": 65536,
                    "parallel_tool_calls": False, "input": "task", "reasoning": {"effort": "low"}}


def test_reading_a_response():
    response = {"status": "completed", "output": [
        {"type": "reasoning", "summary": []},
        {"type": "message", "content": [{"type": "output_text", "text": " 42 "}]},
        {"type": "computer_call", "call_id": "c1", "actions": [{"type": "screenshot"}]},
        {"type": "function_call", "call_id": "f1", "name": "list_tabs", "arguments": "{}"}]}
    assert computer_task.message_text(response) == "42"
    assert [item["call_id"] for item in computer_task.tool_calls(response)] == ["c1", "f1"]
    computer_task.check_response(response)
    computer_task.check_response({"status": "incomplete", "output": response["output"]})    # its calls are complete
    for bad in ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []},
                {"status": "failed", "error": {"message": "boom"}, "output": []}):
        with pytest.raises(computer_task.ApiError):
            computer_task.check_response(bad)


def test_token_counts(tmp_path):
    usage = {"input_tokens": 10_000, "input_tokens_details": {"cached_tokens": 6_000, "cache_write_tokens": 3_000},
             "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 120}}
    file = tmp_path / "ledger.json"
    file.write_text(json.dumps({"requests": [
        {"model": "gpt-6.1-sol", "usage": usage, "started_at_unix": 2.0, "ended_at_unix": 3.0},
        {"started_at_unix": 3.0, "ended_at_unix": 3.1, "error": "rate limit"},
        {"model": "gpt-6.1-sol", "usage": usage, "started_at_unix": 4.0, "ended_at_unix": 5.5}]}))
    result = token_use(file)
    assert (result["llm_calls"], result["failed_requests"], result["usage_status"]) == (2, 1, "partial")
    assert (result["prompt_tokens"], result["cache_read_input_tokens"], result["cache_creation_input_tokens"],
            result["completion_tokens"], result["reasoning_tokens"]) == (20_000, 12_000, 6_000, 400, 240)
    assert result["cost_usd"] == pytest.approx(2 * (1_000 * 2 + 6_000 * 0.10 + 3_000 * 2.50 + 200 * 10) / 1e6)
    assert result["model_time_sec"] == pytest.approx(2.5)
    assert token_use(tmp_path / "missing.json")["usage_status"] == "unknown"


# ----- the browser driver

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(PAGES)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(scope="module")
def chromium(tmp_path_factory):
    """Chromium with the options of baselines/browser.py, without the sandbox and its proxy."""
    folder = tmp_path_factory.mktemp("chromium")
    log_path = folder / "browser.log"
    with sync_playwright() as pw:
        executable = pw.chromium.executable_path
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [executable, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
             "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
             f"--user-data-dir={folder / 'profile'}", "--no-first-run", "--no-default-browser-check",
             "--disable-background-networking", "--disable-component-update", "--disable-sync", "--no-proxy-server",
             "--disable-features=Translate,MediaRouter,AutofillServerCommunication,OptimizationHints", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=log, start_new_session=True)
    endpoint = None
    for _ in range(400):
        match = re.search(r"DevTools listening on (ws://[^\s]+)", log_path.read_text())
        if match:
            endpoint = match[1]
            break
        time.sleep(0.05)
    assert endpoint, log_path.read_text()[-500:]
    yield endpoint
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


@pytest.fixture
def session(chromium, site):
    """The runner's connection, with the task's start page, and the agent's driver on a second connection."""
    with sync_playwright() as pw:
        runner = pw.chromium.connect_over_cdp(chromium)
        cookie = {"name": "task_login", "value": "signed-in", "url": site}
        context = runner.new_context(viewport=VIEWPORT, device_scale_factor=1,
                                      storage_state={"cookies": [cookie], "origins": []})
        for other in runner.contexts:        # as TaskBrowser.open_start_pages does
            if other is not context:
                for stale in other.pages:
                    stale.close()
        page = context.new_page()
        page.goto(site + "/index.html")
        start = browser_driver.target_id(page)
        driver = Browser(pw, chromium, start, settle_ms=200)
        yield driver, page, site
        for other in context.pages:
            other.close()
        context.close()


def center(driver, selector):
    box = driver.current().locator(selector).bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def click(driver, selector, **extra):
    x, y = center(driver, selector)
    driver.act({"type": "click", "button": "left", "x": x, "y": y, **extra})
    driver.settle()


def text(driver, selector):
    return driver.current().locator(selector).inner_text()


def test_function_tools_are_strict_schemas():
    tools = function_tools()
    assert [t["name"] for t in tools] == ["open_url", "go_back", "go_forward", "list_tabs", "switch_tab",
                                         "open_tab", "close_tab"]
    for tool in tools:
        assert tool["type"] == "function" and tool["strict"] is True
        assert tool["parameters"]["additionalProperties"] is False
        assert tool["parameters"]["required"] == list(tool["parameters"]["properties"])


def test_key_names():
    assert normalize_key("CTRL") == "Control" and normalize_key("enter") == "Enter"
    assert normalize_key("a") == "a" and normalize_key("ArrowDown") == "ArrowDown" and normalize_key("F5") == "F5"


def test_type_click_and_page_load(session):
    driver, _, site = session
    click(driver, "#q")
    driver.act({"type": "type", "text": "lamp"})
    click(driver, "#go")
    assert driver.current().url == site + "/results.html?q=lamp"
    assert "LMP-4471" in text(driver, "#summary")
    assert driver.screenshot()[:8] == b"\x89PNG\r\n\x1a\n"


def test_keypress_submits_and_modifier_shortcut(session):
    driver, _, site = session
    click(driver, "#q")
    driver.act({"type": "type", "text": "chair and more"})
    driver.act({"type": "keypress", "keys": ["CTRL", "a"]})   # select all, then replace
    driver.act({"type": "type", "text": "chair"})
    driver.act({"type": "keypress", "keys": ["ENTER"]})
    driver.settle()
    assert "CHR-2093" in text(driver, "#summary")


def test_drop_down_list_is_drawn_in_the_page_and_clickable(session):
    driver, _, _ = session
    before = Image.open(io.BytesIO(driver.screenshot())).convert("RGB")
    click(driver, "#sort")
    page = driver.current()
    listbox = page.locator("[data-computer-use-select-list]")
    assert listbox.count() == 1
    box, control = listbox.bounding_box(), page.locator("#sort").bounding_box()
    assert abs(box["y"] - (control["y"] + control["height"])) < 2 and abs(box["x"] - control["x"]) < 2
    opened = Image.open(io.BytesIO(driver.screenshot())).convert("RGB")
    region = (int(box["x"]), int(box["y"]), int(box["x"] + box["width"]), int(box["y"] + box["height"]))
    assert ImageChops.difference(before.crop(region), opened.crop(region)).getbbox() is not None  # painted there
    rows = listbox.locator("[role=option]")
    assert rows.all_inner_texts() == ["Position", "Product Name", "Price", "Relevance", "Unavailable"]
    price = rows.nth(2).bounding_box()
    driver.act({"type": "click", "button": "left", "x": price["x"] + 20, "y": price["y"] + price["height"] / 2})
    driver.settle()
    assert text(driver, "#sorted") == "sorted by: price"           # the page's change handler ran
    assert page.locator("[data-computer-use-select-list]").count() == 0
    assert page.locator("#sort").evaluate("e => document.activeElement === e")


def test_drop_down_disabled_option_escape_and_outside_click(session):
    driver, _, _ = session
    page = driver.current()
    click(driver, "#sort")
    disabled = page.locator("[data-computer-use-select-list] [role=option]").nth(4).bounding_box()
    driver.act({"type": "click", "button": "left", "x": disabled["x"] + 20, "y": disabled["y"] + 5})
    assert text(driver, "#sorted") == "sorted by: position"
    assert page.locator("[data-computer-use-select-list]").count() == 1   # a disabled option keeps the list open
    driver.act({"type": "keypress", "keys": ["ESC"]})
    assert page.locator("[data-computer-use-select-list]").count() == 0
    click(driver, "#sort")
    click(driver, "h1")                                                   # a click elsewhere closes it
    assert page.locator("[data-computer-use-select-list]").count() == 0
    assert text(driver, "#sorted") == "sorted by: position"


def test_drop_down_keyboard(session):
    driver, _, _ = session
    page = driver.current()
    click(driver, "#sort")
    driver.act({"type": "keypress", "keys": ["DOWN"]})
    driver.act({"type": "keypress", "keys": ["DOWN"]})
    driver.act({"type": "keypress", "keys": ["ENTER"]})
    assert text(driver, "#sorted") == "sorted by: price"
    # With the list closed the control keeps Chromium's own keyboard behavior (type-ahead).
    driver.act({"type": "type", "text": "Rel"})
    assert text(driver, "#sorted") == "sorted by: relevance"
    driver.act({"type": "keypress", "keys": ["SPACE"]})                   # Space opens the list
    assert page.locator("[data-computer-use-select-list]").count() == 1
    driver.close_page_lists()
    assert page.locator("[data-computer-use-select-list]").count() == 0


def test_drop_down_after_navigation(session):
    driver, _, site = session
    driver.call("open_url", {"url": site + "/results.html?q=lamp"})
    driver.call("go_back", {})
    click(driver, "#sort")
    assert driver.current().locator("[data-computer-use-select-list]").count() == 1


def test_confirm_dialog_is_accepted_and_reported(session):
    driver, _, _ = session
    click(driver, "#delete")
    assert text(driver, "#deleted") == "item deleted"
    notices = driver.drain_notices()
    assert len(notices) == 1 and "confirm dialog" in notices[0] and "Delete this item for good?" in notices[0]
    assert "accepted" in notices[0]
    assert driver.dialogs[0]["type"] == "confirm" and driver.drain_notices() == []
    # alert and prompt are answered the same way, without a native dialog that would block the page
    answer = driver.current().evaluate("[alert('Saved.'), prompt('Your name?', 'Emma')]")
    driver.pause(200)
    assert answer == [None, "Emma"]
    assert [d["type"] for d in driver.dialogs] == ["confirm", "alert", "prompt"]


def test_new_tab_opened_by_the_page_becomes_current(session):
    driver, start_page, site = session
    click(driver, "#newtab")
    assert driver.current().url == site + "/page2.html"
    notices = driver.drain_notices()
    assert len(notices) == 1 and "new tab" in notices[0] and "page2.html" in notices[0]
    assert "000000187" in text(driver, "#order")
    assert driver.final_target_id() != browser_driver.target_id(start_page)
    assert browser_driver.png_size(driver.screenshot()) == SIZE
    listing, picture = driver.call("list_tabs", {})
    assert picture is False and "* 1:" in listing and "  0:" in listing and "Order page" in listing


def test_tab_and_history_functions(session):
    driver, start_page, site = session
    summary, picture = driver.call("open_tab", {"url": site + "/page2.html"})
    assert picture is True and "index 1 (2 open)" in summary and "Order page" in summary
    assert driver.drain_notices() == []                                    # no notice for a tab it opened itself
    # The new tab belongs to the task's browser context: its login cookie and its viewport.
    assert "task_login=signed-in" in driver.current().evaluate("document.cookie")
    assert browser_driver.png_size(driver.screenshot()) == SIZE
    driver.call("switch_tab", {"index": 0})
    assert driver.current().url == site + "/index.html"
    assert driver.final_target_id() == browser_driver.target_id(start_page)
    driver.call("open_url", {"url": site + "/results.html?q=lamp"})
    assert "LMP-4471" in text(driver, "#summary")
    driver.call("go_back", {})
    assert driver.current().url == site + "/index.html"
    driver.call("go_forward", {})
    assert driver.current().url.endswith("results.html?q=lamp")
    message, _ = driver.call("go_forward", {})
    assert "no later page" in message
    driver.call("close_tab", {"index": 1})
    assert len(driver.pages()) == 1
    message, picture = driver.call("close_tab", {"index": 0})
    assert "cannot be closed" in message and picture is False and len(driver.pages()) == 1
    with pytest.raises(ValueError):
        driver.call("switch_tab", {"index": 3})
    with pytest.raises(ValueError):
        driver.call("open_url", {"url": "file:///etc/passwd"})


def test_mouse_back_button_double_click_drag_and_scroll(session):
    driver, _, site = session
    x, y = center(driver, "#pad")
    driver.act({"type": "double_click", "x": x, "y": y, "keys": ["SHIFT"]})
    assert text(driver, "#padlog") == "pad: double-clicked with shift"
    driver.act({"type": "drag", "path": [{"x": x - 100, "y": y}, {"x": x - 40, "y": y}, {"x": x + 60, "y": y}]})
    assert text(driver, "#padlog") == "pad: dragged 160 px"
    assert not driver.current().locator("#footer").is_visible() or \
        driver.current().evaluate("document.getElementById('footer').getBoundingClientRect().top > innerHeight")
    driver.act({"type": "scroll", "x": 700, "y": 500, "scroll_x": 0, "scroll_y": 2000})
    driver.settle()
    assert driver.current().evaluate("document.getElementById('footer').getBoundingClientRect().top < innerHeight")
    driver.call("open_url", {"url": site + "/page2.html"})
    driver.act({"type": "click", "button": "back", "x": 10, "y": 10})
    driver.settle()
    assert driver.current().url == site + "/index.html"
    with pytest.raises(ValueError):
        driver.act({"type": "teleport"})
    driver.act({"type": "screenshot"})
    driver.act({"type": "move", "x": 5, "y": 5})


def test_start_tabs_keep_the_task_order(chromium, site):
    """Two start pages: the first start URL is tab 0 and current, in whatever order Playwright lists them."""
    with sync_playwright() as pw:
        runner = pw.chromium.connect_over_cdp(chromium)
        context = runner.new_context(viewport=VIEWPORT, device_scale_factor=1)
        urls = [site + "/index.html", site + "/page2.html"]
        pages = [context.new_page() for _ in urls]
        for page, url in zip(pages, urls):
            page.goto(url)
        try:
            for first in (0, 1):   # either start page may be the runner's first tab
                order = [urls[first], urls[1 - first]]
                driver = Browser(pw, chromium, browser_driver.target_id(pages[first]), settle_ms=100, start_urls=order)
                assert [page.url for page in driver.pages()] == order
                assert driver.current().url == order[0] and "* 0:" in driver.tabs_text()
                driver.browser.close()
        finally:
            for page in context.pages:
                page.close()
            context.close()


def test_screenshots_keep_the_task_viewport(session):
    """A clipped capture from a second connection drops the runner's viewport. These captures must not."""
    driver, runner_page, _ = session
    for _ in range(3):
        assert browser_driver.png_size(driver.screenshot()) == SIZE
        click(driver, "h1")
        assert driver.current().evaluate("[innerWidth, innerHeight]") == list(SIZE)
    assert runner_page.viewport_size == VIEWPORT
    assert browser_driver.png_size(runner_page.screenshot()) == SIZE      # for the results


def test_closed_current_tab_falls_back(session):
    driver, _, site = session
    driver.call("open_tab", {"url": site + "/page2.html"})
    driver.current().close()
    assert driver.current().url == site + "/index.html"
    assert any("closed" in notice for notice in driver.drain_notices())
