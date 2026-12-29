"""Carries out the model's actions in the task's browser. Runs inside the sandbox.

The runner's Chromium (signed in, with the start pages open) is attached over CDP with Playwright. This module
maps the OpenAI `computer` tool's actions to Playwright mouse and keyboard input, the way OpenAI's integration
guide does (developers.openai.com/api/docs/guides/tools-computer-use-integration, "Implement action handlers",
the modifier-aware Playwright handler), and adds what a page screenshot cannot give the model:

- the browser's own controls (address bar, back and forward, tabs), offered to the model as functions;
- page dialogs (alert, confirm, prompt), which a screenshot never shows: page_shim.js answers them as a user
  pressing OK would, and their text is reported to the model as a browser notice;
- drop-down lists, which headless Chromium paints outside the page: page_shim.js draws them in the page.

Four properties of the runner's browser shape the code:
- The task's tabs live in a browser context that the runner's own connection created. This connection sees those tabs,
  but a tab it opens the usual way would land in the browser's default context, without the task's login and
  viewport. New tabs are therefore created in the start tab's context through CDP (Target.createTarget).
- The runner starts Chromium with its back/forward cache on, and Playwright's go_back() never returns for a page
  restored from that cache. History moves go through CDP (Page.navigateToHistoryEntry) instead.
- The runner's connection dismisses a native dialog on any tab it has no handler for, before this one can answer.
- The task's viewport (e.g. 1440 x 900) is an emulation set by the runner's connection; the real window is
  smaller. A Playwright screenshot from this second connection captures with a clip, which makes Chromium replace
  and then drop that emulation: the page silently shrinks to the window. A capture without a clip leaves the
  emulation alone but shows only the window. So the window is resized once until its real size equals the
  viewport, and screenshots are captured through CDP without a clip.
"""

import base64
import json
import struct
import time
from pathlib import Path

SHIM = Path(__file__).with_name("page_shim.js")
DIALOG_MARK = "__computer_use_dialog__"
# OpenAI's key names (integration guide, normalize_key) -> Playwright's; looked up in upper case.
KEYS = {
    "ENTER": "Enter", "RETURN": "Enter", "ESC": "Escape", "ESCAPE": "Escape", "TAB": "Tab", "SPACE": "Space",
    "BACKSPACE": "Backspace", "DELETE": "Delete", "DEL": "Delete", "HOME": "Home", "END": "End",
    "PAGEUP": "PageUp", "PAGEDOWN": "PageDown", "UP": "ArrowUp", "DOWN": "ArrowDown", "LEFT": "ArrowLeft",
    "RIGHT": "ArrowRight", "ARROWUP": "ArrowUp", "ARROWDOWN": "ArrowDown", "ARROWLEFT": "ArrowLeft",
    "ARROWRIGHT": "ArrowRight", "CTRL": "Control", "CONTROL": "Control", "SHIFT": "Shift", "OPTION": "Alt",
    "ALT": "Alt", "META": "Meta", "CMD": "Meta", "COMMAND": "Meta", "SUPER": "Meta", "WIN": "Meta",
    "INSERT": "Insert", "CAPSLOCK": "CapsLock",
    **{f"F{n}": f"F{n}" for n in range(1, 13)},
}
BUTTONS = {"left": "left", "right": "right", "wheel": "middle", "middle": "middle"}
WAIT_SECONDS = 2  # the guide's handler sleeps 2 s on a wait action

FUNCTIONS = [
    {"name": "open_url", "description": "Load a URL in the current tab, as if typed into the address bar.",
     "parameters": {"url": {"type": "string", "description": "The full URL, starting with http:// or https://."}}},
    {"name": "go_back", "description": "Go back one page in the current tab's history (the browser's Back button).",
     "parameters": {}},
    {"name": "go_forward", "description": "Go forward one page in the current tab's history.", "parameters": {}},
    {"name": "list_tabs", "description": "List the open tabs: index, title and URL of each; the current tab is marked.",
     "parameters": {}},
    {"name": "switch_tab", "description": "Make another open tab the current tab.",
     "parameters": {"index": {"type": "integer", "description": "The tab's index from list_tabs (0 is the first tab)."}}},
    {"name": "open_tab", "description": "Open a new tab with a URL; it becomes the current tab.",
     "parameters": {"url": {"type": "string", "description": "The full URL, starting with http:// or https://."}}},
    {"name": "close_tab", "description": "Close an open tab. The last remaining tab cannot be closed.",
     "parameters": {"index": {"type": "integer", "description": "The tab's index from list_tabs."}}},
]


def function_tools():
    """The browser-control functions as Responses API function tools."""
    return [{"type": "function", "name": f["name"], "description": f["description"], "strict": True,
             "parameters": {"type": "object", "properties": f["parameters"], "required": list(f["parameters"]),
                            "additionalProperties": False}} for f in FUNCTIONS]


def normalize_key(key):
    key = str(key)
    return KEYS.get(key.upper(), key)


def target_info(page):
    session = page.context.new_cdp_session(page)
    try:
        return session.send("Target.getTargetInfo")["targetInfo"]
    finally:
        session.detach()


def target_id(page):
    return target_info(page)["targetId"]


def png_size(png):
    return struct.unpack(">II", png[16:24])


class Browser:
    def __init__(self, playwright, cdp_url, initial_target_id, settle_ms=500, select_shim=True, accept_dialogs=True,
                 navigation_timeout_ms=30000, start_urls=()):
        self.settle_ms = settle_ms
        self.navigation_timeout_ms = navigation_timeout_ms
        self.notices = []      # text for the model: what a visible browser would have shown
        self.dialogs = []      # every page dialog of the task
        self._quiet = False    # True while open_tab creates a tab itself
        self._sessions = {}    # page -> its CDP session, for captures
        self.browser = playwright.chromium.connect_over_cdp(cdp_url)
        self.page = None
        for context in self.browser.contexts:
            for page in context.pages:
                info = target_info(page)
                if info["targetId"] == initial_target_id:
                    self.context, self.page, self.browser_context_id = context, page, info.get("browserContextId")
        if self.page is None:
            raise RuntimeError("The task's start tab was not found over CDP")
        # The size every screenshot must have: the viewport the runner gave the task's tabs.
        self.size = tuple(self.page.evaluate("[window.innerWidth, window.innerHeight]"))
        script = SHIM.read_text() if (select_shim or accept_dialogs) else None
        if script and accept_dialogs:
            script = "window.__computerUseAcceptDialogs = true;\n" + script
        if script and not select_shim:
            script = "window.__computerUseSelectShim = 'off';\n" + script
        self.shim = script
        if self.shim:
            self.context.add_init_script(self.shim)
        for page in self.context.pages:
            self._adopt(page)
            if self.shim:
                for frame in page.frames:
                    try:
                        frame.evaluate(self.shim)
                    except Exception:
                        pass  # a frame mid-navigation gets the script from add_init_script
        # Tab order as a browser's tab strip has it: the start tabs in the task's order (the first is current),
        # then tabs in the order they open. Playwright lists the tabs it found on attaching in no fixed order.
        def start_rank(page):
            if page is self.page:
                return -1
            return next((i for i, url in enumerate(start_urls) if page.url.rstrip("/") == url.rstrip("/")),
                        len(start_urls))
        self._tabs = sorted(self.context.pages, key=start_rank)
        self.context.on("page", self._new_page)
        self.page.bring_to_front()

    # --- pages, tabs, dialogs -------------------------------------------------------------------------------

    def _adopt(self, page):
        page.on("dialog", self._native_dialog)
        page.on("console", self._console)

    def _new_page(self, page):
        self._adopt(page)
        self._tabs.append(page)
        if self._quiet:
            return
        # A link or script opened a tab: a browser shows it in front.
        self.page = page
        self._front(page)
        self.notices.append("A new tab opened and is now the current tab. " + self._tab_summary())

    def _console(self, message):
        """page_shim.js reports the dialogs it answered through marked console messages."""
        try:
            text = message.text
            if not text.startswith(DIALOG_MARK):
                return
            dialog = json.loads(text[len(DIALOG_MARK):])
        except Exception:
            return
        self._record_dialog(dialog.get("type"), dialog.get("message") or "", "accepted (OK)")

    def _native_dialog(self, dialog):
        """A dialog page_shim.js does not cover (leaving a page with unsaved changes, or the shim off)."""
        kind, message = dialog.type, dialog.message
        try:
            dialog.accept()
            outcome = "accepted (OK)"
        except Exception:
            outcome = "answered by the browser"
        self._record_dialog(kind, message, outcome)

    def _record_dialog(self, kind, message, outcome):
        self.dialogs.append({"type": kind, "message": message, "outcome": outcome, "at_unix": time.time()})
        self.notices.append(f'The page showed a {kind} dialog with the text "{message[:500]}". It was {outcome}.')

    def pages(self):
        """The open tabs, in tab-strip order."""
        self._tabs = [page for page in self._tabs if not page.is_closed()]
        self._tabs += [page for page in self.context.pages if not page.is_closed() and page not in self._tabs]
        return list(self._tabs)

    def current(self):
        """The current tab; if it was closed, the most recently opened one that is left."""
        if self.page is None or self.page.is_closed():
            remaining = self.pages()
            if not remaining:
                raise RuntimeError("No open tab is left")
            self.page = remaining[-1]
            self._front(self.page)
            self.notices.append("The current tab was closed. " + self._tab_summary())
        return self.page

    @staticmethod
    def _front(page):
        try:
            page.bring_to_front()  # a tab in the background does not paint
        except Exception:
            pass

    def _title(self, page):
        try:
            return page.title()
        except Exception:
            return ""

    def _tab_summary(self):
        pages = self.pages()
        page = self.current()
        return (f"Current tab: index {pages.index(page)} ({len(pages)} open), "
                f"\"{self._title(page)[:120]}\", {page.url}")

    def tabs_text(self):
        current = self.current()
        lines = [f"{'*' if page is current else ' '} {index}: \"{self._title(page)[:120]}\" {page.url}"
                 for index, page in enumerate(self.pages())]
        return "Open tabs (* = current):\n" + "\n".join(lines)

    def drain_notices(self):
        notices, self.notices = self.notices, []
        return notices

    # --- observation ----------------------------------------------------------------------------------------

    def pause(self, milliseconds):
        """Wait while Playwright keeps handling the browser's events (new tabs, dialogs, console)."""
        try:
            self.current().wait_for_timeout(milliseconds)
        except Exception:
            time.sleep(milliseconds / 1000)

    def settle(self, load_timeout=5.0):
        """Give the page a moment after input: a fixed pause, then, if a document is loading, until it has loaded
        (up to load_timeout seconds). The model has a wait action for anything slower."""
        self.pause(self.settle_ms)
        end = time.monotonic() + load_timeout
        while time.monotonic() < end:
            try:
                if self.current().evaluate("document.readyState") == "complete":
                    return
            except Exception:
                pass  # the document is changing under us
            self.pause(100)

    def _session(self, page, fresh=False):
        if fresh or page not in self._sessions:
            self._sessions[page] = page.context.new_cdp_session(page)
        return self._sessions[page]

    def _capture(self, page):
        """The page's window as a PNG, through CDP and without a clip (see the module's notes)."""
        try:
            data = self._session(page).send("Page.captureScreenshot", {"format": "png"})
        except Exception:
            data = self._session(page, fresh=True).send("Page.captureScreenshot", {"format": "png"})
        return base64.b64decode(data["data"])

    def _fit_window(self, page, got):
        """Grow or shrink the page's window by what its capture is off from the task's viewport."""
        session = self._session(page)
        window = session.send("Browser.getWindowForTarget")
        bounds = window["bounds"]
        session.send("Browser.setWindowBounds", {"windowId": window["windowId"], "bounds": {
            "width": bounds["width"] + self.size[0] - got[0], "height": bounds["height"] + self.size[1] - got[1]}})

    def screenshot(self):
        """A PNG of the current tab at the task's viewport size."""
        last = None
        for _ in range(12):
            try:
                page = self.current()
                png = self._capture(page)
                got = png_size(png)
                if got == self.size:
                    return png
                last = f"size {got} instead of {self.size}"
                self._fit_window(page, got)  # once per window: a tab's first capture
            except Exception as exc:  # a navigation in flight, or the tab just closed
                last = exc
            self.pause(250)
        raise RuntimeError(f"Screenshot failed: {last}")

    def screenshot_url(self):
        return "data:image/png;base64," + base64.b64encode(self.screenshot()).decode()

    def final_target_id(self):
        return target_id(self.current())

    def finish(self):
        """Leave the current tab in front, with no drop-down list drawn in any page, for the evaluation."""
        self.close_page_lists()
        self._front(self.current())

    def close_page_lists(self):
        for page in self.pages():
            for frame in page.frames:
                try:
                    frame.evaluate("document.querySelectorAll('[data-computer-use-select-list]').forEach(e => e.remove())")
                except Exception:
                    pass

    # --- the computer tool's actions (OpenAI's modifier-aware Playwright handler) -----------------------------

    def _with_modifiers(self, page, keys, callback):
        pressed = []
        try:
            for key in [normalize_key(k) for k in (keys or [])]:
                page.keyboard.down(key)
                pressed.append(key)
            callback()
        finally:
            for key in reversed(pressed):
                page.keyboard.up(key)

    def act(self, action):
        """Execute one action of a computer_call. Raises on an action this driver cannot perform."""
        page = self.current()
        kind = action.get("type")
        keys = action.get("keys")
        if kind == "click":
            button = action.get("button") or "left"
            if button in ("back", "forward"):  # mouse side buttons: the browser's history
                self._history(-1 if button == "back" else 1)
                return
            if button not in BUTTONS:
                raise ValueError(f"Unsupported mouse button: {button}")
            self._with_modifiers(page, keys, lambda: page.mouse.click(action["x"], action["y"], button=BUTTONS[button]))
        elif kind == "double_click":
            self._with_modifiers(page, keys, lambda: page.mouse.dblclick(action["x"], action["y"]))
        elif kind == "drag":
            path = [(point["x"], point["y"]) if isinstance(point, dict) else tuple(point) for point in action["path"]]
            if len(path) < 2:
                raise ValueError("drag action requires at least two path points")

            def drag():
                page.mouse.move(*path[0])
                page.mouse.down()
                for point in path[1:]:
                    page.mouse.move(*point)
                page.mouse.up()
            self._with_modifiers(page, keys, drag)
        elif kind == "move":
            self._with_modifiers(page, keys, lambda: page.mouse.move(action["x"], action["y"]))
        elif kind == "scroll":
            def scroll():
                page.mouse.move(action["x"], action["y"])
                page.mouse.wheel(action.get("scroll_x") or 0, action.get("scroll_y") or 0)
            self._with_modifiers(page, keys, scroll)
        elif kind == "keypress":
            page.keyboard.press("+".join(normalize_key(key) for key in action["keys"]))
        elif kind == "type":
            page.keyboard.type(action["text"])
        elif kind == "wait":
            self.pause(WAIT_SECONDS * 1000)
        elif kind == "screenshot":
            pass  # a screenshot follows every batch of actions
        else:
            raise ValueError(f"Unsupported action: {kind}")

    # --- the browser's own controls, as functions ---------------------------------------------------------------

    def call(self, name, arguments):
        """Run a browser-control function. Returns (text for the model, whether a screenshot should follow)."""
        if name == "list_tabs":
            return self.tabs_text(), False
        if name == "open_url":
            self._goto(self.current(), arguments["url"])
        elif name in ("go_back", "go_forward"):
            if not self._history(-1 if name == "go_back" else 1):
                which = "earlier" if name == "go_back" else "later"
                return f"There is no {which} page in this tab's history. " + self._tab_summary(), True
        elif name == "switch_tab":
            self.page = self._tab(arguments["index"])
            self._front(self.page)
        elif name == "open_tab":
            self._open_tab(arguments["url"])
        elif name == "close_tab":
            pages = self.pages()
            if len(pages) < 2:
                return "The last remaining tab cannot be closed. " + self._tab_summary(), False
            closing = self._tab(arguments["index"])
            was_current = closing is self.current()
            closing.close()
            if was_current:
                self.page = self.pages()[-1]
                self._front(self.page)
        else:
            raise ValueError(f"Unknown function: {name}")
        self.settle(load_timeout=self.navigation_timeout_ms / 1000 if name in ("open_tab", "go_back", "go_forward")
                    else 5.0)
        return self._tab_summary(), True

    @staticmethod
    def _check_url(url):
        if not isinstance(url, str) or not url.lower().startswith(("http://", "https://")):
            raise ValueError("The URL must start with http:// or https://")

    def _goto(self, page, url):
        self._check_url(url)
        page.goto(url, wait_until="domcontentloaded", timeout=self.navigation_timeout_ms)

    def _history(self, delta):
        """Move in the current tab's history through CDP. False when there is no such entry."""
        page = self.current()
        session = page.context.new_cdp_session(page)
        try:
            history = session.send("Page.getNavigationHistory")
            index = history["currentIndex"] + delta
            if not 0 <= index < len(history["entries"]):
                return False
            session.send("Page.navigateToHistoryEntry", {"entryId": history["entries"][index]["id"]})
        finally:
            session.detach()
        return True

    def _open_tab(self, url):
        """A new tab in the task's own browser context (its login and viewport), which becomes the current tab."""
        self._check_url(url)
        known = set(self.pages())
        session = self.browser.new_browser_cdp_session()
        self._quiet = True
        try:
            parameters = {"url": url}
            if self.browser_context_id:
                parameters["browserContextId"] = self.browser_context_id
            session.send("Target.createTarget", parameters)
            end = time.monotonic() + 10
            new = None
            while new is None and time.monotonic() < end:
                self.pause(100)
                new = next((page for page in self.pages() if page not in known), None)
        finally:
            self._quiet = False
            session.detach()
        if new is None:
            raise RuntimeError("The new tab did not open")
        self.page = new
        self._front(new)

    def _tab(self, index):
        pages = self.pages()
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(pages):
            raise ValueError(f"No tab {index}; open tabs are 0 to {len(pages) - 1}")
        return pages[index]
