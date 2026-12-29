"""The browser of a task: Chromium in a sandbox of its own, signed in, with the task's start pages open.

The agent controls it from its sandbox through the DevTools protocol. The runner has a connection of its own, with which
it opens the start pages and grades the final page.
"""

import re
import subprocess
import time

from playwright.sync_api import sync_playwright

from baselines.agent import write_json
from runner_utils.sandbox.claude_cli import stop_process
from runner_utils.sandbox.egress import BLOCKED, PROXY_PORT


def page_target_id(page):
    session = page.context.new_cdp_session(page)
    try:
        return session.send("Target.getTargetInfo")["targetInfo"]["targetId"]
    finally:
        session.detach()


def select_page(browser, target_id=None):
    """The page with this target ID, or the only open page."""
    # A page the agent opened over its own connection joins this connection's page list only when a protocol round trip
    # delivers its event. Make one first.
    browser.new_browser_cdp_session().detach()
    pages = [page for context in browser.contexts for page in context.pages]
    if target_id:
        for page in pages:
            if page_target_id(page) == target_id:
                return page
        raise ValueError("The final page that the agent named is not open in the task's browser")
    if len(pages) != 1:
        raise ValueError(f"The agent named no final page, and {len(pages)} pages are open")
    return pages[0]


class TaskBrowser:
    def __init__(self, sandbox, artifact, viewport, timeout=30):
        self.sandbox, self.artifact, self.viewport, self.timeout = sandbox, artifact, viewport, timeout
        self.process = self.playwright = self.browser = self.log = None

    def __enter__(self):
        try:
            self.log = (self.artifact / "browser.log").open("w")
            self.process = subprocess.Popen(
                self.sandbox.command([
                    "/runtime/chromium/" + self.sandbox.chromium.name,
                    "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                    "--remote-debugging-address=127.0.0.1", f"--remote-debugging-port={self.sandbox.network.cdp_port}",
                    "--user-data-dir=/tmp/browser-profile", "--no-first-run",
                    "--no-default-browser-check", "--disable-background-networking",
                    "--disable-component-update", "--disable-sync", f"--proxy-server=http://127.0.0.1:{PROXY_PORT}",
                    # Autofill and page-load hints call Google from every page with a form.
                    "--disable-features=Translate,MediaRouter,AutofillServerCommunication,OptimizationHints",
                    "about:blank",
                ]),
                env=self.sandbox.environment(), stdout=subprocess.DEVNULL, stderr=self.log, start_new_session=True)
            deadline = time.monotonic() + self.timeout
            while True:
                log = (self.artifact / "browser.log").read_text()
                if match := re.search(r"DevTools listening on (ws://[^\s]+)", log):
                    self.endpoint = match[1]
                    break
                if self.process.poll() is not None:
                    raise RuntimeError("Chromium stopped in the sandbox: " + log[-2000:])
                if time.monotonic() > deadline:
                    raise RuntimeError("Chromium did not start in the sandbox: " + log[-2000:])
                time.sleep(0.05)
            self.playwright = sync_playwright().start()
            self.browser = self.playwright.chromium.connect_over_cdp(self.endpoint, timeout=self.timeout * 1000)
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        try:
            if self.playwright:
                self.playwright.stop()
        finally:
            if self.process:
                stop_process(self.process)
            if self.log:
                self.log.close()

    def crashed(self):
        return self.process.poll() is not None

    def check_isolation(self, secret_file):
        """Refuse to run a browser that can read files of this machine or load pages outside the allowlist."""
        page = self.browser.contexts[0].new_page()
        try:
            for address, refusal in ((secret_file.as_uri(), "ERR_FILE_NOT_FOUND|ERR_ACCESS_DENIED"),
                                     ("https://example.com/", "ERR_TUNNEL_CONNECTION_FAILED")):
                try:
                    page.goto(address, timeout=10000)
                except Exception as error:
                    if not re.search(refusal, str(error)):
                        raise RuntimeError(f"Could not check that the browser cannot open {address}") from error
                else:
                    raise RuntimeError(f"The browser opened {address}")
            response = page.goto("http://example.com/", timeout=10000)
            if response is None or response.status != 403 or BLOCKED not in page.content():
                raise RuntimeError("The browser opened http://example.com/")
        finally:
            page.close()

    def open_start_pages(self, task, login_state=None):
        """Open the task's start pages, one tab each. The login state is the only file of this machine that the browser
        gets."""
        context = self.browser.new_context(
            storage_state=login_state, viewport=self.viewport, geolocation=task.get("geolocation"), device_scale_factor=1)
        context.set_default_timeout(30000)
        for other in self.browser.contexts:
            if other is not context:
                for page in other.pages:
                    page.close()
        for url in task["start_url"].split(" |AND| "):
            page = context.new_page()
            page.on("dialog", lambda dialog: dialog.dismiss())
            page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
        self.initial_target_id = page_target_id(context.pages[0])

    def save(self, page):
        """Keep the final page's address, HTML and screenshot."""
        errors = []
        for name, action in (
                ("html", lambda: (self.artifact / "final.html").write_text(page.content())),
                ("screenshot", lambda: page.screenshot(path=str(self.artifact / "final.png"), timeout=5000))):
            try:
                action()
            except Exception as error:
                errors.append(f"{name}: {error}")
        write_json(self.artifact / "final_page.json", {"url": page.url, "errors": errors})
