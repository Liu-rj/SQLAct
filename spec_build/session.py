"""What the builder's sessions share: the sandbox with its network allowlist, the copy of the engine that
a session reads, website resets, and the control of a running session.

A session is an unattended Claude Code run that writes or changes the table spec of one website, which a file in
site_configs/ describes (`site`, a runner_utils.site_config.Site). Used by build.py, and by survey_build.py and
refine_call.py in spec_refine/.

Isolation: a session sees none of this repository, the home folder or the host's processes. Its only network
destinations are the website and the model APIs its launcher names (runner_utils/sandbox/).
"""

import contextlib
import ipaddress
import json
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from runner_utils.sandbox.claude_cli import STOP
from runner_utils.sandbox.claude_sandbox import ClaudeSandbox
from runner_utils.sandbox.egress import Egress
from runner_utils.sandbox.sandbox import PYTHON
from sqlact.sql.config_loader import site_addresses

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
MODEL = "claude-opus-5-5"
CLAUDE_HOSTS = {"api.anthropic.com", "platform.claude.com"}
# "Agent" is Claude Code's subagent tool: a session may split work across subagents, which run in the same sandbox.
TOOLS = "Bash,Read,Write,Edit,Glob,Grep,Agent"

READ_ONLY = ("this site has none: nothing you do changes its data. Do not submit a form that would send or change "
             "something, and do not model one.")
FIRST_ROUND = ("This is round {round} of an unattended session; nobody will answer questions. Read "
               "/engine/SESSION_GUIDE.md and follow it. About {hours} hours remain in the session.")
NEXT_ROUND = ("This is round {round} of an unattended session; nobody will answer questions. You have no memory of "
              "earlier rounds: read /engine/SESSION_GUIDE.md, then /work/PROGRESS.md, and continue the work from "
              "there. About {hours} hours remain in the session.")
FINAL_CALL = ("The wrap-up time is over. Stop any runs still going now, record what finished, finish PROGRESS.md and "
              "end your turn. The round will be stopped in {minutes} minutes.")
CONTINUE = ("Continue the work. Ending your turn does not pause anything or wait for anything: background runs keep "
            "going, and nobody tells you when they finish. To wait for runs, use a blocking command (for example a loop "
            "that sleeps until their result files appear), then carry on. When the config is finished, write /work/DONE "
            "as the guide says.")
MAX_CONTINUES = 5  # turns a round may end early and be asked to continue; then it ends and the next round starts


# ----- the website

def site_relays(site):
    """(host, port) of every address the engine reads. The engine connects to them without a proxy, so inside the
    sandbox their names lead to loopback, where a relay forwards each port to its address (Egress)."""
    relays = {}
    for url in site.addresses:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
        with contextlib.suppress(ValueError):
            if not ipaddress.ip_address(host).is_loopback:
                raise SystemExit(f"{url} has an IP address. Inside the builder's sandbox a website is reached "
                                 "by its name: use the host name, for example one from /etc/hosts.")
        if relays.setdefault(port, host) != host:
            raise SystemExit(f"Port {port} is used by two hosts of this website, {relays[port]} and {host}. The "
                             "builder's sandbox needs a port of its own for each.")
    return [(host, port) for port, host in relays.items()]


def fill_addresses(text):
    """A table spec's text with the addresses of the websites in place of the placeholders (__SHOPPING__ ...)."""
    for placeholder, address in site_addresses().items():
        text = text.replace(placeholder, address)
    return text


def wait_ready(site):
    """Wait until the website answers after a reset; True when it does. One good answer of the start page is enough,
    unless the site config names ready_pages: these must answer ten times in a row, ten seconds apart."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    pages, need, pause, tries = (([site.address(page) for page in site.ready_pages], 10, 10, 360)
                                 if site.ready_pages else ([site.url], 1, 3, 100))
    good = 0
    for _ in range(tries):
        try:
            ok = all(opener.open(page, timeout=20).status == 200 for page in pages)
        except OSError:
            ok = False
        good = good + 1 if ok else 0
        if good >= need:
            return True
        time.sleep(pause)
    return False


def reset_site(command, site, log_path):
    """Return the website to its original state with the user's command, which gets the website's name as its last
    argument. True when the command succeeded and the website answers again."""
    with open(log_path, "a") as log:
        done = subprocess.run([*shlex.split(command), site.name], stdout=log, stderr=subprocess.STDOUT)
    return done.returncode == 0 and wait_ready(site)


class Resetter(threading.Thread):
    """Resets the website when the session asks for it with the file /work/reset/request."""

    def __init__(self, command, site, work, log_path, log):
        super().__init__(daemon=True)
        self.command, self.site, self.work, self.log_path, self.log = command, site, work, log_path, log
        self.stopped = threading.Event()
        (work / "reset").mkdir(exist_ok=True)

    def run(self):
        request, done = self.work / "reset/request", self.work / "reset/done"
        while not self.stopped.wait(10):
            if not request.exists():
                continue
            self.log(f"the session asked for a reset of {self.site.name}")
            status = "ok" if reset_site(self.command, self.site, self.log_path) else "failed"
            (self.work / f".auth/{self.site.name}_state.json").unlink(missing_ok=True)
            request.unlink(missing_ok=True)
            done.write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} reset {status}\n")
            self.log(f"reset {status}")


# ----- what a session is given

def guide_fields(site):
    """The parts of the guides that depend on the website."""
    return {
        "site": site.name, "site_url": site.url, "prefix": site.table_prefix,
        "browse_as": " as a logged-in user" if site.login else "",
        "survey_user": "signed-in\n   user" if site.login else "user", "survey_places": site.survey_places,
        "browse_note": (f"loading `/work/.auth/{site.name}_state.json` as\n`storage_state` to browse logged in."
                        if site.login else "without a login (the site has none)."),
    }


def copy_engine(engine, site, guide, tools):
    """Copy what the session may read and run to its folder engine/, which it sees as /engine: SQLAct, the site config,
    one run config, the template of a table spec, the tools (files), and its guide. A folder that exists stays as it is, so that every
    round of a session runs the same code and reads the same guide."""
    if engine.exists():
        return
    nltk_data = Path(sys.prefix) / "nltk_data"      # read by the graders
    if not nltk_data.is_dir():
        raise SystemExit(f"{nltk_data} is missing. Install it as described in README.md, step 1.")
    engine.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "sandbox")
    for name in ("sqlact", "browser_env", "evaluation_harness", "runner_utils"):
        shutil.copytree(ROOT / name, engine / name, ignore=ignore)
    shutil.copytree(nltk_data, engine / "nltk_data")
    (engine / "site_configs").mkdir()
    shutil.copy2(site.path, engine / f"site_configs/{site.name}.yml")       # the engine finds it by the website's name
    (engine / "run_configs").mkdir()
    shutil.copy2(ROOT / "run_configs/gpt-6-luna.yml", engine / "run_configs")
    for path in (ROOT / "run.py", HERE / "config_template.json", *tools):
        shutil.copy2(path, engine / path.name)
    (engine / "SESSION_GUIDE.md").write_text(guide)


class SessionSandbox(ClaudeSandbox):
    """The Claude Code sandbox plus the engine (read-only at /engine), Playwright's browsers and the names of the
    website's hosts."""

    def command(self, argv):
        command = super().command(argv)
        index = command.index("--")
        command[index:index] = ["--ro-bind", str(self.engine), "/engine",
                                "--ro-bind", str(self.browsers), "/runtime/ms-playwright",
                                "--ro-bind", str(self.hosts_file), "/etc/hosts"]
        return command

    def environment(self, provider=None):
        return {**super().environment(provider), **self.variables}


@contextlib.contextmanager
def open_sandbox(base, site, provider, api_hosts=frozenset(), variables=None):
    """The sandbox of the session in the folder base (engine/, work/, session/), checked: nothing of the host is
    visible, the website answers, and nothing else on the network does. api_hosts: model APIs besides Claude's.
    variables: further environment variables of the session."""
    relays = site_relays(site)
    hosts = sorted({host for host, _port in relays})
    sandbox = SessionSandbox.discover(base / "work")
    sandbox.engine = base / "engine"
    sandbox.browsers = Path(sandbox.chromium).parents[2]  # ms-playwright/<browser>/<folder>/chrome
    sandbox.hosts_file = base / "session/hosts"
    sandbox.hosts_file.write_text("127.0.0.1 localhost\n::1 localhost\n"
                                  + "".join(f"127.0.0.1 {host}\n" for host in hosts if host != "localhost"))
    sandbox.variables = {**dict(site.variables), "PLAYWRIGHT_BROWSERS_PATH": "/runtime/ms-playwright",
                         "LITELLM_LOCAL_MODEL_COST_MAP": "True", "NLTK_DATA": "/engine/nltk_data", **(variables or {})}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))      # so that a kill, too, runs the cleanup below
    try:
        sandbox.prepare(provider)
        # The gateway's sockets live in a short path: the path of a Unix socket has at most 107 characters.
        with tempfile.TemporaryDirectory(prefix="sqlact-") as folder:
            with Egress(Path(folder) / "net", hosts, CLAUDE_HOSTS | set(api_hosts), base / "session/network.jsonl",
                        relays) as sandbox.network:
                sandbox.check([ROOT, Path.home() / ".claude"])
                sandbox.check_network(site.url)
                yield sandbox
    finally:
        shutil.rmtree(sandbox.claude_home, ignore_errors=True)      # it holds a copy of the Claude Code login


def smoke(sandbox, site):
    """Check the engine inside the sandbox, without a model: its imports, the login, the browser, the website's other
    addresses and run_sql.py."""
    state = f"/work/.auth/{site.name}_state.json"
    code = ("import sys, json, pathlib; sys.path.insert(0, '/engine'); import run; "
            + (f"run.ensure_signed_in(pathlib.Path({state!r}), [run.find_site({site.name!r})]); " if site.login else "")
            + "from playwright.sync_api import sync_playwright; p = sync_playwright().start(); "
            "b = p.chromium.launch(headless=True); "
            + f"c = b.new_context(storage_state={state if site.login else None!r}); "
            + f"g = c.new_page(); r = g.goto({site.url!r}, timeout=60000); "
            "print(json.dumps({'status': r.status, 'title': g.title()[:60]})); b.close(); p.stop()")
    result = sandbox.run([PYTHON, "-c", code], timeout=300)
    print("browser:", result.stdout.strip()[-300:] or result.stderr[-1500:])
    for url in site.addresses:      # a direct read, as the engine makes it
        read = sandbox.run([PYTHON, "-c", "import requests; s = requests.Session(); s.trust_env = False; "
                                          f"print(s.get({url!r}, timeout=30).status_code)"], timeout=60)
        # Any status means that it answers: an address behind a website may have no start page.
        print(f"{url}:", "status " + read.stdout.strip() if read.returncode == 0 else read.stderr[-300:])
    tool = sandbox.run([PYTHON, "/engine/run_sql.py", "--help"], timeout=120)
    print("run_sql.py:", "starts" if tool.returncode == 0 else tool.stderr[-1500:])


# ----- a running session

def make_log(path):
    def log(message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} {message}"
        print(line, flush=True)
        with open(path, "a") as out:
            out.write(line + "\n")
    return log


class RoundControl:
    """Drives one round through Claude Code's streaming input (the controller of run_cli). It asks the session to go on
    when it ends its turn early, to wrap up when its time is up, and to stop its runs when the wrap-up time is over.
    It stops the round `overrun` seconds after that.

    wrapup_messages: the text of the wrap-up message by reason; soft: seconds until the wrap-up for the reason
    `time_reason`; grace: seconds the wrap-up may take."""

    def __init__(self, work, log, wrapup_messages, soft, grace, overrun, time_reason="time"):
        self.work, self.log, self.wrapup_messages = work, log, wrapup_messages
        self.soft, self.grace, self.overrun, self.time_reason = soft, grace, overrun, time_reason
        self.start = time.monotonic()
        self.reason = self.wrapup_at = None
        self.final_sent = False
        self.continues = 0

    def wrapup(self, reason):
        self.reason, self.wrapup_at = reason, time.monotonic()
        until = time.strftime("%H:%M", time.gmtime(time.time() + self.grace))
        self.log(f"wrap-up requested ({reason}), until {until} UTC")
        return self.wrapup_messages[reason].format(minutes=f"{self.grace / 60:g}", until=until)

    def tick(self):
        now = time.monotonic()
        if self.wrapup_at is None:
            return self.wrapup(self.time_reason) if now - self.start >= self.soft else self.watch()
        if now - self.wrapup_at >= self.grace + self.overrun:
            self.log("the round did not end within its wrap-up time; stopping it")
            return STOP
        if not self.final_sent and now - self.wrapup_at >= self.grace:
            self.final_sent = True
            self.log("wrap-up time over; asked the session to stop its runs and end its turn")
            return FINAL_CALL.format(minutes=f"{self.overrun / 60:g}")
        return self.watch()

    def watch(self):
        """What else a launcher watches while the round runs: a message to send, STOP, or None."""
        return None

    def on_result(self, event):
        """After each turn: the message that continues the session, or None to end the round."""
        if event.get("is_error") or self.wrapup_at is not None or (self.work / "DONE").exists():
            return None
        if self.continues >= MAX_CONTINUES:
            self.log(f"the session ended its turn early {self.continues + 1} times; ending the round")
            return None
        self.continues += 1
        self.log(f"the session ended its turn early; asked it to continue ({self.continues})")
        return CONTINUE


def modified(path):
    return path.stat().st_mtime if path.exists() else None


def write_summary(folder, summary):
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
