"""The spec builder without a model: what a session is given, its clock and allowances, and the check of its finish."""

import importlib.util
import json
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import replace

import pytest

import run
from browser_env import env_config
from runner_utils.sandbox.claude_cli import STOP
from runner_utils.site_config import load_site
from spec_build import build, check_build, session
from spec_refine import refine_call, survey_build

ROOT = session.ROOT
SITES = {path.stem: load_site(path) for path in sorted((ROOT / "site_configs").glob("*.yml"))}


# ----- what a session is given

@pytest.mark.parametrize("site", SITES.values(), ids=SITES)
def test_the_guides_are_complete_for_every_website(site):
    guides = (build.render_guide(site, 7, 10, 40, can_reset=True), build.render_guide(site, 7, 10, 40, can_reset=False),
              survey_build.render_guide(site, 8, 3), refine_call.render_guide(site))
    for guide in guides:
        assert site.url in guide and "Site(" not in guide
        assert not re.search(r"(?<!\{)\{[a-z_]+\}(?!\})", guide)        # a field nobody filled in
        places = (ROOT, session.HERE, session.HERE / "tools", ROOT / "spec_refine")
        for name in re.findall(r"/engine/([\w./-]+\.(?:py|json|yml))\b", guide):
            assert any((place / name).is_file() for place in places), name
        for name in re.findall(r"\bsqlact/[\w/]+\.py", guide):
            assert (ROOT / name).is_file(), name


def test_a_build_sees_other_websites_specs_and_never_its_own(tmp_path, monkeypatch):
    (tmp_path / "venv/nltk_data").mkdir(parents=True)
    monkeypatch.setattr(session.sys, "prefix", str(tmp_path / "venv"))
    assert build.references(SITES["gitlab"]) == ["shopping", "shopping_admin", "reddit", "map", "wikipedia"]
    assert build.references(SITES["shopping_admin"]) == ["gitlab", "reddit", "map", "wikipedia"]
    assert build.references(SITES["quotes"]) == list(build.RELEASED)
    engine = tmp_path / "engine"
    build.prepare_engine(engine, SITES["shopping"], "the guide")
    files = {str(path.relative_to(engine)) for path in engine.rglob("*") if path.is_file()}
    assert {"run.py", "SESSION_GUIDE.md", "config_template.json", "run_sql.py", "view.py", "report.py", "profile.py",
            "coverage.py", "sqlact/sqlact.py", "run_configs/gpt-6-luna.yml"} <= files
    assert [name for name in files if name.startswith("site_configs")] == ["site_configs/shopping.yml"]     # its own
    specs = {name for name in files if name.endswith("_config.json")}
    assert specs == {f"reference_specs/{name}_config.json" for name in ("gitlab", "reddit", "map", "wikipedia")}
    assert not [name for name in files if name.startswith(("task_configs", "table_specs", "runner_utils/sandbox", "tests"))]
    text = "".join((engine / name).read_text() for name in specs)
    assert not re.search(r"__(SHOPPING|SHOPPING_ADMIN|REDDIT|GITLAB|WIKIPEDIA|MAP\w*)__", text)
    assert env_config.GITLAB in text
    (engine / "SESSION_GUIDE.md").write_text("an earlier launch's guide")
    build.prepare_engine(engine, SITES["shopping"], "the guide")
    assert (engine / "SESSION_GUIDE.md").read_text() == "an earlier launch's guide"


def test_the_sandbox_reaches_names_and_loopback_only():
    def relays(url, *others):
        return session.site_relays(replace(SITES["map"], url=url, other_addresses=others))
    assert session.site_relays(SITES["map"]) == [("map.invalid", port) for port in (3000, 8085, 5000, 5001, 5002)]
    assert session.site_relays(SITES["quotes"]) == [("quotes.toscrape.com", 443)]
    assert relays("http://localhost:7770") == [("localhost", 7770)]
    with pytest.raises(SystemExit, match="IP address"):
        relays("http://10.1.2.3:7770")
    with pytest.raises(SystemExit, match="Port 80 is used by two hosts"):
        relays("http://a:80", "http://b/route")


@pytest.mark.parametrize("site, login", [("shopping", True), ("map", False)])
def test_run_sql_takes_the_address_and_the_login_from_the_site_config(tmp_path, monkeypatch, site, login):
    path = session.HERE / "tools/run_sql.py"
    source = importlib.util.spec_from_file_location("run_sql", path)
    run_sql = importlib.util.module_from_spec(source)
    monkeypatch.setattr(sys, "path", list(sys.path))
    source.loader.exec_module(run_sql)
    monkeypatch.setattr(run_sql, "ENGINE", ROOT)
    signed_in = []
    monkeypatch.setattr(run, "Agent", run.Agent)
    monkeypatch.setattr(run, "ensure_signed_in", lambda state, sites: signed_in.append((str(state), sites)))
    monkeypatch.setattr(run, "_run_one_task", lambda **_: {"execution_status": "completed"})
    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):       # run_sql.py sets missing ones for its own process
        monkeypatch.setenv(name, "unused")
    monkeypatch.setattr(sys, "argv", ["run_sql.py", "--exploration-config", f"table_specs/{site}_config.json",
                                      "--site", site, "--out", str(tmp_path), "SELECT 1"])
    run_sql.main()
    task = json.loads((tmp_path / "task.json").read_text())
    assert task["start_url"] == SITES[site].url and task["sites"] == [site]
    assert (task["require_login"], bool(task["storage_state"])) == (login, login)
    assert signed_in == ([(f".auth/{site}_state.json", [SITES[site]])] if login else [])


def test_no_copy_of_the_login_stays_behind(tmp_path, monkeypatch):
    if not shutil.which("bwrap") or not shutil.which("claude"):
        pytest.skip("Requires Bubblewrap and Claude Code")
    for name in ("work", "engine", "session"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(session.SessionSandbox, "check", lambda *_: None)
    monkeypatch.setattr(session.SessionSandbox, "check_network", lambda *_: None)
    before = signal.getsignal(signal.SIGTERM)
    try:
        login = {"auth_mode": "login", "saved_login": '{"claudeAiOauth": {"accessToken": "fixture"}}'}
        with pytest.raises(SystemExit, match="stopped"):
            with session.open_sandbox(tmp_path, SITES["map"], login) as sandbox:
                assert sandbox.variables["MAP"] == env_config.MAP
                assert (sandbox.claude_home / ".credentials.json").is_file()
                signal.raise_signal(signal.SIGTERM)
        assert not (tmp_path / "claude-home").exists()
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_reset_runs_the_users_command_with_the_websites_name(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "wait_ready", lambda site: True)
    script = tmp_path / "reset.py"
    script.write_text("import sys; print('reset', sys.argv[1:]); sys.exit(sys.argv[-1] == 'map')")
    command = f"{sys.executable} '{script}' --quiet"
    assert session.reset_site(command, SITES["gitlab"], tmp_path / "log")
    assert not session.reset_site(command, SITES["map"], tmp_path / "log")
    assert (tmp_path / "log").read_text().splitlines()[0] == "reset ['--quiet', 'gitlab']"


# ----- the clock and the allowances

class Clock:
    def __init__(self, monkeypatch):
        self.now = 1_000_000.0
        for name in ("time", "monotonic"):
            monkeypatch.setattr(f"spec_build.session.time.{name}", lambda: self.now)

    def forward(self, seconds):
        self.now += seconds


class NoSpend:
    cost = 0.0

    def spent(self):
        return self.cost


def usage(message, tokens, subagent=False, window=None):
    if window is not None:
        return {"type": "rate_limit_event", "rate_limit_info": {"unifiedWindows": {"five_hour": {"utilization": window}}}}
    return {"type": "assistant", "parent_tool_use_id": "tool" if subagent else None,
            "message": {"id": message, "usage": {"cache_read_input_tokens": tokens}}}


def control(tmp_path, clock, checks=(), hours=1, tokens=1, cap=10):
    log, meter, spend = [], build.TokenMeter(), NoSpend()
    made = build.BuildControl(tmp_path, log.append, soft=hours * 3600 - 600, hours=hours, session_start=clock.now,
                              clock=list(checks), meter=meter, token_budget=tokens, spend=spend, spend_cap=cap)
    return made, meter, spend


def test_a_round_is_reminded_of_the_clock_wrapped_up_and_stopped(tmp_path, monkeypatch):
    clock = Clock(monkeypatch)
    made, _meter, _spend = control(tmp_path, clock, checks=[(900, "Time check: 15 minutes")])
    assert made.tick() is None
    assert "Continue the work" in made.on_result({})
    clock.forward(900)
    assert made.tick() == "Time check: 15 minutes" and made.tick() is None
    clock.forward(2100)
    assert "session's time is nearly up" in made.tick() and made.tick() is None
    assert made.on_result({}) is None
    clock.forward(build.WRAPUP_MINUTES * 60)
    assert "wrap-up time is over" in made.tick() and made.tick() is None
    clock.forward(build.OVERRUN)
    assert made.tick() is STOP


def test_a_round_ends_when_its_tokens_its_window_or_its_test_budget_run_out(tmp_path, monkeypatch):
    clock = Clock(monkeypatch)
    made, meter, _spend = control(tmp_path, clock)
    meter.add(usage("a", 4_000_000))
    meter.add(usage("a", 4_000_000))                    # the same message reported twice counts once
    meter.add(usage("b", 2_000_000, subagent=True))
    assert meter.used() == pytest.approx((0.6, 0.4, 0.2))
    clock.forward(61)
    message = made.tick()
    assert "60% of its token allowance" in message and build.OVER_PACE in message
    meter.add(usage("c", 4_000_000))
    clock.forward(61)
    assert "token allowance is used up" in made.tick() and made.reason == "tokens"

    made, meter, _spend = control(tmp_path, clock)
    meter.add(usage("", 0, window=0.91))
    clock.forward(61)
    assert "usage window is nearly full" in made.tick()

    made, _meter, spend = control(tmp_path, clock)
    spend.cost = 8.0
    clock.forward(61)
    assert "budget for test runs" in made.tick()
    spend.cost = 10.0
    clock.forward(61)
    assert made.tick() is STOP


def test_the_cost_of_test_runs_counts_from_this_launch(tmp_path):
    def finished(name, cost):
        path = tmp_path / f"results/run/tasks/{name}/result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"llm": {"cost": cost}}))
    finished("before", 3.0)
    spend = build.Spend(tmp_path)
    finished("after", 0.25)
    finished("no_cost", None)
    assert spend.spent() == pytest.approx(0.25)


# ----- the check of the finish

SPEC = {"tables": {
    "shop_orders": {"endpoint_read": {"param_bindings": [{"param": "status"}]}},
    "shop_reviews": {"insert": {}}}}


def session_task(work, number, template, record, trace, required=False, reward=1):
    folder = work / "task_configs/mytasks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{number}.json").write_text(json.dumps(
        {"task_id": number, "intent_template_id": template, "instantiation_dict": {"record": record},
         "only_required": required}))
    run = work / f"results/run/tasks/task_{number}/1"
    run.mkdir(parents=True)
    (run / "result.json").write_text(json.dumps({"task_id": number, "reward": reward, "started_at": "1"}))
    (run / "execution_trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in trace))


READ = [{"phase": "read_start", "table": "shop_orders"},
        {"phase": "endpoint_request", "url": "http://shop/orders?status=open", "request_id": "r_1"},
        {"phase": "read_complete", "table": "shop_orders", "rows": 3}]
INSERT = [{"phase": "mutation_start", "table": "shop_reviews", "operation": "INSERT"},
          {"phase": "mutation_receipt", "status": "confirmed"}]


def test_the_finish_is_refused_until_every_binding_has_passed_tasks(tmp_path):
    (tmp_path / "table_specs").mkdir()
    (tmp_path / "notes").mkdir()
    spec = tmp_path / "table_specs/shopping_config.json"
    spec.write_text(json.dumps(SPEC))
    session_task(tmp_path, 1, 1, "a", READ)
    session_task(tmp_path, 2, 1, "b", READ)
    session_task(tmp_path, 3, 2, "a", READ, reward=0)       # a failed task covers nothing
    for number, template, record in ((4, 3, "a"), (5, 3, "b"), (6, 4, "a")):
        session_task(tmp_path, number, template, record, INSERT)
    found = build.open_bindings(SITES["shopping"], tmp_path)
    assert found.startswith("3 bindings: 0 covered, 0 exempt, 3 open")
    assert "read of shop_orders: needs a task from another template" in found
    assert "INSERT on shop_reviews: needs a task that gives only the required values" in found
    session_task(tmp_path, 7, 2, "a", READ)
    session_task(tmp_path, 8, 4, "b", INSERT, required=True)
    assert build.open_bindings(SITES["shopping"], tmp_path) is None
    spec.write_text("{")
    assert "JSONDecodeError" in build.open_bindings(SITES["shopping"], tmp_path)


def test_a_binding_the_website_cannot_cover_is_exempt_with_its_reason(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"tables": {"shop_reviews": {"insert": {}}}}))
    (tmp_path / "exempt.tsv").write_text("insert\tshop_reviews\t\tthe form is switched off\n")
    command = [sys.executable, str(session.HERE / "tools/coverage.py"), str(spec), "--exempt", str(tmp_path / "exempt.tsv")]
    done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0 and "1 exempt, 0 open" in done.stdout


# ----- the check of a finished build

def test_the_build_check_finds_advice_answers_and_copied_tasks():
    found = check_build.advice({"user_context": "Prices are in dollars. When asked for a total, answer with two decimals."},
                               "status: the order's state; report it as shown")
    assert len(found) == 2 and "Prices are in dollars." not in found
    task = {"intent": "What is the price of the Zephyr kettle?", "eval": {
        "reference_answers": {"must_include": ["$49.99", "Zephyr kettle"]},
        "program_html": [{"required_contents": {"exact_match": "Order confirmed"}}]}}
    assert check_build.expected_answers(task) == {"Zephyr kettle", "Order confirmed"}
    pairs = check_build.overlaps({"mytasks/1.json": "What is the price of the Zephyr kettle", "mytasks/2.json": "Show my cart"},
                                 {"webarena:1": task})
    assert [pair[2] for pair in pairs] == ["mytasks/1.json"] and pairs[0][0] > 0.9
