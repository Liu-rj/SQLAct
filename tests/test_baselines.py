"""What the baselines share: what an agent gets to see, a whole task in the sandbox, time limits, and continuing a run."""

import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import run_baseline
from baselines import task as runner
from baselines.agent import NAMES, BaseAgent, load_config, openai_cost, usage
from baselines.computer_use.agent import ComputerSandbox
from runner_utils.sandbox.sandbox import PYTHON
from tests.test_sandbox import redirect, serve, site  # noqa: F401 (fixtures)

LIMITS = {"task_timeout_sec": 60, "evaluation_timeout_sec": 30, "page_timeout_sec": 20,
          "viewport": {"width": 800, "height": 600}, "evaluator": load_config("codex")["evaluator"]}


def request_for(tmp_path, task, **config):
    """The request of one task for the runner, with the task saved to a file."""
    file = tmp_path / "7.json"
    file.write_text(json.dumps(task))
    return {"task_id": 7, "sites": ["shopping"], "intent": task["intent"], "baseline": "codex", "api_key": False,
            "config": {"model": "fixture", "effort": "low", **LIMITS, **config}, "site_config": None,
            "task_file": str(file), "artifact_dir": str(tmp_path / "artifact")}


# ----- settings and the prompt

@pytest.mark.parametrize("name", NAMES)
def test_every_baseline_has_its_settings(name):
    config = load_config(name)
    assert config["model"] and config["effort"] in run_baseline.EFFORTS and config["task_timeout_sec"] == 1200
    assert config["viewport"]["width"] == (1440 if name == "computer_use" else 1920)


def test_the_agent_sees_the_intent_and_the_start_pages_only(tmp_path):
    task = {"intent": "Find a $5 lamp", "start_url": "http://one/ |AND| http://two/", "eval": {"answer": "SECRET"},
            "storage_state": "SECRET", "a_new_field": "SECRET"}
    browser = SimpleNamespace(endpoint="ws://127.0.0.1:9222/x", initial_target_id="TARGET")
    prompt = BaseAgent(load_config("codex")).prompt(SimpleNamespace(work=tmp_path), task, browser, 1200.0)
    given = (tmp_path / "task.json").read_text()
    assert json.loads(given) == {"intent": "Find a $5 lamp", "start_urls": ["http://one/", "http://two/"]}
    assert "Find a $5 lamp" in prompt and "ws://127.0.0.1:9222/x" in prompt and "TARGET" in prompt and "1200" in prompt
    assert "SECRET" not in prompt + given


def test_openai_prices():
    # Sol: $2 per million new input tokens, $0.10 cached, $2.50 written to the cache, $10 output.
    assert openai_cost("gpt-6.1-sol", 10_000, 6_000, 3_000, 200) == pytest.approx(
        (1_000 * 2 + 6_000 * 0.10 + 3_000 * 2.50 + 200 * 10) / 1e6)
    assert openai_cost("gpt-6.1-sol", 300_000, 290_000, 5_000, 100) == pytest.approx(
        ((5_000 * 2 + 290_000 * 0.10 + 5_000 * 2.50) * 2 + 100 * 10 * 1.5) / 1e6)
    assert openai_cost("another-model", 100, 0, 0, 10) is None


# ----- the agent's files

def test_the_final_page_is_not_read_through_a_link(tmp_path):
    assert runner.final_page(tmp_path) is None
    file = tmp_path / "completion.json"
    file.write_text('{"final_page_target_id": "ABC"}')
    assert runner.final_page(tmp_path) == "ABC"
    file.write_text("{}")
    with pytest.raises(ValueError):
        runner.final_page(tmp_path)
    file.unlink()
    file.symlink_to("/etc/passwd")
    with pytest.raises(ValueError):
        runner.final_page(tmp_path)


def test_kept_files_hold_no_links(tmp_path):
    work, secret = tmp_path / "work", tmp_path / "private"
    (work / "folder").mkdir(parents=True)
    secret.write_text("SECRET")
    (work / "leak").symlink_to(secret)
    (work / "loop").symlink_to(tmp_path, target_is_directory=True)
    (work / "folder/script.py").write_text("print('hello')")
    runner.keep_workspace(work, tmp_path / "kept")
    assert [str(path.relative_to(tmp_path / "kept")) for path in (tmp_path / "kept").rglob("*") if path.is_file()] \
        == ["folder/script.py"]


# ----- a whole task in the sandbox, with a script as the agent

SCRIPT = """
import json, pathlib, sys
from playwright.sync_api import sync_playwright
with sync_playwright() as playwright:
    browser = playwright.chromium.connect_over_cdp(sys.argv[1])
    context = next(c for c in browser.contexts if c.pages)
    page = context.new_page()
    page.goto(sys.argv[2])
    target = context.new_cdp_session(page).send("Target.getTargetInfo")["targetInfo"]["targetId"]
    pathlib.Path("/work/completion.json").write_text(json.dumps({"final_page_target_id": target}))
    print(page.locator("p").inner_text())
"""


class ScriptAgent(BaseAgent):
    def sandbox(self, work):
        return ComputerSandbox.discover(work)

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        accounting.start_agent(timeout)
        address = json.loads((sandbox.work / "task.json").read_text())["start_urls"][0] + "final"
        done = sandbox.run([PYTHON, "-c", SCRIPT, browser.endpoint, address])
        accounting.stop_agent("completed")
        return {"answer": done.stdout.strip(), "errors": [done.stderr] if done.returncode else [], "llm_calls": 2,
                "execution_status": "completed", "agent_elapsed_sec": 1.5, "prompt_tokens": 100, "cost_usd": 0.25}


@pytest.mark.parametrize("answer, reward", [("site page", 1.0), ("another page", 0.0)])
def test_a_task_from_the_browser_to_the_grade(tmp_path, site, monkeypatch, answer, reward):  # noqa: F811
    if not shutil.which("bwrap"):
        pytest.skip("Requires Bubblewrap")
    port, seen = site
    redirect(monkeypatch, {"site.test": port})
    monkeypatch.setattr(runner, "load_agent", lambda name, config, api_key, site: ScriptAgent(config))
    start = f"http://site.test:{port}/"
    task = {"task_id": 7, "sites": ["shopping"], "intent": "What does the page say?", "start_url": start,
            "eval": {"eval_types": ["string_match", "url_match", "program_html"],
                     "reference_answers": {"exact_match": answer}, "reference_url": start + "final",
                     "program_html": [{"url": "last", "locator": "document.querySelector('p').textContent",
                                       "required_contents": {"exact_match": "site page"}}]}}
    request = request_for(tmp_path, task)
    artifact, private = Path(request["artifact_dir"]), tmp_path / "private"
    artifact.mkdir()
    private.mkdir()
    runner.TaskAccounting(artifact / ".live_accounting", create=True).close()
    runner.work({**request, "private_dir": str(private)})
    record = json.loads((artifact / "result.json").read_text())
    assert (record["execution_status"], record["eval_status"]) == ("completed", "completed"), record
    assert (record["result"], record["reward"], record["success"]) == ("site page", reward, reward == 1)
    assert record["final_url"] == start + "final" and record["elapsed_sec"] == 1.5
    used = record["llm"]["by_source"]["litellm"]
    assert (used["calls"], used["prompt_tokens"], used["cost"]) == (2, 100, 0.25)
    for name in ("task_config.json", "prompt.txt", "answer.txt", "final.html", "final.png", "versions.json",
                 "workspace/task.json", "network.jsonl"):
        assert (artifact / name).is_file(), name


# ----- limits

def test_a_failed_setup_is_a_result(tmp_path):
    request = request_for(tmp_path, {"intent": "fixture", "start_url": "http://site.test/"})
    Path(request["task_file"]).unlink()
    record = runner.run_task(request, threading.Event())
    assert (record["execution_status"], record["reward"]) == ("setup_error", 0.0) and "FileNotFoundError" in record["error"]


def test_an_agent_that_hangs_is_stopped_and_its_tokens_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "GRACE_SEC", 0.2)
    script = ("import json, sys, time; from pathlib import Path; from runner_utils.task_accounting import TaskAccounting\n"
              "request = json.loads(Path(sys.argv[1]).read_text())\n"
              "accounting = TaskAccounting(Path(request['artifact_dir']) / '.live_accounting')\n"
              "accounting.start_agent(0.5); accounting.update(agent={'prompt_tokens': 120, 'llm_calls': 1}); time.sleep(60)")
    start = subprocess.Popen
    monkeypatch.setattr(runner.subprocess, "Popen",
                        lambda command, **options: start([sys.executable, "-c", script, command[-1]], **options))
    request = request_for(tmp_path, {"intent": "fixture"}, task_timeout_sec=0.5)
    record = runner.run_task(request, threading.Event())
    assert record["execution_status"] == "timed_out" and record["timed_out"] and record["reward"] == 0
    assert record["llm"]["by_source"]["litellm"]["prompt_tokens"] == 120
    assert record["total_elapsed_sec"] < 30
    folder = Path(json.loads((tmp_path / "artifact/request.json").read_text())["private_dir"])
    assert not folder.exists()      # it held the agent's login


# ----- a run of several tasks

@pytest.fixture
def tasks(tmp_path, monkeypatch):
    """Two tasks and a runner that does not start agents. Returns run(*options), the calls, and the outcomes to give."""
    folder = tmp_path / "tasks"
    folder.mkdir()
    for number in (1, 2):
        (folder / f"{number}.json").write_text(json.dumps(
            {"task_id": number, "sites": ["shopping"], "intent": "fixture", "start_url": "http://site.test/"}))
    calls, outcomes = [], {}

    def fake(request, stop):
        calls.append(request["task_id"])
        record = runner.result(request, "completed", {"answer": "done", "prompt_tokens": 10, "num_turns": 3}, 2.0,
                               eval_status="completed", reward=1.0, success=True)
        return {**record, **outcomes.get(request["task_id"], {})}

    monkeypatch.setattr(run_baseline, "run_task", fake)
    monkeypatch.setattr(run_baseline, "load_agent", lambda *_: None)
    monkeypatch.setattr(run_baseline.sqlact_run, "_sign_in", lambda *_: None)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["run_baseline.py", "claude_code", "--task-dir", str(folder),
                                          "--run-dir", str(tmp_path / "run"), *options])
        run_baseline.main()
        return json.loads((tmp_path / "run/e2e_summary.json").read_text())
    return run, calls, outcomes


def test_an_interrupted_run_continues_where_it_stopped(tasks, tmp_path):
    run, calls, outcomes = tasks
    outcomes[2] = {"execution_status": "cli_error", "result": "You've hit your session limit"}
    with pytest.raises(SystemExit, match="session limit"):
        run()
    assert calls == [1, 2]
    outcomes.clear()
    summary = run()
    assert calls == [1, 2, 2]       # the first task has its result, and the refused one is no result
    assert len((tmp_path / "run/e2e_metrics.jsonl").read_text().splitlines()) == 2 and summary["num_tasks"] == 2
    with pytest.raises(SystemExit, match="other settings"):
        run("--effort", "high")


def test_a_failure_of_the_agent_does_not_stop_the_run(tasks):
    run, calls, outcomes = tasks
    outcomes[1] = {"execution_status": "cli_error", "result": "", "reward": 0.0, "success": False}
    assert run()["num_tasks"] == 2 and calls == [1, 2]


def test_a_missing_key_is_reported_before_the_first_task(tasks, monkeypatch):
    run, calls, _ = tasks
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr(run_baseline, "load_model_credentials", lambda: None)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY is not set"):
        run()
    assert not calls


def test_usage_of_claude_code():
    assert usage({"num_turns": 4, "cli_api_duration_ms": 1500, "cli_estimated_cost_usd": 0.1})["calls"] == 4
    assert usage({"cli_api_duration_ms": 1500})["elapsed_sec"] == 1.5 and usage({})["prompt_tokens"] is None
