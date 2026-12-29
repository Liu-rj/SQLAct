"""Run one task with a baseline.

run_task() starts a process for the task and stops it when a time limit has passed. work() is what happens in this process:
start the browser and the agent in sandboxes, let the agent work, and grade its answer and its final page with the
graders that run.py uses.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from baselines.agent import load_agent, usage, write_json
from baselines.browser import TaskBrowser, select_page
from browser_env.actions import create_stop_action
from browser_env.utils import DetachedPage
from evaluation_harness.evaluators import evaluator_router
from evaluation_harness.helper_functions import configure_evaluator, get_judge_calls
from evaluation_harness.llm_metrics import get_llm_metrics, reset_llm_metrics, set_shared_accounting
from runner_utils.llm_backends import load_model_credentials
from runner_utils.llm_config import LLMConfig
from runner_utils.process_lifetime import exit_with_parent
from runner_utils.sandbox.claude_cli import stop_process
from runner_utils.sandbox.egress import Egress
from runner_utils.site_config import load_site
from runner_utils.task_accounting import TaskAccounting, supervision_expired
from sqlact.sql.config_loader import site_addresses

ROOT = Path(__file__).resolve().parent.parent
SECRET = "This file must not be readable in the sandbox."
GRACE_SEC = 10      # for an agent to stop by itself when its time is over
WORKSPACE_BYTES = 20_000_000


def run_task(request, stop):
    """Run a task in a process of its own and return its result.

    request: what work() needs, described there. stop: an event that ends the task early.
    """
    artifact = Path(request["artifact_dir"])
    artifact.mkdir(parents=True)
    limits = request["config"]
    accounting = TaskAccounting(artifact / ".live_accounting", create=True)
    start = time.monotonic()

    def expired():
        state = accounting.read()
        if state.get("agent_deadline"):
            state["agent_deadline"] += GRACE_SEC
        return supervision_expired(state, limits["task_timeout_sec"], evaluation_limit=limits["evaluation_timeout_sec"])

    # The folder with the agent's files and a copy of its login. It is deleted here, also when the process is killed.
    with TemporaryDirectory(prefix="baseline_", ignore_cleanup_errors=True) as private:
        write_json(artifact / "request.json", {**request, "private_dir": private})
        with (artifact / "task.log").open("w") as log:
            process = subprocess.Popen([sys.executable, "-m", "baselines.task", str(artifact / "request.json")], cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None and not stop.is_set() and not expired():
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                stop_process(process)
    state = accounting.read()
    accounting.close()
    path = artifact / "result.json"
    if path.is_file():
        record = json.loads(path.read_text())
    else:       # the process was stopped before the agent was done
        record = result(request, "timed_out" if state.get("phase") == "agent" else "setup_error", state.get("agent"),
                        state.get("agent_elapsed_sec") or time.monotonic() - state.get("agent_started", time.monotonic()),
                        error="The task was stopped, see task.log")
    if stop.is_set():
        record["execution_status"] = "interrupted"
    record["total_elapsed_sec"] = time.monotonic() - start
    write_json(path, record)
    return record


def result(request, status, summary=None, agent_sec=0.0, **values):
    """A line of the results, with the names that run.py uses."""
    summary = summary or {}
    metrics = get_llm_metrics()["by_source"]
    agent, own = usage(summary), metrics.get("litellm", {})     # own: the calls of semantic functions (codex_functions)
    if own:
        agent = {key: (agent[key] or 0) + (own.get(key) or 0) for key in agent}
    return {
        "task_id": request["task_id"], "sites": request["sites"], "intent": request["intent"],
        "baseline": request["baseline"], "model": request["config"]["model"], "effort": request["config"]["effort"],
        "execution_status": status, "timed_out": status == "timed_out", "timing_version": 2, "elapsed_sec": agent_sec,
        "agent_elapsed_sec": agent_sec, "eval_status": "not_run", "reward": 0.0, "success": False,
        "artifact_dir": request["artifact_dir"], "agent": {key: value for key, value in summary.items() if key != "answer"},
        "result": summary.get("answer", ""),
        "llm": {"by_source": {"litellm": agent, "evaluation": metrics.get("evaluation", {})}}, **values}


def work(request):
    """Run the task. The request holds the baseline's name and settings (baseline, config, api_key), the
    task (task_id, sites, intent, task_file), the path of the run's --site-config or None, and two folders: artifact_dir
    for the results and private_dir for the sandbox."""
    artifact, private = Path(request["artifact_dir"]), Path(request["private_dir"])
    config, start = request["config"], time.monotonic()
    accounting = TaskAccounting(artifact / ".live_accounting")
    configure_evaluator(LLMConfig(**config["evaluator"]))
    reset_llm_metrics()
    agent = None
    record = result(request, "setup_error")
    try:
        task = json.loads(Path(request["task_file"]).read_text())
        write_json(artifact / "task_config.json", task)
        site = load_site(request["site_config"]) if request["site_config"] else None
        agent = load_agent(request["baseline"], config, request["api_key"], site)
        folder = private / "work"
        folder.mkdir()
        sandbox = agent.sandbox(folder)
        with Egress(private / "net", allowed_hosts(task, site), agent.hosts, artifact / "network.jsonl") as gateway:
            sandbox.network = gateway
            with TaskBrowser(sandbox, artifact, config["viewport"], config["page_timeout_sec"]) as browser:
                check_isolation(sandbox, browser, task, request, config["page_timeout_sec"])
                write_json(artifact / "versions.json", {
                    "agent": sandbox.run([sandbox.cli_command, "--version"]).stdout.strip(), "python": sys.version,
                    "playwright": version("playwright"), "chromium": browser.browser.version})
                state = task.get("storage_state")
                browser.open_start_pages(task, json.loads((ROOT / state).read_text()) if state else None)
                prompt = agent.prompt(sandbox, task, browser, config["task_timeout_sec"])
                (artifact / "prompt.txt").write_text(prompt)
                setup_sec = time.monotonic() - start
                summary = agent.run(sandbox, browser, prompt, artifact, config["task_timeout_sec"], accounting)
                (artifact / "answer.txt").write_text(summary["answer"] or "")
                keep_workspace(folder, artifact / "workspace")
                record = result(request, summary["execution_status"], summary, summary["agent_elapsed_sec"],
                                setup_elapsed_sec=setup_sec, evaluated_answer=summary["answer"])
                grade(record, browser, folder, artifact, config, accounting)
    except Exception:
        record["error"] = agent.redact(traceback.format_exc()) if agent else traceback.format_exc()
        print(record["error"])
    finally:
        write_json(artifact / "result.json", record)
        accounting.close()


def allowed_hosts(task, site):
    """The host names that the sandbox can reach besides the model API: the task's websites and the benchmarks'."""
    addresses = [*task["start_url"].split(" |AND| "), *site_addresses().values(), *(site.addresses if site else ())]
    return {urlsplit(address).hostname for address in addresses}


def check_isolation(sandbox, browser, task, request, timeout):
    """Refuse to run if the agent or the browser can see files of this machine or reach the internet."""
    secret = Path(request["private_dir"]) / "secret.txt"
    secret.write_text(SECRET)
    sandbox.check([ROOT, secret, request["task_file"], request["artifact_dir"], Path.home() / ".claude",
                   Path.home() / ".codex"])
    sandbox.check_network(task["start_url"].split(" |AND| ")[0], timeout)
    browser.check_isolation(secret)


def grade(record, browser, folder, artifact, config, accounting):
    """Grade the answer and the final page of an agent that has finished, and add the outcome to the record."""
    try:
        page = select_page(browser.browser, final_page(folder))
        record["final_url"] = page.url
        browser.save(page)
    except Exception as error:
        if record["execution_status"] == "completed":
            record.update(execution_status="browser_crash" if browser.crashed() else "output_error", error=str(error))
    if record["execution_status"] != "completed":
        return
    # Written first, because a grader that hangs is stopped together with this process.
    write_json(artifact / "result.json", {**record, "eval_status": "error", "evaluation_error": "The grading took too long"})
    started = time.monotonic()
    accounting.update(phase="evaluation", evaluation_started=started)
    set_shared_accounting(accounting)
    file = artifact / "task_config.json"
    try:
        trajectory = [{"observation": {"text": ""}, "info": {"page": DetachedPage(page.url, "")}},
                      create_stop_action(record["result"])]
        reward = float(evaluator_router(file)(trajectory, file, page, page.context.new_cdp_session(page)))
        record.update(eval_status="completed", reward=reward, success=reward == 1.0)
    except Exception:
        record.update(eval_status="error", evaluation_error=traceback.format_exc())
    finally:
        set_shared_accounting(None)
        record.update(evaluation_elapsed_sec=time.monotonic() - started, judge_calls=get_judge_calls())
        record["llm"]["by_source"]["evaluation"] = get_llm_metrics()["by_source"].get("evaluation", {})
        accounting.update(phase="finalizing")


def final_page(folder):
    """The target ID of the final page, from the file that the prompt asks for, or None."""
    path = folder / "completion.json"
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
        raise ValueError("Invalid completion.json")
    target = json.loads(path.read_text()).get("final_page_target_id")
    if not isinstance(target, str) or not target:
        raise ValueError("completion.json names no final_page_target_id")
    return target


def keep_workspace(folder, destination):
    """Copy the agent's files, such as its scripts, to the results: no links, and not more than WORKSPACE_BYTES."""
    left = WORKSPACE_BYTES
    for directory, _, files in os.walk(folder):
        for name in files:
            source = Path(directory) / name
            if source.is_symlink() or not source.is_file() or source.stat().st_size > left:
                continue
            left -= source.stat().st_size
            target = destination / source.relative_to(folder)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


if __name__ == "__main__":
    os.umask(0o077)
    exit_with_parent()      # this process has its own session, so signals to the runner do not reach it
    load_model_credentials()
    work(json.loads(Path(sys.argv[1]).read_text()))
