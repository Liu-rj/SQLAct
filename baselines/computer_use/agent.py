"""OpenAI's `computer` tool: the model gets screenshots of the task's browser and returns mouse and keyboard actions.

computer_task.py is the model loop. It runs in the sandbox like the coding agents and carries out the actions in the
task's browser. Nothing that the model writes is run as code.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from string import Template

from baselines.agent import BaseAgent, openai_cost
from runner_utils.sandbox.claude_cli import stop_process
from runner_utils.sandbox.sandbox import PYTHON, Sandbox

HERE = Path(__file__).resolve().parent
OUTPUT = "computer_use"     # the folder in /work with the request, the result, the token use and the trace


class ComputerSandbox(Sandbox):
    runtime_name = "computer_use"
    runtime_root = HERE         # this folder, mounted read-only
    cli_command = PYTHON

    @classmethod
    def discover(cls, work):
        if not shutil.which("bwrap"):
            raise RuntimeError("Bubblewrap is required; refusing an unisolated run")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as playwright:
            chromium = Path(playwright.chromium.executable_path)
        if not chromium.is_file():
            raise RuntimeError("Playwright Chromium is missing; run uv run playwright install chromium")
        return cls(Path(work).resolve(), chromium, Path(sys.executable))


class Agent(BaseAgent):
    hosts = {"api.openai.com"}

    def __init__(self, config, api_key=False, site=None):
        super().__init__(config, api_key, site)
        self.key = os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OPENAI_API_KEY is not set")

    def redact(self, text):
        return text.replace(self.key, "<redacted>")

    def sandbox(self, work):
        return ComputerSandbox.discover(work)

    def prompt(self, sandbox, task, browser, timeout):
        self.start_urls = task["start_url"].split(" |AND| ")
        return Template((HERE / "prompt.txt").read_text()).substitute(
            intent=task["intent"], start_urls=json.dumps(self.start_urls), timeout=int(timeout))

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        output = sandbox.work / OUTPUT
        output.mkdir()
        (output / "request.json").write_text(json.dumps({
            "prompt": prompt, "cdp_url": browser.endpoint, "initial_target_id": browser.initial_target_id,
            "start_urls": self.start_urls,
            "model": {"name": self.model, "effort": self.effort, "max_output_tokens": self.config["max_output_tokens"]},
            "computer": self.config["computer"], "time_limit_sec": timeout, "output_dir": f"/work/{OUTPUT}"}, indent=1))
        status = None
        start, process_start = accounting.start_agent(timeout), time.time()
        with (artifact / "stdout.log").open("w") as stdout, (artifact / "stderr.log").open("w") as stderr:
            process = subprocess.Popen(
                sandbox.command([PYTHON, "/runtime/computer_use/computer_task.py", f"/work/{OUTPUT}/request.json"]),
                env={**sandbox.environment(), "PYTHONUNBUFFERED": "1", "OPENAI_API_KEY": self.key},
                stdout=stdout, stderr=stderr, start_new_session=True)
            try:
                while process.poll() is None and status is None:
                    if browser.crashed():
                        status = "browser_crash"
                    elif time.monotonic() - start >= timeout:
                        status = "timed_out"
                    else:
                        time.sleep(0.25)
            finally:
                ended, process_end = time.monotonic(), time.time()
                stop_process(process)
        path = output / "result.json"
        result = json.loads(path.read_text()) if path.is_file() else {"error": "computer_task.py wrote no result"}
        if result.get("traceback"):
            (artifact / "traceback.txt").write_text(self.redact(result["traceback"]))
        if result.get("final_target_id"):       # the tab the agent ended on is graded
            (sandbox.work / "completion.json").write_text(json.dumps({"final_page_target_id": result["final_target_id"]}))
        if status is None:
            status = result["status"] if result.get("status") in ("completed", "timed_out") else "cli_error"
        # The agent's time starts with the first model request and ends with the answer, as for the other baselines. The
        # start of Python and the connection to the browser are not part of it.
        marks = result.get("timing") or {}
        first = marks.get("agent_start") or marks.get("ready") or process_start
        last = (marks.get("agent_done") if status == "completed" else None) or marks.get("finished") or process_end
        details = ("model_calls", "computer_calls", "actions", "function_calls", "action_errors", "function_errors",
                   "safety_checks", "notices", "screenshots", "dialogs", "final_url", "tabs", "final_page_error")
        summary = {**token_use(output / "ledger.json"), **{key: result[key] for key in details if key in result},
                   "model": self.model, "agent_elapsed_sec": max(0.0, last - first), "execution_status": status}
        accounting.stop_agent(status, ended=ended)
        accounting.update(agent_elapsed_sec=summary["agent_elapsed_sec"],
                          agent={key: value for key, value in summary.items() if key != "dialogs"})
        return {**summary, "answer": result.get("answer", "") if status == "completed" else "",
                "errors": [self.redact(result["error"])] if result.get("error") else [], "exit_code": process.returncode}


def token_use(path):
    """The session's token use, from the record that computer_task.py keeps of each request."""
    requests = json.loads(path.read_text())["requests"] if path.is_file() else []
    answered = [request for request in requests if request.get("usage")]
    total = {"llm_calls": len(answered), "failed_requests": len(requests) - len(answered), "prompt_tokens": 0,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
             "cost_usd": 0.0, "model_time_sec": 0.0}
    for request in answered:
        usage = request["usage"]
        inputs, outputs = usage.get("input_tokens_details") or {}, usage.get("output_tokens_details") or {}
        prompt, output = usage.get("input_tokens") or 0, usage.get("output_tokens") or 0
        cached, written = inputs.get("cached_tokens") or 0, inputs.get("cache_write_tokens") or 0
        cost = openai_cost(request.get("model"), prompt, cached, written, output)
        for key, value in (
                ("prompt_tokens", prompt), ("cache_read_input_tokens", cached), ("cache_creation_input_tokens", written),
                ("completion_tokens", output), ("reasoning_tokens", outputs.get("reasoning_tokens") or 0),
                ("model_time_sec", request["ended_at_unix"] - request["started_at_unix"])):
            total[key] += value
        total["cost_usd"] = None if cost is None or total["cost_usd"] is None else total["cost_usd"] + cost
    return {**total, "total_tokens": total["prompt_tokens"] + total["completion_tokens"],
            "usage_status": "unknown" if not answered else "complete" if len(answered) == len(requests) else "partial"}
