"""What a baseline provides to the runner of a task (task.py)."""

import json
from importlib import import_module
from pathlib import Path
from string import Template

import yaml

from runner_utils.llm_backends import OPENAI_DIRECT_PRICES

HERE = Path(__file__).resolve().parent
NAMES = ("claude_code", "codex", "codex_functions", "computer_use")
LONG_PROMPT_TOKENS = 272_000


def load_config(name):
    """The shared settings with those of one baseline."""
    return {**yaml.safe_load((HERE / "config.yml").read_text()), **yaml.safe_load((HERE / name / "config.yml").read_text())}


def load_agent(name, config, api_key=False, site=None):
    """The baseline of this name. Fails if it is not signed in."""
    return import_module(f"baselines.{name}.agent").Agent(config, api_key, site)


class BaseAgent:
    """One baseline, set up for one task.

    A subclass sets `hosts`, the model API's host names, and provides sandbox(), run() and redact().
    """

    hosts = set()

    def __init__(self, config, api_key=False, site=None):
        """api_key: pay by API key instead of using the CLI's login. site: the --site-config of the run, if there is one."""
        self.config, self.site = config, site
        self.model, self.effort = config["model"], config["effort"]

    def redact(self, text):
        """The text without the agent's secrets."""
        return text

    def sandbox(self, work):
        """The Bubblewrap sandbox in which the agent works in the folder `work`, ready to run it."""
        raise NotImplementedError

    def prompt(self, sandbox, task, browser, timeout):
        """The agent's prompt. The agent is given the task's intent and start pages, and nothing else of its file."""
        public = {"intent": task["intent"], "start_urls": task["start_url"].split(" |AND| ")}
        write_json(sandbox.work / "task.json", public)
        return Template((HERE / "prompt.txt").read_text()).substitute(
            intent=public["intent"], start_urls=json.dumps(public["start_urls"]), timeout=int(timeout),
            endpoint=browser.endpoint, target_id=browser.initial_target_id)

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        """Run the agent on the prompt.

        Returns its answer, execution_status ("completed" if it finished), agent_elapsed_sec, errors, and its token use
        under the names that usage() reads.
        """
        raise NotImplementedError


def usage(summary):
    """An agent's token use in the form of run.py's result files. None: the agent did not report it."""
    api_time = summary.get("cli_api_duration_ms")
    return {
        "calls": summary.get("llm_calls", summary.get("num_turns")),
        "prompt_tokens": summary.get("prompt_tokens"), "completion_tokens": summary.get("completion_tokens"),
        "total_tokens": summary.get("total_tokens"), "reasoning_tokens": summary.get("reasoning_tokens"),
        "cached_tokens": summary.get("cache_read_input_tokens"),
        "cache_write_tokens": summary.get("cache_creation_input_tokens"),
        "cost": summary.get("cost_usd", summary.get("cli_estimated_cost_usd")),
        "elapsed_sec": api_time / 1000 if api_time is not None else summary.get("model_time_sec"),
    }


def openai_cost(model, prompt, cached, written, output):
    """Dollars for one request at OpenAI's list prices, or None for a model without a price here. `prompt` includes the
    cached and the written tokens."""
    prices = next((price for name, price in OPENAI_DIRECT_PRICES.items() if (model or "").startswith(name)), None)
    if prices is None:
        return None
    # A long request pays twice the input prices and 1.5 times the output price, for all of its tokens.
    long = prompt > LONG_PROMPT_TOKENS
    return ((prompt - cached - written) * prices["input_cost_per_token"] + cached * prices["cache_read_input_token_cost"]
            + written * prices["cache_creation_input_token_cost"]) * (2 if long else 1) \
        + output * prices["output_cost_per_token"] * (1.5 if long else 1)


def write_json(path, value):
    """Write a file in one step, so that a stopped process leaves the old version or the new one."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)
