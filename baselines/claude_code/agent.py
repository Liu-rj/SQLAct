"""Claude Code with its tools for the shell and for files, next to the task's browser."""

from baselines.agent import BaseAgent
from runner_utils.sandbox.claude_cli import run_cli
from runner_utils.sandbox.claude_sandbox import ClaudeSandbox, claude_provider, redact


class Agent(BaseAgent):
    hosts = {"api.anthropic.com", "platform.claude.com"}    # the second one renews a saved login

    def __init__(self, config, api_key=False, site=None):
        super().__init__(config, api_key, site)
        self.provider = claude_provider(self.model, api_key)

    def redact(self, text):
        return redact(text, self.provider)

    def sandbox(self, work):
        sandbox = ClaudeSandbox.discover(work)
        sandbox.prepare(self.provider)
        return sandbox

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        return run_cli(sandbox, self.provider, prompt, artifact, timeout, self.effort, accounting=accounting,
                       failure_probe=browser.crashed)
