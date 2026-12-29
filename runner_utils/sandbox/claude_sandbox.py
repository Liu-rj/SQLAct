"""Claude Code in the sandbox: how it signs in, and what of it is mounted."""

import json
import os
from pathlib import Path

from .sandbox import Sandbox

API = "https://api.anthropic.com"
# The settings of the host that cross the sandbox boundary; the rest of its environment never does.
PROVIDER_KEYS = {"ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"}


def claude_provider(model, api_key=False):
    """The model Claude Code runs on and how it signs in.

    Without api_key it uses the Claude Code login of this machine: the long-lived token in CLAUDE_CODE_OAUTH_TOKEN
    (made with `claude setup-token`) if there is one, else a copy of the saved login. It never falls back to an API
    key by itself. With api_key it uses ANTHROPIC_API_KEY, which is billed per token.
    """
    provider = {"ANTHROPIC_BASE_URL": API, "ANTHROPIC_MODEL": model}
    if api_key:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        return {**provider, "auth_mode": "api_key", "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}
    provider["auth_mode"] = "login"
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return {**provider, "CLAUDE_CODE_OAUTH_TOKEN": os.environ["CLAUDE_CODE_OAUTH_TOKEN"]}
    home = Path(os.environ.get("CLAUDE_CONFIG_DIR", str(Path.home() / ".claude")))
    try:
        login = json.loads((home / ".credentials.json").read_text()).get("claudeAiOauth")
    except (OSError, ValueError):
        login = None
    if not isinstance(login, dict) or not login.get("accessToken"):
        raise RuntimeError("Claude Code is not signed in: run `claude auth login`, or set CLAUDE_CODE_OAUTH_TOKEN")
    return {**provider, "saved_login": json.dumps({"claudeAiOauth": login})}


def redact(text, provider):
    """The text without the provider's secrets."""
    secrets = [provider.get("ANTHROPIC_API_KEY"), provider.get("CLAUDE_CODE_OAUTH_TOKEN")]
    if provider.get("saved_login"):
        login = json.loads(provider["saved_login"])["claudeAiOauth"]
        secrets += [login.get("accessToken"), login.get("refreshToken")]
    for secret in filter(None, secrets):
        text = text.replace(secret, "<redacted>")
    return text


class ClaudeSandbox(Sandbox):
    runtime_name = "claude"

    @property
    def claude_home(self):
        return self.work.parent / "claude-home"

    def prepare(self, provider):
        self.auth_mode = provider["auth_mode"]
        if self.auth_mode == "login":
            # A fresh state folder that holds the login only, no settings or history of the host.
            self.claude_home.mkdir(mode=0o700, exist_ok=True)
            if provider.get("saved_login"):
                path = self.claude_home / ".credentials.json"
                path.write_text(provider["saved_login"])
                path.chmod(0o600)

    def command(self, argv):
        command = super().command(argv)
        if getattr(self, "auth_mode", None) == "login" and str(argv[0]) == self.cli_command:
            index = command.index("--")
            command[index:index] = ["--bind", str(self.claude_home), "/home/agent/.claude"]
        return command

    def environment(self, provider=None):
        return {
            **super().environment({key: value for key, value in (provider or {}).items() if key in PROVIDER_KEYS}),
            "CLAUDE_CONFIG_DIR": "/home/agent/.claude",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # A login would get 1-hour cache writes, which cost more; API keys get 5 minutes by default. Both use 5.
            "FORCE_PROMPT_CACHING_5M": "1",
        }
