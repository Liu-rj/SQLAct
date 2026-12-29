"""Codex with its tools for the shell and for files, next to the task's browser."""

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from baselines.agent import BaseAgent
from baselines.codex.app_server import run_codex
from runner_utils.sandbox.sandbox import Sandbox

# Codex's own features that reach outside the sandbox, or that would differ between machines.
DISABLED_FEATURES = (
    "multi_agent", "apps", "plugins", "hooks", "memories", "browser_use", "browser_use_external", "computer_use",
    "in_app_browser", "shell_snapshot", "skill_search", "default_mode_request_user_input", "unbounded_connection_retries")


def codex_home():
    return Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))


def codex_login(api_key=False):
    """The content of Codex's auth.json: the login of this machine, or OPENAI_API_KEY if asked for."""
    if api_key:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        return {"OPENAI_API_KEY": os.environ["OPENAI_API_KEY"]}
    path = codex_home() / "auth.json"
    login = json.loads(path.read_text()) if path.is_file() else {}
    if not (login.get("OPENAI_API_KEY") or (login.get("tokens") or {}).get("access_token")):
        raise RuntimeError("Codex is not signed in: run `codex login`")
    return login


def native_executable(launcher):
    """The Codex program itself. The npm package installs a launcher script, which needs files outside the sandbox."""
    with launcher.open("rb") as file:
        if file.read(4) == b"\x7fELF":
            return launcher
    machine = {"x86_64": ("x64", "x86_64"), "aarch64": ("arm64", "aarch64")}.get(platform.machine())
    node = shutil.which("node")
    if not machine or not node:
        raise RuntimeError(f"Cannot find the program that {launcher} starts")
    script = ("const {createRequire}=require('module');const r=createRequire(process.argv[1]);"
              "process.stdout.write(r.resolve(process.argv[2]+'/package.json'))")
    package = subprocess.run([node, "-e", script, str(launcher), f"@openai/codex-linux-{machine[0]}"],
                             capture_output=True, text=True, timeout=10)
    folders = [Path(package.stdout.strip()).parent] if package.returncode == 0 else []
    for folder in (*folders, launcher.parent.parent):
        for name in ("bin/codex", "codex/codex"):
            path = folder / "vendor" / f"{machine[1]}-unknown-linux-musl" / name
            if path.is_file():
                return path.resolve()
    raise RuntimeError(f"Cannot find the program that {launcher} starts")


class CodexSandbox(Sandbox):
    runtime_name = "codex"

    @classmethod
    def discover(cls, work):
        sandbox = super().discover(work)
        sandbox.executable = native_executable(sandbox.executable)
        return sandbox

    @property
    def codex_home(self):
        return self.work.parent / "codex-home"

    def prepare(self, model, effort, login):
        """Make a new Codex home that holds the login and these settings, and nothing else of this machine: no
        instructions, skills, tool servers or history."""
        self.api_key = login.get("OPENAI_API_KEY")
        self.codex_home.mkdir(mode=0o700)
        auth = self.codex_home / "auth.json"
        auth.write_text(json.dumps(login))
        auth.chmod(0o600)
        cache = codex_home() / "models_cache.json"      # what Codex knows about the models, which it would look up again
        if cache.is_file():
            data = json.loads(cache.read_text())
            data["models"] = [item for item in data.get("models", []) if item.get("slug") == model]
            if data["models"]:
                (self.codex_home / "models_cache.json").write_text(json.dumps(data))
        settings = {"model": model, "model_reasoning_effort": effort, "cli_auth_credentials_store": "file",
                    "web_search": "disabled"}
        (self.codex_home / "config.toml").write_text(
            "".join(f"{key} = {json.dumps(value)}\n" for key, value in settings.items())
            + 'shell_environment_policy.inherit = "all"\n[features]\n'
            + "".join(f"{name} = false\n" for name in DISABLED_FEATURES))

    def environment(self, provider=None):
        return {**super().environment(), **({"OPENAI_API_KEY": self.api_key} if provider and self.api_key else {})}

    def command(self, argv):
        command = super().command(argv)
        if not str(argv[0]).startswith("/runtime/chromium/"):   # the browser has no use for the login
            index = command.index("--")
            command[index:index] = ["--bind", str(self.codex_home), "/home/agent/.codex"]
        return command


class Agent(BaseAgent):
    def __init__(self, config, api_key=False, site=None):
        super().__init__(config, api_key, site)
        self.login = codex_login(api_key)
        self.hosts = {"chatgpt.com", "auth.openai.com"} if self.login.get("tokens") else {"api.openai.com"}

    def redact(self, text):
        secrets = [self.login.get("OPENAI_API_KEY"), *(self.login.get("tokens") or {}).values()]
        for secret in filter(None, secrets):
            text = text.replace(str(secret), "<redacted>")
        return text

    def sandbox(self, work):
        sandbox = CodexSandbox.discover(work)
        sandbox.prepare(self.model, self.effort, self.login)
        return sandbox

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        return run_codex(sandbox, prompt, artifact, timeout, self.model, self.effort, accounting, self.redact,
                         browser.crashed)
