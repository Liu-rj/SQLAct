"""Write the task files the runner reads: task_configs/<benchmark>/tasks/<task_id>.json.

A benchmark's test.raw.json holds all its tasks, with a placeholder (__SHOPPING__, __GITLAB__, ...) where a site's
address goes. The addresses come from the environment variables of browser_env/env_config.py, so set those first and
run this again when they change. corrections.json lists the tasks we changed, with the reason and the new values of the
changed fields; with --original every task stays as the benchmark's authors wrote it.

Usage: python -m task_configs.generate_tasks [webarena] [webchorearena] [--original]
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from browser_env import env_config

ROOT = Path(__file__).resolve().parent
SITES = ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE")
SHOPPING_STATE = "./.auth/shopping_state.json"


def read(path: Path) -> list[dict]:
    """A JSON list of tasks, with the sites' addresses filled in."""
    text = path.read_text()
    for site in SITES:
        text = text.replace(f"__{site}__", getattr(env_config, site).rstrip("/"))
    # GitLab's clone commands name its host with the SSH port instead of its web address.
    text = text.replace("__GITLAB_HOST__", urlsplit(env_config.GITLAB).hostname)
    return json.loads(text)


def complete_webchorearena(task: dict) -> dict:
    """Add the fields WebArena's tasks have and WebChoreArena's lack.

    Some of its Shopping tasks name no login state although they ask about the customer's own orders, so every
    Shopping task starts logged in, as in WebArena.
    """
    if task["sites"] == ["shopping"]:
        task["storage_state"] = SHOPPING_STATE
    if not task.get("storage_state"):
        raise ValueError(f"Task {task['task_id']} has no login state")
    return {**task, "require_login": True, "require_reset": False, "geolocation": None}


def build(benchmark: str, original: bool = False) -> list[dict]:
    """All tasks of a benchmark as the runner reads them."""
    tasks = read(ROOT / benchmark / "test.raw.json")
    if benchmark == "webchorearena":
        tasks = [complete_webchorearena(task) for task in tasks]
    if not original:
        changes = {entry["task_id"]: entry["changes"] for entry in read(ROOT / benchmark / "corrections.json")}
        tasks = [{**task, **changes.get(task["task_id"], {})} for task in tasks]
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="*", help="webarena, webchorearena (default: both)")
    parser.add_argument("--original", action="store_true", help="do not apply corrections.json")
    args = parser.parse_args()
    unknown = set(args.benchmarks) - {"webarena", "webchorearena"}
    if unknown:
        parser.error(f"unknown benchmark: {', '.join(sorted(unknown))}")
    for benchmark in args.benchmarks or ("webarena", "webchorearena"):
        folder = ROOT / benchmark / "tasks"
        folder.mkdir(exist_ok=True)
        tasks = build(benchmark, args.original)
        for task in tasks:
            (folder / f"{task['task_id']}.json").write_text(json.dumps(task, indent=2))
        print(f"{benchmark}: wrote {len(tasks)} tasks to {folder}")


if __name__ == "__main__":
    main()
