"""Codex with a Python module for the task's website, generated from SQLAct's table spec of it.

Each table becomes a function that reads it, and each write a function that performs it. The functions run the engine code
that also serves SQLAct, but the agent combines them in Python instead of writing SQL. generator.py prints what the agent
gets for a website.
"""

from baselines.agent import HERE, write_json
from baselines.codex import agent as codex
from baselines.codex_functions.actions import generate_actions
from baselines.codex_functions.generator import generate, load_catalog
from baselines.codex_functions.service import serve
from runner_utils.site_config import find_site

# A task on two websites gets the functions of all six, as SQLAct gets the combined table spec of all six.
ALL_SITES = ("shopping", "shopping_admin", "reddit", "gitlab", "map", "wikipedia")


class Agent(codex.Agent):
    def prompt(self, sandbox, task, browser, timeout):
        self.read_only = task["sites"] == ["shopping"] and task["task_id"] not in self.config["shopping_write_tasks"]
        names = ALL_SITES if len(task["sites"]) > 1 else task["sites"]
        self.catalogs = {name: load_catalog(find_site(name, self.site)) for name in names}
        guides, index = [], []
        for name, catalog in self.catalogs.items():
            source, guide, functions = generate(catalog, name)
            (sandbox.work / f"{name}.py").write_text(source)
            guides.append(guide)
            index.append(functions)
            actions, functions = generate_actions(catalog, name)
            if functions and not self.read_only:
                (sandbox.work / f"{name}_actions.py").write_text(actions)
                index.append(functions)
        (sandbox.work / "SITE_API.md").write_text("\n\n".join(guides))
        return "\n\n".join([(HERE / "codex_functions/prompt.txt").read_text().strip(), *index,
                            super().prompt(sandbox, task, browser, timeout)])

    def run(self, sandbox, browser, prompt, artifact, timeout, accounting):
        with serve(sandbox, browser, self.catalogs, self.config["semantic"], self.read_only, artifact, timeout) as service:
            result = super().run(sandbox, browser, prompt, artifact, timeout, accounting)
            result["functions"] = service.summary()
        write_json(artifact / "functions.json", result["functions"])
        return result
