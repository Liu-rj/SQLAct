"""run_webarena.py and run_webchorearena.py: one run of run.py per website, with that website's table spec."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import run
import run_webarena
import run_webchorearena
from runner_utils.benchmark import run_benchmark, site_options
from runner_utils.site_config import load_site

ROOT = Path(run.__file__).parent
BENCHMARKS = {"webarena": run_webarena.SITES, "webchorearena": run_webchorearena.SITES}


def option(command, name):
    return command[command.index(name) + 1]


def start(benchmark, *args, returncodes=()):
    """The commands a benchmark script runs; each fake run solves one of two tasks."""
    commands, codes = [], dict(returncodes)

    def fake_run(command, cwd):
        commands.append(command)
        folder = Path(option(command, "--run-dir"))
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "e2e_summary.json").write_text(json.dumps(
            {"num_tasks": 2, "num_success": 1, "total_agent_elapsed_sec": 30.0, "llm": {"cost": 0.5}}))
        return SimpleNamespace(returncode=codes.get(folder.name, 0))

    with patch("sys.argv", ["script", "--config", "run.yml", *args]), patch("subprocess.run", side_effect=fake_run):
        run_benchmark(benchmark, BENCHMARKS[benchmark])
    return commands


@pytest.mark.parametrize("benchmark", BENCHMARKS)
def test_every_task_runs_once_with_a_spec_that_exists(benchmark):
    sites = BENCHMARKS[benchmark]
    for task in json.loads((ROOT / "task_configs" / benchmark / "test.raw.json").read_text()):
        assert sum(run._is_on_site(task["sites"], site) for site in sites) == 1
    for site in set(sites) - {"multi"}:
        config = load_site(option(site_options(site), "--site-config"))
        assert config.name == site and (ROOT / config.table_spec).is_file()
    assert (ROOT / option(site_options("multi"), "--exploration-config")).is_file()


def test_one_run_per_website_and_a_summary_of_all(tmp_path):
    commands = start("webchorearena", "--run-dir", str(tmp_path), "--read-only", "--limit", "1")
    assert len(commands) == len(run_webchorearena.SITES)
    for site, command in zip(run_webchorearena.SITES, commands):
        start_of_options = command.index("--config") + 2
        assert command[start_of_options:start_of_options + len(site_options(site))] == site_options(site)
        assert option(command, "--task-dir") == "webchorearena/tasks"
        assert Path(option(command, "--run-dir")) == tmp_path / site
        assert command[-3:] == ["--read-only", "--limit", "1"]  # passed on to run.py
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["all"] == {"tasks": 10, "solved": 5, "success_rate": 0.5, "mean_latency_sec": 15.0, "mean_cost": 0.25}


def test_a_website_that_fails_does_not_stop_the_others(tmp_path):
    with pytest.raises(SystemExit, match="gitlab"):
        start("webarena", "--sites", "gitlab", "map", "--run-dir", str(tmp_path), returncodes={"gitlab": 1})
    assert set(json.loads((tmp_path / "summary.json").read_text())) == {"gitlab", "map", "all"}
