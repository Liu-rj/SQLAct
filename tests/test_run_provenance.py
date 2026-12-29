import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

import run
from runner_utils.llm_config import AGENT_STAGES
from evaluation_harness import helper_functions as helpers


def setup_run(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    for task_id, sites in [
        (1, ["shopping"]),
        (2, ["gitlab"]),
        (3, ["map", "wikipedia"]),
    ]:
        (tasks / f"{task_id}.json").write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "sites": sites,
                    "intent": f"Intent for {task_id}",
                    "eval": {},
                }
            )
        )
    cfg = tmp_path / "config.yml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "agent": {
                    "model": "deepseek/agent",
                    "stages": {
                        name: {
                            "thinking": "enabled",
                            "reasoning_effort": "low" if name == "semantic" else "high",
                        }
                        for name in AGENT_STAGES
                    },
                },
                "evaluator": {
                    "model": "deepseek/judge",
                    "thinking": "enabled",
                    "reasoning_effort": "high",
                    "max_tokens": None,
                },
                "env": {
                    "relative_task_dir": str(tasks),
                    "task_ids": [1, 2, 3],
                    "fullpage": True,
                    "max_browser_rows": -1,
                },
                "e2e": {"refresh_auth": False},
            }
        )
    )
    return cfg, tasks, tmp_path / "out"


def invoke(cfg, out, *args):
    argv = ["run.py", "--config", str(cfg), "--exploration-config", "spec.json", "--run-dir", str(out), *args]
    with patch("sys.argv", argv):
        run.main()


def test_manifest_logs_task_results_and_resume_preserve_each_configuration(
    tmp_path, monkeypatch
):
    cfg, tasks, out = setup_run(tmp_path)
    monkeypatch.setenv("EVAL_LLM_MODEL", "ignored/environment")

    def execute(**kwargs):
        task_id = int(kwargs["config_file"].stem)
        if task_id == 3:
            raise RuntimeError("mock process startup failed")
        return {
            "task_id": task_id,
            "reward": 1.0 if task_id == 1 else 0.0,
            "timed_out": task_id == 2,
            "elapsed_sec": 1.0,
            "artifact_dir": str(kwargs["artifact_dir"]),
        }

    with patch("run._run_one_task_in_subprocess", side_effect=execute) as worker:
        invoke(
            cfg,
            out,
            "--model",
            "deepseek/cli-agent",
            "--eval-model",
            "deepseek/cli-judge",
            "--workers",
            "2",
        )
        assert worker.call_count == 3
    manifest = json.loads((out / "run_manifest.json").read_text())
    first = manifest["invocations"][0]
    assert first["config"]["llm"]["agent"]["model"] == "deepseek/cli-agent"
    assert first["config"]["llm"]["evaluator"]["model"] == "deepseek/cli-judge"
    assert (
        first["config"]["llm"]["agent_stages"]["semantic"]["reasoning_effort"] == "low"
    )
    assert {t["task_id"]: t["state"] for t in first["tasks"]} == {
        1: "completed",
        2: "timed_out",
        3: "error",
    }
    summary = json.loads((out / "e2e_summary.json").read_text())
    assert summary["configured_evaluator_models"] == ["deepseek/cli-judge"]
    assert summary["by_site"]["map+wikipedia"]["task_ids"] == [3]
    assert {t["intent"] for t in summary["tasks"]} == {
        "Intent for 1",
        "Intent for 2",
        "Intent for 3",
    }
    assert all(t["evaluator_model"] == "deepseek/cli-judge" for t in summary["tasks"])
    log = (out / "run.log").read_text()
    assert (
        "deepseek/cli-judge" in log
        and "Task 3 [map, wikipedia]" in log
        and "Intent for 2" in log
    )

    # A later invocation selects two tasks but runs only the previously unseen task.
    (tasks / "4.json").write_text(
        json.dumps({"task_id": 4, "sites": ["reddit"], "intent": "Fourth"})
    )
    with patch("run._run_one_task_in_subprocess", side_effect=execute) as worker:
        invoke(cfg, out, "--task-ids", "1,4", "--eval-model", "deepseek/new-judge")
        assert worker.call_count == 1
        assert worker.call_args.kwargs["config_file"].stem == "4"
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["invocations"][0] == first
    second = manifest["invocations"][1]
    assert {t["task_id"]: t["state"] for t in second["tasks"]} == {
        1: "skipped_existing",
        4: "completed",
    }
    assert second["invocation_id"] != first["invocation_id"]
    summary = json.loads((out / "e2e_summary.json").read_text())
    assert summary["configured_evaluator_models"] == [
        "deepseek/cli-judge",
        "deepseek/new-judge",
    ]
    assert (
        next(t for t in summary["tasks"] if t["task_id"] == 1)["evaluator_model"]
        == "deepseek/cli-judge"
    )


def test_timeout_result_keeps_models_task_definition_and_module_settings(tmp_path):
    cfg, tasks, out = setup_run(tmp_path)
    config = run.DotDict(yaml.safe_load(cfg.read_text()))
    artifact = out / "task"
    def simulate_agent_timeout(*args, **kwargs):
        kwargs["accounting"].start_agent(12)
        return None, True
    with (
        patch("run.mp.get_context"),
        patch("run._wait_for_subprocess_result", side_effect=simulate_agent_timeout),
        patch("run._terminate_task_process"),
    ):
        result = run._run_one_task_in_subprocess(
            config_file=tasks / "1.json",
            config=config,
            model="deepseek/agent",
            exploration_config="table_specs/shopping_config.json",
            include_call_details=False,
            artifact_dir=artifact,
            task_timeout_sec=12,
        )
    assert result["timed_out"]
    assert result["evaluator_model"] == "deepseek/judge"
    assert result["llm_config"]["evaluator"]["max_tokens"] is None
    assert (
        json.loads((artifact / "task_config.json").read_text())["intent"]
        == "Intent for 1"
    )
    assert (
        json.loads((artifact / "result.json").read_text())["llm_config"]
        == result["llm_config"]
    )
    assert json.loads((artifact / "run_config.json").read_text())["task"]["sites"] == [
        "shopping"
    ]


def test_task_child_configures_judge_from_serialized_yaml_before_evaluation(
    tmp_path, monkeypatch
):
    cfg, tasks, out = setup_run(tmp_path)
    config = yaml.safe_load(cfg.read_text())
    monkeypatch.setenv("EVAL_LLM_MODEL", "ignored/environment")
    captured = []

    class FakeEnv:
        reward = 1.0
        steps = 0

        def __init__(self, **kwargs):
            pass

        def get_objective(self):
            return "Check a result"

        def status(self):
            return {"done": True}

        def get_url(self):
            return "http://site/result"

        def close(self):
            pass

    class FakeAgent:
        def __init__(self, *args, **kwargs):
            assert kwargs["stage_configs"]["semantic"].reasoning_effort == "low"

        def act(self, **kwargs):
            assert helpers.llm_fuzzy_match("one", "one", "count?") == 1.0
            return "one"

    def completion(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"verdict":"correct"}')
                )
            ]
        )

    from queue import Queue

    result_queue = Queue()
    old = helpers._EVALUATOR_CONFIG
    try:
        with (
            patch("run.WebArenaEnvironmentWrapper", FakeEnv),
            patch("run.Agent", FakeAgent),
            patch("run.os.setsid"),
            patch("run.exit_with_parent"),
            patch("run.install_litellm_metrics_callback"),
            patch("run._redirect_logging_streams"),
            patch("litellm.completion", completion),
        ):
            run._run_one_task_child(
                result_queue,
                config_file=tasks / "1.json",
                config_dict=config,
                model="deepseek/agent",
                exploration_config="unused",
                include_call_details=False,
                artifact_dir=out,
            )
        assert result_queue.get()["reward"] == 1.0
        assert captured[0]["model"] == "deepseek/judge"
        assert captured[0]["max_tokens"] is None
        assert captured[0]["extra_body"] == {
            "thinking": {"type": "enabled"},
            "reasoning_effort": "high",
        }
        assert "deepseek/judge" in (out / "task.log").read_text()
    finally:
        helpers.configure_evaluator(old)


def test_http_concurrency_defaults_to_one_and_can_be_raised():
    assert run.resolve_http_concurrency(None, None) == 1
    assert run.resolve_http_concurrency(None, 3) == 3  # e2e.http_concurrency
    assert run.resolve_http_concurrency(2, 3) == 2  # the CLI wins
    with pytest.raises(ValueError):
        run.resolve_http_concurrency(0, None)



def run_and_list_tasks(cfg, out, *args):
    """The IDs of the tasks a command runs."""
    ran = []

    def fake_task(**kwargs):
        assert kwargs["exploration_config"] == "spec.json"  # one table spec for the whole run
        ran.append(int(kwargs["config_file"].stem))
        return {"task_id": ran[-1], "reward": 1.0, "success": True}

    with patch("run._run_one_task_in_subprocess", side_effect=fake_task):
        invoke(cfg, out, *args)
    return ran


@pytest.mark.parametrize("args, expected", [
    (["--task-dir", "TASKS"], [1, 2, 3]),  # a folder: all its tasks
    (["--task-dir", "TASKS", "--site-config", "site_configs/gitlab.yml"], [2]),
    (["--task-dir", "TASKS", "--task-ids", "3,2"], [3, 2]),
    (["--site-config", "site_configs/shopping.yml"], [1]),
    (["--multi-site"], [3]),
    (["--site-config", "site_configs/gitlab.yml", "--task-ids", "2"], [2]),
    (["--site-config", "site_configs/gitlab.yml", "--task-ids", "all"], [2]),
    ([], [1, 3]),  # none of the three options: the run config's task_ids
])
def test_options_select_the_tasks(tmp_path, args, expected):
    cfg, tasks, out = setup_run(tmp_path)
    settings = yaml.safe_load(cfg.read_text())
    settings["env"]["task_ids"] = [1, 3]
    cfg.write_text(yaml.safe_dump(settings))
    assert run_and_list_tasks(cfg, out, *(str(tasks) if arg == "TASKS" else arg for arg in args)) == expected


@pytest.mark.parametrize("args, message", [
    (["--site-config", "site_configs/gitlab.yml", "--task-ids", "1,2"], "Not tasks on gitlab: 1"),
    (["--site-config", "site_configs/reddit.yml"], "has no tasks on reddit"),
    (["--task-dir", "no_such_folder"], "No task files in"),
])
def test_a_selection_that_cannot_run_is_refused(tmp_path, args, message):
    cfg, _, out = setup_run(tmp_path)
    with pytest.raises(ValueError, match=message):
        run_and_list_tasks(cfg, out, *args)


def start(cfg, *args):
    """Run the command as given. Returns what the one run of the agent was started with, and its question or task."""
    seen = {}

    def fake_task(**kwargs):
        seen.update(kwargs, task=json.loads(kwargs["config_file"].read_text()))
        return {"task_id": seen["task"]["task_id"], "result": "Jane Austen", "execution_status": "completed",
                "agent_elapsed_sec": 2.0, "llm": {"cost": 0.001}}

    with patch("sys.argv", ["run.py", "--config", str(cfg), *args]), \
            patch("run._run_one_task_in_subprocess", side_effect=fake_task):
        run.main()
    return seen


def setup_results(tmp_path):
    cfg, _tasks, _out = setup_run(tmp_path)
    settings = yaml.safe_load(cfg.read_text())
    settings["e2e"]["results_dir"] = str(tmp_path / "results")
    cfg.write_text(yaml.safe_dump(settings))
    return cfg


def test_the_site_config_gives_the_table_spec_and_an_option_replaces_it(tmp_path):
    cfg = setup_results(tmp_path)
    site = ["--site-config", "site_configs/gitlab.yml"]
    assert start(cfg, *site)["exploration_config"] == "table_specs/gitlab_config.json"
    assert start(cfg, *site, "--exploration-config", "other.json")["exploration_config"] == "other.json"


def test_a_question_runs_on_the_start_page_of_the_website_without_grading(tmp_path, capsys):
    cfg = setup_results(tmp_path)
    seen = start(cfg, "--site-config", "site_configs/quotes.yml", "--question", "Who wrote it?")
    assert seen["task"] == {"task_id": 0, "sites": ["quotes"], "intent": "Who wrote it?", "eval": None,
                            "start_url": "https://quotes.toscrape.com", "storage_state": None}
    assert seen["exploration_config"] == "table_specs/quotes_config.json" and seen["config"].e2e.read_only
    [folder] = (tmp_path / "results").iterdir()
    assert folder.name.endswith("_question") and seen["artifact_dir"] == folder
    assert "Answer:\nJane Austen" in capsys.readouterr().out
    assert not (folder / "e2e_summary.json").exists()       # there is no score
    seen = start(cfg, "--site-config", "site_configs/shopping.yml", "--question", "What is in my cart?")
    assert seen["task"]["storage_state"] == "./.auth/shopping_state.json" and not seen["config"].e2e.read_only


@pytest.mark.parametrize("args, message", [
    ([], "give the website with --site-config"),
    (["--question", "Who?"], "--question needs --site-config"),
    (["--question", " ", "--site-config", "site_configs/quotes.yml"], "--question is empty"),
    (["--question", "Who?", "--site-config", "site_configs/quotes.yml", "--task-ids", "1"], "does not go with --task-ids"),
    (["--multi-site", "--site-config", "site_configs/map.yml"], "--multi-site does not go with --site-config"),
    (["--multi-site"], "give the website with --site-config, or a table spec with --exploration-config"),
    (["--site-config", "NO_SPEC"], "names no table_spec"),
    (["--site-config", "LOST_SPEC"], "does not exist"),
])
def test_options_that_do_not_go_together_are_refused(tmp_path, capsys, args, message):
    cfg = setup_results(tmp_path)
    short = "name: books\nurl: https://books.example\ntable_prefix: books_\n"
    (tmp_path / "NO_SPEC").write_text(short)
    (tmp_path / "LOST_SPEC").write_text(short + "table_spec: nowhere.json\n")
    with pytest.raises(SystemExit):
        start(cfg, *(str(tmp_path / arg) if arg.endswith("_SPEC") else arg for arg in args))
    assert message in capsys.readouterr().err
    assert not (tmp_path / "results").exists()
