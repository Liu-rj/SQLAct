import tempfile
import threading
import unittest
import queue
import signal
from pathlib import Path
from unittest.mock import Mock, patch

from browser_env import create_id_based_action

from sqlact.env import (
    MaxStepsExceededError,
    TrajectoryTerminatedError,
    WebArenaEnvironmentWrapper,
)
from evaluation_harness.evaluators import _log_excerpt
from run import (
    _create_run_dir,
    _evaluated_answer,
    _iter_task_records,
    _resolve_output_path,
    _task_artifact_dir,
    _task_result_payload,
    _terminate_task_process,
    _wait_for_subprocess_result,
)


class FakePage:
    def __init__(self):
        self.url = "http://example.test/start"
        self.screenshots = []

    def screenshot(self, *, path, full_page, timeout=None):
        self.screenshots.append((Path(path).name, full_page))
        Path(path).write_bytes(b"image")


class FakeBrowserEnv:
    def __init__(self):
        self.page = FakePage()

    def step(self, action):
        return {"text": "next state"}, 0.0, False, False, {}

    def get_page_client(self, page):
        return object()


class RunArtifactTest(unittest.TestCase):
    def test_cli_passes_read_only_and_timeout_to_task(self):
        from run import main
        from runner_utils.llm_config import AGENT_STAGES
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_file = root / "runner.yml"
            config_file.write_text(
                json.dumps(
                    {
                        "model": "test-model",
                        "e2e": {},
                        "agent": {
                            "stages": {
                                name: {"thinking": None, "reasoning_effort": None}
                                for name in AGENT_STAGES
                            }
                        },
                    }
                )
            )
            with (
                patch(
                    "sys.argv",
                    [
                        "run.py",
                        "--config",
                        str(config_file),
                        "--exploration-config",
                        "table_specs/shopping_config.json",
                        "--run-dir",
                        str(root / "output"),
                        "--read-only",
                        "--task-timeout-sec",
                        "123",
                        "--no-refresh-auth",
                    ],
                ),
                patch("run._resolve_task_config_files", return_value=[Path("1.json")]),
                patch(
                    "run._load_task_config",
                    return_value={
                        "task_id": 1,
                        "sites": ["shopping"],
                        "intent": "test task",
                    },
                ),
                patch(
                    "run._run_one_task_in_subprocess", return_value={"task_id": 1}
                ) as task,
                patch("run._write_summary"),
            ):
                main()
            self.assertTrue(task.call_args.kwargs["config"].e2e.read_only)
            self.assertEqual(task.call_args.kwargs["config"].e2e.task_timeout_sec, 123)
            self.assertEqual(task.call_args.kwargs["task_timeout_sec"], 123)

    class _ResultQueue:
        def __init__(self, value=None):
            self.value = value

        def get(self, timeout):
            if self.value is not None:
                value, self.value = self.value, None
                return value
            raise queue.Empty

    class _Process:
        def __init__(self, alive=True):
            self.alive = alive
            self.pid = None
            self.terminated = False
            self.killed = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated = True
            self.alive = False

        def kill(self):
            self.killed = True
            self.alive = False

        def join(self, timeout=None):
            return None

    def test_subprocess_wait_returns_result_before_deadline(self):
        process = self._Process(alive=True)
        record, timed_out = _wait_for_subprocess_result(
            process, self._ResultQueue({"task_id": 1}), timeout_sec=1
        )
        self.assertEqual(record, {"task_id": 1})
        self.assertFalse(timed_out)
        self.assertFalse(process.terminated)

    def test_subprocess_wait_marks_timeout_and_terminates_process(self):
        process = self._Process(alive=True)
        record, timed_out = _wait_for_subprocess_result(
            process, self._ResultQueue(), timeout_sec=0.01
        )
        self.assertIsNone(record)
        self.assertTrue(timed_out)
        _terminate_task_process(process)
        self.assertTrue(process.terminated)
        self.assertFalse(process.alive)

    def test_timeout_uses_isolated_process_group_when_available(self):
        from unittest.mock import patch

        process = self._Process(alive=True)
        process.pid = 1234
        with (
            patch("run.os.getpgid", return_value=1234),
            patch("run.os.killpg") as killpg,
        ):
            _terminate_task_process(process)
        self.assertEqual(
            [call.args for call in killpg.call_args_list],
            [(1234, signal.SIGTERM), (1234, signal.SIGKILL)],
        )
        self.assertFalse(process.terminated)

    def test_timeout_signal_flushes_deferred_task_log(self):
        import multiprocessing as mp
        import time

        import run

        def slow_task(**kwargs):
            print("planning started")
            run._TERMINATION_FLUSHES.insert(
                0,
                lambda: (kwargs["artifact_dir"] / "execution_trace.jsonl").write_text(
                    '{"phase": "planning"}\n'
                ),
            )
            time.sleep(30)

        with tempfile.TemporaryDirectory() as tmp, patch("run._run_one_task", slow_task):
            artifact_dir = Path(tmp)
            process = mp.get_context("fork").Process(
                target=run._run_one_task_child,
                args=(mp.get_context("fork").Queue(),),
                kwargs={
                    "config_file": Path("task.json"),
                    "config_dict": {},
                    "model": "m",
                    "exploration_config": "",
                    "include_call_details": False,
                    "artifact_dir": artifact_dir,
                },
            )
            process.start()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not (artifact_dir / "task.log").exists():
                time.sleep(0.05)
            time.sleep(0.5)  # let the child reach the sleeping task
            _terminate_task_process(process)
            self.assertIn("planning started", (artifact_dir / "task.log").read_text())
            self.assertIn("[terminated]", (artifact_dir / "task.log").read_text())
            self.assertEqual(
                (artifact_dir / "execution_trace.jsonl").read_text(),
                '{"phase": "planning"}\n',
            )

    def test_termination_flush_failures_do_not_block_exit(self):
        import run

        written = []
        saved = list(run._TERMINATION_FLUSHES)
        run._TERMINATION_FLUSHES[:] = [
            lambda: written.append("trace"),
            lambda: 1 / 0,
            lambda: written.append("log"),
        ]
        try:
            with patch("run.os._exit") as exit_:
                run._flush_on_termination(signal.SIGTERM, None)
        finally:
            run._TERMINATION_FLUSHES[:] = saved
        self.assertEqual(written, ["trace", "log"])
        exit_.assert_called_once_with(128 + signal.SIGTERM)

    def test_runs_tasks_with_bounded_parallelism(self):
        barrier = threading.Barrier(2)

        def run_task(config_file):
            barrier.wait(timeout=1)
            return {"task_id": int(config_file.stem)}

        records = list(
            _iter_task_records(
                [Path("50.json"), Path("263.json")],
                workers=2,
                run_task=run_task,
            )
        )

        self.assertEqual(
            {record["task_id"] for _, record in records},
            {50, 263},
        )

    def test_task_result_preserves_complete_evaluation_config(self):
        payload = _task_result_payload(
            {"task_id": 1, "result": "done"},
            {
                "eval": {
                    "eval_types": ["url_match"],
                    "reference_answers": None,
                    "reference_url": "http://example.test/category.html",
                    "program_html": [],
                    "url_note": "GOLD in PRED",
                }
            },
        )

        self.assertEqual(
            payload["evaluation"],
            {
                "eval_types": ["url_match"],
                "reference_answers": None,
                "reference_url": "http://example.test/category.html",
                "program_html": [],
                "url_note": "GOLD in PRED",
            },
        )

    def test_run_and_task_paths_are_scoped_to_one_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            first = _create_run_dir(results_dir)
            second = _create_run_dir(results_dir)

            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, results_dir)
            self.assertEqual(
                _resolve_output_path("shopping_metrics.jsonl", first, "metrics.jsonl"),
                first / "shopping_metrics.jsonl",
            )
            self.assertEqual(
                _task_artifact_dir(first, 21),
                first / "tasks" / "task_21",
            )

    def test_captures_initial_and_post_step_screenshots_with_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = WebArenaEnvironmentWrapper.__new__(WebArenaEnvironmentWrapper)
            env.webarena_env = FakeBrowserEnv()
            env.steps = 0
            env.max_steps = 3
            env.is_done = False
            env.reward = 0.0
            env.terminated = False
            env.obs = {"text": "initial state"}
            env.info = {}
            env.trajectory = []
            env.update_webarena_metrics = lambda action=None: None

            steps_dir = Path(tmp) / "steps"
            env._initialize_artifact_capture(steps_dir)
            env.step("click [42]")

            self.assertTrue((steps_dir / "step_000_initial.png").exists())
            self.assertTrue((steps_dir / "step_001.png").exists())
            self.assertEqual(
                (steps_dir / "steps.txt").read_text().splitlines(),
                [
                    "[Initial] http://example.test/start",
                    "[Step 1] click [42]",
                ],
            )
            self.assertEqual(
                env.webarena_env.page.screenshots,
                [("step_000_initial.png", False), ("step_001.png", False)],
            )

    def test_rejects_actions_after_trajectory_termination(self):
        env = WebArenaEnvironmentWrapper.__new__(WebArenaEnvironmentWrapper)
        env.is_done = True
        env.steps = 3

        with self.assertRaises(TrajectoryTerminatedError):
            env.step("click [42]")

        self.assertEqual(env.steps, 3)

    def test_terminal_evaluation_runs_only_once(self):
        env = WebArenaEnvironmentWrapper.__new__(WebArenaEnvironmentWrapper)
        env.webarena_env = FakeBrowserEnv()
        env.config_file = "task.json"
        env.is_done = False
        env.reward = 0.0
        env.obs = {"text": "state"}
        env.info = {}
        env.trajectory = []
        evaluator = Mock(return_value=1.0)

        with patch("sqlact.env.evaluator_router", return_value=evaluator):
            env.update_webarena_metrics(create_id_based_action("stop [done]"))
            env.update_webarena_metrics()

        evaluator.assert_called_once()
        self.assertEqual(env.reward, 1.0)

    def test_max_steps_still_terminates_and_evaluates_once(self):
        env = WebArenaEnvironmentWrapper.__new__(WebArenaEnvironmentWrapper)
        env.webarena_env = FakeBrowserEnv()
        env.config_file = "task.json"
        env.steps = 0
        env.max_steps = 0
        env.is_done = False
        env.reward = 0.0
        env.obs = {"text": "state"}
        env.info = {}
        env.trajectory = []
        env.steps_summary_path = None
        env.artifact_dir = None
        evaluator = Mock(return_value=0.0)

        with patch("sqlact.env.evaluator_router", return_value=evaluator):
            with self.assertRaises(MaxStepsExceededError):
                env.step("click [42]")

        self.assertTrue(env.is_done)
        evaluator.assert_called_once()
        self.assertEqual(_evaluated_answer(env), "N/A")

    def test_evaluated_answer_is_the_stop_action_not_the_returned_text(self):
        env = WebArenaEnvironmentWrapper.__new__(WebArenaEnvironmentWrapper)
        env.webarena_env = FakeBrowserEnv()
        env.config_file = "task.json"
        env.is_done = False
        env.reward = 0.0
        env.obs = {"text": "state"}
        env.info = {}
        env.trajectory = []
        self.assertIsNone(_evaluated_answer(env))
        self.assertIsNone(_evaluated_answer(None))

        with patch("sqlact.env.evaluator_router", return_value=Mock(return_value=1.0)):
            env.stop_with_answer("N/A")  # what a declined plan submits; it returns its reason

        self.assertEqual(_evaluated_answer(env), "N/A")

    def test_evaluator_log_excerpt_is_bounded(self):
        excerpt = _log_excerpt("<style>" + "x" * 1000, max_chars=40)

        self.assertLess(len(excerpt), 100)
        self.assertIn("chars truncated", excerpt)


class SummaryModelsTest(unittest.TestCase):
    def test_summary_uses_models_from_records(self):
        import json
        import run as run_module

        records = [
            {
                "task_id": 1,
                "reward": 1.0,
                "model": "agent/model",
                "llm": {"by_source": {"litellm": {"calls": 3}}},
                "judge_calls": [{"kind": "fuzzy_match", "model": "judge/model"}],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            run_module._write_summary(path, records)
            summary = json.loads(path.read_text())
        self.assertEqual(summary["model"], "agent/model")
        self.assertEqual(summary["judge_model"], "judge/model")
        self.assertEqual(summary["llm"]["calls"], 3)

    def test_summary_lists_mixed_models_from_resumed_records(self):
        import json
        import run as run_module

        records = [
            {"task_id": 1, "reward": 1.0, "model": "agent/old", "llm": {}},
            {"task_id": 2, "reward": 0.0, "model": "agent/new", "llm": {}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            run_module._write_summary(path, records)
            summary = json.loads(path.read_text())
        self.assertEqual(summary["model"], ["agent/new", "agent/old"])

    def test_summary_handles_missing_judge_calls(self):
        import json
        import run as run_module

        records = [{"task_id": 1, "reward": 0.5, "model": "m", "llm": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            run_module._write_summary(path, records)
            summary = json.loads(path.read_text())
        self.assertEqual(summary["model"], "m")
        self.assertEqual(summary["judge_model"], [])
