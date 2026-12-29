import argparse
import io
import json
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import yaml
from runner_utils.run_naming import create_run_dir

from sqlact import Agent
from sqlact.env import WebArenaEnvironmentWrapper
from browser_env.actions import ActionTypes
from evaluation_harness.llm_metrics import (
    get_llm_metrics,
    install_litellm_metrics_callback,
    reset_llm_metrics,
    set_shared_accounting,
)
from runner_utils.process_lifetime import exit_with_parent
from runner_utils.login import LoginError, ensure_signed_in
from runner_utils.site_config import find_site, load_site
from runner_utils.task_accounting import TaskAccounting, supervision_expired
from evaluation_harness.helper_functions import (
    get_judge_calls,
    configure_evaluator,
    reset_judge_calls,
)
from runner_utils.llm_config import resolve_llm_configs, resolve_agent_stages, shared_agent_config
from runner_utils.run_records import (
    RunJournal,
    task_identity,
    task_label,
    result_state,
    task_summary,
    print_llm_configuration,
)


DEFAULT_TASK_TIMEOUT_SEC = 1200.0


class DotDict(SimpleNamespace):
    """A run config whose keys are read as attributes (config.env.headless), at every level."""

    def __init__(self, values: dict[str, Any]):
        super().__init__(**{key: DotDict(value) if isinstance(value, dict) else value for key, value in values.items()})

    def to_dict(self) -> dict[str, Any]:
        return {key: value.to_dict() if isinstance(value, DotDict) else value for key, value in vars(self).items()}


class _TeeTextIO:
    """Write task output to both the parent console and a task log file."""

    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()

    def isatty(self) -> bool:
        return any(
            getattr(stream, "isatty", lambda: False)() for stream in self.streams
        )


# Flushes run when a timed-out task receives SIGTERM, before the runner's
# SIGKILL grace period ends. Output is otherwise deferred to keep file I/O out
# of agent latency, so a timeout would lose the log and trace.
_TERMINATION_FLUSHES: list[Callable[[], None]] = []


def _flush_on_termination(signum, _frame) -> None:
    for flush in list(_TERMINATION_FLUSHES):
        try:
            flush()
        except BaseException:
            pass
    os._exit(128 + signum)


def _redirect_logging_streams(stream) -> None:
    """Include already-configured Python loggers in the per-task log."""
    loggers = [logging.getLogger()]
    loggers.extend(
        logger
        for logger in logging.root.manager.loggerDict.values()
        if isinstance(logger, logging.Logger)
    )
    for logger in loggers:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(
                handler, logging.FileHandler
            ):
                handler.setStream(stream)


def _dot_get(obj: Any, key: str, default: Any = None) -> Any:
    return getattr(obj, key, default)


def resolve_http_concurrency(cli_value: Any, config_value: Any) -> int:
    """Requests one task may have in flight to the site (default 1)."""
    value = int(cli_value if cli_value is not None else config_value if config_value is not None else 1)
    if value < 1:
        raise ValueError("--http-concurrency must be at least 1")
    return value


def _task_sort_key(path: Path) -> tuple[int, str]:
    try:
        return int(path.stem), path.stem
    except ValueError:
        return 10**9, path.stem


def _normalize_task_ids(value: Any) -> Any:
    if isinstance(value, str) and "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    return value


def _load_task_config(path: Path) -> dict[str, Any]:
    with path.open("r") as f:
        return json.load(f)


def _sign_in(config_files: list[Path], given_site=None) -> None:
    """Make sure that the login states of these tasks are there and valid.

    The name of a login state holds the websites, as in .auth/gitlab.reddit_state.json. Their site configs, or the
    given one, say how to sign in.
    """
    states = {Path(state) for path in config_files if (state := _load_task_config(path).get("storage_state"))}
    for state in sorted(states, key=str):
        names = state.name.removesuffix("_state.json").split(".")
        ensure_signed_in(state, [find_site(name, given_site) for name in names])


def _resolve_task_config_files(
    config: DotDict, cli_task_ids: str | None, cli_task_dir: str | None = None, site: str | None = None
) -> list[Path]:
    """The files of the tasks to run.

    --task-ids names the tasks. Without it, --task-dir and `site` run every task of the folder. When none of the three
    is given, the run config's task_ids are used. `site` then keeps only the tasks on that website: the name in
    --site-config, or "multi" for --multi-site.
    """
    if cli_task_ids is None and (cli_task_dir or site):
        cli_task_ids = "all"
    task_ids = _normalize_task_ids(
        cli_task_ids if cli_task_ids is not None else config.env.task_ids
    )
    relative_task_dir = cli_task_dir or _dot_get(config.env, "relative_task_dir", "webarena/tasks")
    task_dir = Path("task_configs") / relative_task_dir

    run_all = task_ids in ("all", ["all"])
    if run_all:
        config_files = sorted(task_dir.glob("*.json"), key=_task_sort_key)
        if not config_files:
            raise ValueError(f"No task files in {task_dir}. Write them with: python -m task_configs.generate_tasks")
    else:
        if isinstance(task_ids, (int, str)):
            task_ids = [task_ids]
        config_files = [task_dir / f"{task_id}.json" for task_id in task_ids]
    if site is None:
        return config_files

    place = "two websites" if site == "multi" else site
    selected = [path for path in config_files if _is_on_site(_load_task_config(path)["sites"], site)]
    if not run_all and len(selected) < len(config_files):
        others = ", ".join(path.stem for path in config_files if path not in selected)
        raise ValueError(f"Not tasks on {place}: {others}")
    if not selected:
        raise ValueError(f"{task_dir} has no tasks on {place}")
    return selected


def _is_question(task_config: dict[str, Any]) -> bool:
    """Whether this is a --question, which has no expected answer to check (_answer_question)."""
    return "eval" in task_config and task_config["eval"] is None


def _is_on_site(task_sites: list[str], site: str) -> bool:
    """Whether a task is on this website alone (multi: on two websites), by the sites its task file lists."""
    return len(task_sites) > 1 if site == "multi" else task_sites == [site]


def _create_run_dir(results_dir: Path, requested: str | None = None, note="sqlact") -> Path:
    return create_run_dir(results_dir, requested, note)


def _resolve_output_path(
    path_value: str | None, run_dir: Path, default_name: str
) -> Path:
    filename = Path(path_value).name if path_value else default_name
    return run_dir / filename


def _task_artifact_dir(run_dir: Path, task_id: int) -> Path:
    return run_dir / "tasks" / f"task_{task_id}"


def _task_result_payload(
    record: dict[str, Any], task_config: dict[str, Any]
) -> dict[str, Any]:
    """Add the task's complete benchmark evaluation metadata to its result."""
    result = dict(record)
    result["evaluation"] = task_config.get("eval", {})
    return result


def _llm_snapshot(config, model):
    agent, evaluator = resolve_llm_configs(config, agent_model=model)
    return {
        "agent": shared_agent_config(agent),
        "agent_stages": {
            name: settings.to_dict()
            for name, settings in resolve_agent_stages(config, agent).items()
        },
        "evaluator": evaluator.to_dict(),
    }


def _record_configuration(record, config, model):
    settings = _llm_snapshot(config, model)
    record.update(
        model=model,
        evaluator_model=settings["evaluator"]["model"],
        llm_config=settings,
        invocation_id=_dot_get(config, "invocation_id"),
    )
    return record


def _read_recorded_task_ids(metrics_path: Path) -> set[int]:
    recorded: set[int] = set()
    for record in _read_jsonl_records(metrics_path):
        if "task_id" in record:
            recorded.add(int(record["task_id"]))
    return recorded


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records

    with path.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(value, f, indent=2, ensure_ascii=True)


def _write_summary(path: Path, records: list[dict[str, Any]]) -> None:
    rewards = [float(record.get("reward") or 0.0) for record in records]
    total_llm = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost": 0.0,
        "elapsed_sec": 0.0,
    }
    total_eval_llm = dict(total_llm)
    for record in records:
        llm = record.get("llm", {})
        by_source = llm.get("by_source") or {}
        if by_source:
            # Agent usage is recorded under "litellm"; LLM-based evaluation
            # under "evaluation" — keep them separate in the summary.
            agent_usage = by_source.get("litellm", {})
            eval_usage = by_source.get("evaluation", {})
        else:
            # Records written before source separation: count all as agent.
            agent_usage, eval_usage = llm, {}
        for key in total_llm:
            total_llm[key] += agent_usage.get(key, 0) or 0
            total_eval_llm[key] += eval_usage.get(key, 0) or 0

    agent_models = sorted(
        {str(record.get("model")) for record in records if record.get("model")}
    )
    judge_models = sorted(
        {
            str(call.get("model"))
            for record in records
            for call in (record.get("judge_calls") or [])
            if call.get("model")
        }
    )

    configured_judges = sorted(
        {r["evaluator_model"] for r in records if r.get("evaluator_model")}
    )
    by_site = {}
    for record in records:
        site = "+".join(sorted(record.get("sites") or [])) or "unknown"
        group = by_site.setdefault(
            site, {"task_ids": [], "num_success": 0, "reward_sum": 0.0}
        )
        group["task_ids"].append(record["task_id"])
        group["num_success"] += float(record.get("reward") or 0) == 1.0
        group["reward_sum"] += float(record.get("reward") or 0)
    for group in by_site.values():
        group["num_tasks"] = len(group["task_ids"])
        group["average_reward"] = group.pop("reward_sum") / group["num_tasks"]

    summary = {
        "evaluator_model": configured_judges[0]
        if len(configured_judges) == 1
        else configured_judges,
        "configured_evaluator_models": configured_judges,
        "tasks": [task_summary(record) for record in records],
        "by_site": by_site,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_tasks": len(records),
        "model": agent_models[0] if len(agent_models) == 1 else agent_models,
        "judge_model": judge_models[0] if len(judge_models) == 1 else judge_models,
        "num_success": sum(1 for reward in rewards if reward == 1.0),
        "average_reward": sum(rewards) / len(rewards) if rewards else 0.0,
        "timing_versions": sorted({record.get("timing_version", 1) for record in records}),
        "total_elapsed_sec": sum(record.get("total_elapsed_sec", record.get("elapsed_sec", 0.0)) for record in records),
        "total_agent_elapsed_sec": sum(record.get("agent_elapsed_sec", record.get("elapsed_sec", 0.0)) for record in records),
        "mean_agent_elapsed_sec": sum(record.get("agent_elapsed_sec", record.get("elapsed_sec", 0.0)) for record in records) / len(records) if records else 0.0,
        "token_accounting": "Sum of returned API usage, including cached input and output; abnormal termination may be a lower bound",
        "llm": total_llm,
        "llm_evaluation": total_eval_llm,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)


def _empty_llm_metrics() -> dict[str, Any]:
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cost": 0.0,
        "elapsed_sec": 0.0,
    }


def _subprocess_failure_record(
    *,
    config_file: Path,
    model: str,
    exploration_config: str,
    started_at: str,
    elapsed_sec: float,
    error: str,
    artifact_dir: Path,
    error_traceback: str | None = None,
) -> dict[str, Any]:
    task_config = _load_task_config(config_file)
    return {
        "task_id": task_config["task_id"],
        "sites": task_config.get("sites"),
        "intent": task_config.get("intent"),
        "config_file": str(config_file),
        "model": model,
        "exploration_config": exploration_config,
        "started_at": started_at,
        "elapsed_sec": elapsed_sec,
        "reward": 0.0,
        "success": False,
        "num_browser_actions": 0,
        "final_url": None,
        "status": None,
        "result": "",
        "llm": _empty_llm_metrics(),
        "artifact_dir": str(artifact_dir),
        "error": error,
        "traceback": error_traceback,
    }


def _wait_for_subprocess_result(
    process,
    result_queue,
    timeout_sec: float | None,
    accounting=None,
    evaluation_timeout_sec=120,
) -> tuple[dict[str, Any] | None, bool]:
    """Wait for one task result, returning ``(record, timed_out)``.

    A non-positive timeout disables the wall-clock limit.  The polling loop
    uses ``monotonic`` time so system clock adjustments cannot extend a task.
    """
    deadline = None
    if timeout_sec is not None and float(timeout_sec) > 0:
        deadline = time.monotonic() + float(timeout_sec)

    while True:
        wait_sec = .2 if accounting is not None else 1.0
        if accounting is not None:
            if supervision_expired(accounting.read(), timeout_sec, evaluation_limit=evaluation_timeout_sec):
                return None, True
        elif deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, True
            wait_sec = min(wait_sec, remaining)
        try:
            return result_queue.get(timeout=wait_sec), False
        except queue.Empty:
            if not process.is_alive():
                return None, False


def _terminate_task_process(process) -> None:
    """Terminate a timed-out task and reap it without leaving a live child."""
    process_group_id = getattr(process, "pid", None)
    isolated_group = False
    if process_group_id:
        try:
            # A child calls setsid() before creating Playwright/Node/Chromium.
            # Never signal an inherited group: it may contain other workers.
            isolated_group = os.getpgid(process_group_id) == process_group_id
        except (ProcessLookupError, PermissionError, OSError):
            isolated_group = False

    if process.is_alive():
        if isolated_group:
            try:
                os.killpg(process_group_id, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                isolated_group = False
        if not isolated_group:
            process.terminate()
    process.join(timeout=5)
    if process.is_alive():
        if isolated_group:
            try:
                os.killpg(process_group_id, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                isolated_group = False
        if not isolated_group:
            kill = getattr(process, "kill", None)
            if callable(kill):
                kill()
            else:
                process.terminate()
        process.join(timeout=5)


def _evaluated_answer(env) -> str | None:
    """The answer the evaluator grades: the trajectory's stop action, which is not always the
    agent's returned text (a declined plan or a failed run returns its reason but submits N/A)."""
    for item in reversed(getattr(env, "trajectory", None) or []):
        if isinstance(item, dict) and item.get("action_type") == ActionTypes.STOP:
            return item.get("answer")
    return None


def _run_one_task(
    *,
    config_file: Path,
    config: DotDict,
    model: str,
    exploration_config: str,
    include_call_details: bool,
    artifact_dir: Path,
    accounting=None,
) -> dict[str, Any]:
    task_config = _load_task_config(config_file)
    task_id = task_config["task_id"]
    agent_settings, evaluator_settings = resolve_llm_configs(config, agent_model=model)
    configure_evaluator(evaluator_settings)
    reset_judge_calls()
    print(f"Start Executing {task_label(task_identity(config_file, task_config))}.")
    print_llm_configuration(_llm_snapshot(config, model))
    print(f"Task intent: {task_config.get('intent', '')}")

    # Reddit limits how often a user can post. reddit_post_delay_sec waits
    # before each task that posts; it is off by default.
    e2e_config = _dot_get(config, "e2e", DotDict({}))
    reddit_post_delay_sec = float(_dot_get(e2e_config, "reddit_post_delay_sec", 0) or 0)
    if reddit_post_delay_sec > 0 and task_id in list(range(600, 650)) + list(
        range(681, 689)
    ):
        print(f"Reddit post task. Sleep {reddit_post_delay_sec:g} seconds.")
        time.sleep(reddit_post_delay_sec)

    reset_llm_metrics()
    start_time = time.monotonic()
    started_at = datetime.now().isoformat(timespec="seconds")
    env = None
    status: Any = None
    result: Any = None
    error: str | None = None
    error_traceback: str | None = None
    final_url: str | None = None
    reward = 0.0
    steps = 0
    agent = None
    agent_start = agent_end = None
    setup_elapsed_sec = evaluation_elapsed_sec = finalization_elapsed_sec = 0.0
    execution_status, eval_status, eval_error = "setup_error", "not_run", None
    own_accounting = accounting is None
    if accounting is None:
        accounting = TaskAccounting(artifact_dir / ".live_accounting", create=True)
    set_shared_accounting(accounting)

    def finish_agent():
        nonlocal agent_end, execution_status
        if agent_start is None or agent_end is not None:
            return
        agent_end = time.monotonic()
        deadline = getattr(env, "task_deadline", None)
        execution_status = "timed_out" if deadline and agent_end >= deadline else "completed"
        page = getattr(getattr(env, "webarena_env", None), "page", None)
        if page is None and hasattr(env, "page"):
            page = env.page
        if page is not None and getattr(page, "is_closed", lambda: False)():
            execution_status = "browser_crash"
        accounting.stop_agent(execution_status, ended=agent_end)

    try:
        env = WebArenaEnvironmentWrapper(
            config_file=str(config_file),
            max_browser_rows=config.env.max_browser_rows,
            max_steps=_dot_get(config, "max_steps", 20),
            slow_mo=_dot_get(config.env, "slow_mo", 1),
            observation_type=_dot_get(
                config.env, "observation_type", "accessibility_tree"
            ),
            current_viewport_only=not config.env.fullpage,
            viewport_size={
                "width": _dot_get(config.env, "viewport_width", 1920),
                "height": _dot_get(config.env, "viewport_height", 1080),
            },
            headless=_dot_get(config.env, "headless", True),
            global_config=config,
            artifact_dir=artifact_dir / "steps",
        )

        agent = Agent(
            model,
            exploration_config_path=exploration_config,
            llm_config=agent_settings,
            stage_configs=resolve_agent_stages(config, agent_settings),
            # SQLAct (sqlact/sqlact.py): the most turns a task may take, from the run config's top-level `sqlact:` section.
            sqlact_turns=int(_dot_get(_dot_get(config, "sqlact", None), "turns", 10) or 10),
        )

        def flush_trace(agent=agent):
            context = getattr(agent, "context", None)
            if context is not None and context.trace:
                context.record("terminated", reason="task process received SIGTERM")
                (artifact_dir / "execution_trace.jsonl").write_text("".join(
                    json.dumps(event, ensure_ascii=False, default=str) + "\n"
                    for event in context.trace))

        _TERMINATION_FLUSHES.insert(0, flush_trace)
        env.read_only = bool(_dot_get(e2e_config, "read_only", False))
        env.http_concurrency = int(_dot_get(e2e_config, "http_concurrency", 1) or 1)
        env.defer_evaluation = True
        env.defer_artifacts = True
        env.on_agent_finished = finish_agent
        timeout_sec = float(
            _dot_get(e2e_config, "task_timeout_sec", DEFAULT_TASK_TIMEOUT_SEC) or 0
        )
        objective = env.get_objective()
        setup_elapsed_sec = time.monotonic() - start_time
        agent_start = accounting.start_agent(timeout_sec)
        env.task_deadline = agent_start + timeout_sec if timeout_sec > 0 else None
        result = agent.act(objective=objective, env=env)
        finish_agent()
        env.task_deadline = None
        agent.context.deadline = None
        status = env.status()
        steps = env.steps
        final_url = env.get_url()
        finalization_start = time.monotonic()
        (artifact_dir / "answer.txt").write_text(str(result))
        outcome = getattr(env, "agent_outcome", None)
        if isinstance(outcome, dict):
            outcome["answer"] = str(result)
        agent.save_artifacts(env)
        finalization_elapsed_sec += time.monotonic() - finalization_start
        if execution_status == "completed" and not _is_question(task_config):
            evaluation_start = time.monotonic()
            accounting.update(phase="evaluation", evaluation_started=evaluation_start)
            env.evaluate()
            evaluation_elapsed_sec = time.monotonic() - evaluation_start
            eval_status, eval_error = env.eval_status, env.eval_error
            reward = float(env.reward)
        else:
            reward = 0.0
        accounting.update(phase="finalizing", evaluation_elapsed_sec=evaluation_elapsed_sec,
                          eval_status=eval_status, reward=reward)
        status = env.status()
        print(result)
        if not _is_question(task_config):
            print("reward:", reward)
    except Exception as exc:
        finish_agent()
        if execution_status == "completed":
            execution_status = "failed"
        error = repr(exc)
        error_traceback = traceback.format_exc()
        print(error_traceback)
        if env is not None:
            reward = float(getattr(env, "reward", 0.0) or 0.0)
            steps = int(getattr(env, "steps", 0) or 0)
            try:
                final_url = env.get_url()
            except Exception:
                final_url = None
    finally:
        _TERMINATION_FLUSHES[:] = [
            flush for flush in _TERMINATION_FLUSHES
            if getattr(flush, "__name__", "") != "flush_trace"
        ]
        finish_agent()
        agent_elapsed_sec = agent_end - agent_start if agent_start is not None else 0.0
        llm_metrics = get_llm_metrics(include_calls=include_call_details)
        cleanup_start = time.monotonic()
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        cleanup_elapsed_sec = time.monotonic() - cleanup_start
        total_elapsed_sec = time.monotonic() - start_time
        set_shared_accounting(None)
        if own_accounting:
            accounting.close()

    return {
        "task_id": task_id,
        "sites": task_config.get("sites"),
        "intent": task_config.get("intent"),
        "config_file": str(config_file),
        "model": model,
        "exploration_config": exploration_config,
        "started_at": started_at,
        "timing_version": 2,
        "elapsed_sec": agent_elapsed_sec,
        "agent_elapsed_sec": agent_elapsed_sec,
        "total_elapsed_sec": total_elapsed_sec,
        "setup_elapsed_sec": setup_elapsed_sec,
        "evaluation_elapsed_sec": evaluation_elapsed_sec,
        "finalization_elapsed_sec": finalization_elapsed_sec,
        "cleanup_elapsed_sec": cleanup_elapsed_sec,
        "execution_status": execution_status,
        "timed_out": execution_status == "timed_out",
        "eval_status": eval_status,
        "evaluation_error": eval_error,
        "reward": reward,
        "success": reward == 1.0,
        "num_browser_actions": steps,
        "final_url": final_url,
        "status": status,
        "result": str(result),
        "evaluated_answer": _evaluated_answer(env),
        "llm": llm_metrics,
        "judge_calls": get_judge_calls(),
        "artifact_dir": str(artifact_dir),
        "error": error,
        "traceback": error_traceback,
    }


def _run_one_task_child(
    result_queue: mp.Queue,
    *,
    config_file: Path,
    config_dict: dict[str, Any],
    model: str,
    exploration_config: str,
    include_call_details: bool,
    artifact_dir: Path,
    accounting_path=None,
) -> None:
    # Keep browser/Node descendants in a task-local process group so the
    # parent can enforce a wall-clock timeout without killing sibling workers.
    try:
        os.setsid()
    except (PermissionError, OSError):
        # Some embedding environments already isolate the child; the parent
        # verifies the group before using killpg and falls back safely.
        pass
    # The own session also hides runner signals; stop with the runner instead.
    exit_with_parent()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with (artifact_dir / "task.log").open("w", buffering=1) as log_file:
        buffer = io.StringIO()
        task_stdout = task_stderr = buffer

        def flush_log():
            log_file.write(buffer.getvalue())
            log_file.write("\n[terminated] task process received SIGTERM\n")
            log_file.flush()

        _TERMINATION_FLUSHES.append(flush_log)
        signal.signal(signal.SIGTERM, _flush_on_termination)
        with redirect_stdout(task_stdout), redirect_stderr(task_stderr):
            _redirect_logging_streams(task_stderr)
            install_litellm_metrics_callback()
            config = DotDict(config_dict)
            accounting = TaskAccounting(accounting_path) if accounting_path else None
            try:
                record = _run_one_task(
                    config_file=config_file,
                    config=config,
                    model=model,
                    exploration_config=exploration_config,
                    include_call_details=include_call_details,
                    artifact_dir=artifact_dir,
                    accounting=accounting,
                )
            except BaseException as exc:
                error_traceback = traceback.format_exc()
                print(error_traceback)
                record = _subprocess_failure_record(
                    config_file=config_file,
                    model=model,
                    exploration_config=exploration_config,
                    started_at=datetime.now().isoformat(timespec="seconds"),
                    elapsed_sec=0.0,
                    error=repr(exc),
                    artifact_dir=artifact_dir,
                    error_traceback=error_traceback,
                )
                record["llm"] = get_llm_metrics(include_calls=include_call_details)
            finally:
                set_shared_accounting(None)
                if accounting:
                    accounting.close()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        _TERMINATION_FLUSHES.clear()
        _TeeTextIO(sys.stdout, log_file).write(buffer.getvalue())
    result_queue.put(record)


def _run_one_task_in_subprocess(
    *,
    config_file: Path,
    config: DotDict,
    model: str,
    exploration_config: str,
    include_call_details: bool,
    artifact_dir: Path,
    task_timeout_sec: float | None = DEFAULT_TASK_TIMEOUT_SEC,
) -> dict[str, Any]:
    started_at = datetime.now().isoformat(timespec="seconds")
    start_time = time.time()
    task_config = _load_task_config(config_file)
    _write_json(artifact_dir / "task_config.json", task_config)
    _write_json(
        artifact_dir / "run_config.json",
        {
            "invocation_id": _dot_get(config, "invocation_id"),
            "llm_config": _llm_snapshot(config, model),
            "task": task_identity(config_file, task_config),
            "task_timeout_sec": task_timeout_sec,
            "exploration_config": exploration_config,
        },
    )
    ctx = mp.get_context("spawn")
    accounting = TaskAccounting(artifact_dir / ".live_accounting", create=True)
    evaluation_timeout_sec = float(_dot_get(_dot_get(config, "e2e", {}), "evaluation_timeout_sec", 120))
    result_queue = ctx.Queue(maxsize=1)
    process = ctx.Process(
        target=_run_one_task_child,
        kwargs={
            "result_queue": result_queue,
            "config_file": config_file,
            "config_dict": config.to_dict(),
            "model": model,
            "exploration_config": exploration_config,
            "include_call_details": include_call_details,
            "artifact_dir": artifact_dir,
            "accounting_path": str(accounting.path),
        },
    )
    process.start()

    record, timed_out = _wait_for_subprocess_result(
        process, result_queue, task_timeout_sec, accounting=accounting,
        evaluation_timeout_sec=evaluation_timeout_sec,
    )
    interrupted_at = time.monotonic()
    if timed_out:
        _terminate_task_process(process)
        record = _subprocess_failure_record(
            config_file=config_file,
            model=model,
            exploration_config=exploration_config,
            started_at=started_at,
            elapsed_sec=time.time() - start_time,
            error=(f"Task timed out after {float(task_timeout_sec):g} seconds"),
            artifact_dir=artifact_dir,
        )
        record["result"] = "N/A"
        record["timed_out"] = True
        record["timeout_sec"] = float(task_timeout_sec)
        record["status"] = {
            "done": True,
            "reward": 0.0,
            "success": 0.0,
            "num_actions": 0,
        }
        print(
            f"Task {record['task_id']} timed out after "
            f"{float(task_timeout_sec):g} seconds; reward=0."
        )
    else:
        process.join(timeout=5)
        if process.is_alive():
            _terminate_task_process(process)
    if record is None:
        record = _subprocess_failure_record(
            config_file=config_file,
            model=model,
            exploration_config=exploration_config,
            started_at=started_at,
            elapsed_sec=time.time() - start_time,
            error=f"Task subprocess exited without a result; exitcode={process.exitcode}",
            artifact_dir=artifact_dir,
        )
    _record_configuration(record, config, model)
    # Read the last complete shared snapshot even when the worker was killed.
    if timed_out or str(record.get("error", "")).startswith("Task subprocess exited without"):
        live = accounting.read()
        began = live.get("agent_started")
        agent_elapsed = live.get("agent_elapsed_sec", interrupted_at - began if began else 0.0)
        phase = live.get("phase", "setup")
        exec_status = "timed_out" if timed_out and phase == "agent" else live.get("execution_status", "setup_error")
        eval_status = "error" if phase == "evaluation" else live.get("eval_status", "not_run")
        reward = 0.0 if eval_status != "completed" else live.get("reward", 0.0)
        record.update(timing_version=2, elapsed_sec=agent_elapsed, agent_elapsed_sec=agent_elapsed,
                      total_elapsed_sec=time.time() - start_time,
                      setup_elapsed_sec=live.get("agent_started", interrupted_at) - live["created_at"],
                      execution_status=exec_status, eval_status=eval_status,
                      evaluation_error="Evaluation exceeded its independent budget" if phase == "evaluation" else None,
                      evaluation_elapsed_sec=interrupted_at - live["evaluation_started"] if phase == "evaluation" else live.get("evaluation_elapsed_sec", 0.0),
                      llm=live.get("llm", _empty_llm_metrics()), reward=reward, success=reward == 1,
                      timed_out=exec_status == "timed_out")
        if phase == "evaluation":
            record["error"] = None
            answer_path = artifact_dir / "answer.txt"
            if answer_path.exists():
                record["result"] = answer_path.read_text()
        if phase in ("post_agent", "finalizing"):
            record["cleanup_error"] = record.get("error")
            record["error"] = None
    accounting.close()
    if record.get("timing_version") == 2:
        record["total_elapsed_sec"] = time.time() - start_time
    task_config = _load_task_config(config_file)
    if _is_question(task_config):
        record.update(reward=None, success=None)
    _write_json(
        artifact_dir / "result.json",
        _task_result_payload(record, task_config),
    )
    return record


def _answer_question(args, config, model, run_dir, task_timeout_sec, refresh_auth):
    """Run the agent on --question. It writes the files of a task to the results folder, but there is no grading."""
    site = args.site_config
    question = run_dir / "question.json"
    _write_json(question, {
        "task_id": 0, "sites": [site.name], "intent": args.question, "start_url": site.url,
        "storage_state": f"./.auth/{site.name}_state.json" if site.login else None, "eval": None,
    })
    if refresh_auth:
        try:
            _sign_in([question], site)
        except LoginError as error:
            sys.exit(str(error))
    record = _run_one_task_in_subprocess(
        config_file=question, config=config, model=model, exploration_config=args.exploration_config,
        include_call_details=args.include_call_details, artifact_dir=run_dir, task_timeout_sec=task_timeout_sec)
    if record.get("execution_status") != "completed":
        sys.exit(f"The agent did not finish ({record.get('execution_status')}): {record.get('error')}. See {run_dir}")
    print(f"\nQuestion: {args.question}\n\nAnswer:\n{record['result']}\n\n"
          f"{record['agent_elapsed_sec']:.1f} s, ${record['llm']['cost']:.4f}. The SQL and all steps are in {run_dir}")


def _iter_task_records(
    config_files: list[Path],
    workers: int,
    run_task: Callable[[Path], dict[str, Any]],
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Run tasks with bounded concurrency and yield results in completion order."""
    if workers == 1:
        for config_file in config_files:
            yield config_file, run_task(config_file)
        return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_task, config_file): config_file
            for config_file in config_files
        }
        for future in as_completed(futures):
            config_file = futures[future]
            yield config_file, future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQLAct on a question, or on tasks and grade the results.")
    parser.add_argument("--model", type=str, default=None, help="Override agent.model")
    parser.add_argument(
        "--eval-model",
        type=str,
        default=None,
        help="Override evaluator.model independently",
    )
    parser.add_argument(
        "--config", type=str, required=True, help="YAML config file location"
    )
    parser.add_argument(
        "--site-config",
        type=load_site,
        metavar="FILE",
        help="The website, such as site_configs/shopping.yml: run only the tasks on it, with the table spec it names.",
    )
    parser.add_argument(
        "--question",
        help="Ask this about the website of --site-config, instead of running tasks. The answer is not graded.",
    )
    parser.add_argument(
        "--exploration-config",
        type=str,
        default=None,
        help="The table spec to use (default: the one that --site-config names).",
    )
    parser.add_argument(
        "--multi-site",
        action="store_true",
        help="Run only the tasks on two websites. Their table spec is table_specs/webarena_config.json, which covers "
        "all six websites.",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help="One ID, comma-separated IDs, or 'all' (default: all tasks of --task-dir or --site-config; "
        "the run config's task_ids when neither is given).",
    )
    parser.add_argument(
        "--task-dir",
        type=str,
        default=None,
        help="The task folder under task_configs/: webarena/tasks (default) or webchorearena/tasks.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N resolved tasks, useful for smoke tests.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of tasks to run concurrently (default: e2e.workers or 1).",
    )
    parser.add_argument(
        "--http-concurrency",
        type=int,
        default=None,
        help="Requests one task may have in flight to the site (default: "
        "e2e.http_concurrency, else 1).",
    )
    parser.add_argument(
        "--task-timeout-sec",
        type=float,
        default=None,
        help=(
            "Agent execution budget in seconds, excluding setup/evaluation/reporting/cleanup; "
            "0 disables the agent limit (default: e2e.task_timeout_sec or 1200)."
        ),
    )
    parser.add_argument(
        "--metrics-file",
        type=str,
        default=None,
        help="Metrics JSONL filename within the run directory.",
    )
    parser.add_argument(
        "--summary-file",
        type=str,
        default=None,
        help="Summary JSON filename within the run directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Existing run directory to resume; otherwise create a timestamped directory.",
    )
    parser.add_argument("--note", default="sqlact", help="Filename label for a new timestamp-first experiment directory")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip task IDs already present in the metrics JSONL.",
    )
    parser.add_argument(
        "--include-call-details",
        action="store_true",
        help="Include per-call LLM records in each task JSONL entry.",
    )
    parser.add_argument(
        "--refresh-auth",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sign in to the tasks' websites when a login is missing or has expired (the default).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        default=None,
        help="Reject SQL mutation plans during query-only validation.",
    )
    args = parser.parse_args()
    _check_options(parser, args)

    with open(args.config, "r") as file:
        config = DotDict(yaml.safe_load(file))

    e2e = _dot_get(config, "e2e", DotDict({}))
    run_dir = _create_run_dir(
        Path(_dot_get(e2e, "results_dir", "results")), args.run_dir, "question" if args.question else args.note
    )
    with (run_dir / "run.log").open("a", buffering=1) as log_file:
        with (
            redirect_stdout(_TeeTextIO(sys.stdout, log_file)),
            redirect_stderr(_TeeTextIO(sys.stderr, log_file)),
        ):
            _execute_run(args, config, run_dir)


def _check_options(parser, args):
    """Refuse options that do not go together, and set the table spec of the run."""
    if args.question is not None:
        if not args.question.strip():
            parser.error("--question is empty")
        if not args.site_config:
            parser.error("--question needs --site-config")
        for name in ("task_ids", "task_dir", "limit", "run_dir", "multi_site"):
            if getattr(args, name):
                parser.error(f"--question does not go with --{name.replace('_', '-')}")
    if args.site_config and args.multi_site:
        parser.error("--multi-site does not go with --site-config, which describes one website")
    if args.exploration_config:
        return
    if not args.site_config:
        parser.error("give the website with --site-config, or a table spec with --exploration-config")
    args.exploration_config = args.site_config.table_spec
    if not args.exploration_config:
        parser.error(f"{args.site_config.path.name} names no table_spec: add one, or give --exploration-config")
    if not Path(args.exploration_config).is_file():
        parser.error(f"the table spec {args.exploration_config} of {args.site_config.path.name} does not exist")


def _execute_run(args, config, run_dir):
    e2e_config = _dot_get(config, "e2e", DotDict({}))
    e2e_config.read_only = (
        args.read_only
        if args.read_only is not None
        else bool(_dot_get(e2e_config, "read_only", False))
    )
    if args.question and args.site_config.read_only:
        e2e_config.read_only = True
    config.e2e = e2e_config
    agent_settings, evaluator_settings = resolve_llm_configs(
        config, args.model, args.eval_model
    )
    stages = resolve_agent_stages(config, agent_settings)
    config.agent = DotDict(
        shared_agent_config(agent_settings)
        | {"stages": {name: settings.to_dict() for name, settings in stages.items()}}
    )
    config.evaluator = DotDict(evaluator_settings.to_dict())
    model = agent_settings.model
    metrics_path = _resolve_output_path(
        args.metrics_file or _dot_get(e2e_config, "metrics_file", None),
        run_dir,
        "e2e_metrics.jsonl",
    )
    summary_path = _resolve_output_path(
        args.summary_file or _dot_get(e2e_config, "summary_file", None),
        run_dir,
        "e2e_summary.json",
    )
    resume = args.resume
    if resume is None:
        resume = bool(_dot_get(e2e_config, "resume", True))
    include_call_details = bool(
        args.include_call_details or _dot_get(e2e_config, "include_call_details", False)
    )
    refresh_auth = args.refresh_auth
    if refresh_auth is None:
        refresh_auth = bool(_dot_get(e2e_config, "refresh_auth", True))
    workers = args.workers
    if workers is None:
        workers = int(_dot_get(e2e_config, "workers", 1))
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    http_concurrency = resolve_http_concurrency(
        args.http_concurrency, _dot_get(e2e_config, "http_concurrency", None)
    )
    e2e_config.http_concurrency = http_concurrency
    task_timeout_sec = args.task_timeout_sec
    if task_timeout_sec is None:
        task_timeout_sec = float(
            _dot_get(e2e_config, "task_timeout_sec", DEFAULT_TASK_TIMEOUT_SEC)
        )
    if task_timeout_sec < 0:
        raise ValueError("--task-timeout-sec must be non-negative")
    e2e_config.task_timeout_sec = task_timeout_sec

    if args.question:
        return _answer_question(args, config, model, run_dir, task_timeout_sec, refresh_auth)
    site = "multi" if args.multi_site else args.site_config.name if args.site_config else None
    config_file_list = _resolve_task_config_files(config, args.task_ids, args.task_dir, site)
    if args.limit is not None:
        config_file_list = config_file_list[: args.limit]

    if not hasattr(config, "env"):
        config.env = DotDict({})

    existing_records = _read_jsonl_records(metrics_path) if resume else []
    recorded_task_ids = _read_recorded_task_ids(metrics_path) if resume else set()
    print(
        f"Resolved {len(config_file_list)} task(s). "
        f"agent={model}, evaluator={evaluator_settings.model}, run_dir={run_dir}, metrics={metrics_path}, "
        f"summary={summary_path}, resume={resume}, workers={workers}, "
        f"task_timeout_sec={task_timeout_sec:g}"
    )

    tasks = [task_identity(path, _load_task_config(path)) for path in config_file_list]
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task IDs in the selected task set")
    effective_config = {
        "workspace_dir": str(Path(__file__).resolve().parent),
        "llm": _llm_snapshot(config, model),
        "source_config": str(Path(args.config).resolve()),
        "exploration_config": args.exploration_config,
        "runtime": {
            "workers": workers,
            "http_concurrency": http_concurrency,
            "task_timeout_sec": task_timeout_sec,
            "read_only": e2e_config.read_only,
            "resume": resume,
            "refresh_auth": refresh_auth,
            "include_call_details": include_call_details,
            "max_steps": _dot_get(config, "max_steps", 20),
            "agent_direct_llm_retries_with_context": 0,
            "semantic_llm_retries": 0,
            "reddit_post_delay_sec": _dot_get(e2e_config, "reddit_post_delay_sec", 0),
            "browser": {
                key: _dot_get(config.env, key, default)
                for key, default in {
                    "headless": True,
                    "fullpage": True,
                    "prune": True,
                    "max_browser_rows": -1,
                    "slow_mo": 1,
                    "observation_type": "accessibility_tree",
                    "viewport_width": 1920,
                    "viewport_height": 1080,
                }.items()
            },
        },
    }
    journal = RunJournal(run_dir, effective_config, tasks, recorded_task_ids)
    config.invocation_id = journal.invocation_id
    if not resume and metrics_path.exists():
        metrics_path.unlink()
    print(f"Invocation: {journal.invocation_id}")
    print_llm_configuration(effective_config["llm"])
    print(
        "Runtime configuration: "
        + json.dumps(effective_config["runtime"], ensure_ascii=False)
    )
    for task in journal.invocation["tasks"]:
        print(f"{task_label(task)} {task['state']}: {task['intent']}")

    records: list[dict[str, Any]] = list(existing_records)
    pending = [
        Path(task["config_file"])
        for task in tasks
        if task["task_id"] not in recorded_task_ids
    ]
    task_by_path = {task["config_file"]: task for task in tasks}

    def run_task(config_file):
        task = task_by_path[str(config_file)]
        task_id = task["task_id"]
        artifact_dir = _task_artifact_dir(run_dir, task_id) / journal.invocation_id
        journal.task_state(task_id, "started", artifact_dir=str(artifact_dir))
        print(
            f"Starting {task_label(task)}; agent={model}; evaluator={evaluator_settings.model}"
        )
        started = time.monotonic()
        try:
            record = _run_one_task_in_subprocess(
                config_file=config_file,
                config=config,
                model=model,
                exploration_config=args.exploration_config,
                include_call_details=include_call_details,
                artifact_dir=artifact_dir,
                task_timeout_sec=task_timeout_sec,
            )
        except Exception as exc:
            record = _subprocess_failure_record(
                config_file=config_file,
                model=model,
                exploration_config=args.exploration_config,
                started_at=datetime.now().isoformat(timespec="seconds"),
                elapsed_sec=time.monotonic() - started,
                error=repr(exc),
                artifact_dir=artifact_dir,
                error_traceback=traceback.format_exc(),
            )
        for key, value in task.items():
            record.setdefault(key, value)
        _record_configuration(record, config, model)
        _write_json(
            artifact_dir / "result.json",
            _task_result_payload(record, _load_task_config(config_file)),
        )
        return record

    new_records = 0
    try:
        if refresh_auth:
            _sign_in(pending, args.site_config)
        _write_summary(summary_path, records)
        for _, record in _iter_task_records(pending, workers, run_task):
            records.append(record)
            new_records += 1
            _write_jsonl(metrics_path, record)
            _write_summary(summary_path, records)
            journal.task_state(
                record["task_id"], result_state(record), result=task_summary(record)
            )
            print(
                f"Finished {task_label(record)}: {result_state(record)}, reward={record.get('reward')}, elapsed={record.get('elapsed_sec', 0):.1f}s"
            )
    except BaseException:
        journal.finish("interrupted")
        raise
    else:
        journal.finish("completed")
    print(
        f"Finished {new_records} new task(s); skipped {len(tasks) - len(pending)} previously recorded task(s)."
    )
    print(f"Run configuration and tasks: {journal.path}")
    print(f"Run log: {run_dir / 'run.log'}")
    print(f"Metrics written to {metrics_path}")
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
