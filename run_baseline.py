"""Run a baseline on the benchmarks' tasks and grade the results. baselines/README.md explains the baselines.

Usage: python run_baseline.py codex --model gpt-6.1-sol --effort low --task-dir webarena/tasks \\
           --site-config site_configs/shopping.yml
"""

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run as sqlact_run
from baselines.agent import NAMES, load_agent, load_config
from baselines.task import run_task
from runner_utils.llm_backends import load_model_credentials
from runner_utils.llm_config import LLMConfig
from runner_utils.run_naming import create_run_dir
from runner_utils.run_records import RunJournal, result_state, task_identity, task_label, task_summary
from runner_utils.site_config import load_site

ROOT = Path(__file__).resolve().parent
KEYS = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Parts of error messages after which the next tasks would fail too: a used-up plan or budget, or a wrong key or login.
ACCOUNT_ERRORS = (
    "usage_limit_reached", "usage limit", "usagelimitexceeded", "session limit", "weekly limit", "spend cap",
    "insufficient balance", "insufficient credits", "insufficient_quota", "billing_hard_limit", "invalid api key",
    "invalid_api_key", "incorrect api key", "authentication_error", "authentication failed", "refresh token",
    "workspace routing discovery timed out")


def account_error(record):
    """The error of a task that failed because of the model account and not because of the agent, or None."""
    agent = record["agent"]
    errors = [*(agent.get("functions") or {}).get("semantic_errors", [])]
    if record["execution_status"] == "cli_error":
        errors += [record.get("result"), agent.get("api_error"), *(agent.get("errors") or [])]
    return next((str(error) for error in errors if any(part in str(error).lower() for part in ACCOUNT_ERRORS)), None)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run a baseline on tasks and grade the results.")
    parser.add_argument("baseline", choices=NAMES)
    parser.add_argument("--model", help="the agent's model (default: the one in the baseline's config.yml)")
    parser.add_argument("--effort", choices=EFFORTS, help="its reasoning effort (default: the one in config.yml)")
    parser.add_argument("--api-key", action="store_true",
                        help="run Claude Code on ANTHROPIC_API_KEY or Codex on OPENAI_API_KEY, instead of the login that "
                             "the program has on this machine")
    parser.add_argument("--task-dir", required=True, help="the tasks: webarena/tasks or webchorearena/tasks")
    parser.add_argument("--site-config", type=load_site, metavar="FILE", help="run only the tasks on this website")
    parser.add_argument("--multi-site", action="store_true", help="run only the tasks on two websites")
    parser.add_argument("--task-ids", help="run only these tasks, separated by commas")
    parser.add_argument("--limit", type=int, help="run only the first N tasks")
    parser.add_argument("--workers", type=int, default=1, help="the number of tasks to run at the same time (default: 1)")
    parser.add_argument("--task-timeout-sec", type=float, help="the agent's time per task (default: 1200)")
    parser.add_argument("--run-dir", help="the results folder of an earlier run to continue; tasks with a result are "
                                          "skipped")
    parser.add_argument("--note", help="the label in the name of the results folder")
    args = parser.parse_args()
    if args.site_config and args.multi_site:
        parser.error("--multi-site does not go with --site-config, which describes one website")
    if args.api_key and args.baseline == "computer_use":
        parser.error("computer_use always runs on OPENAI_API_KEY")
    if args.workers < 1 or args.limit is not None and args.limit < 1:
        parser.error("--workers and --limit must be at least 1")
    return args


def main():
    args = parse_arguments()
    load_model_credentials()
    config = load_config(args.baseline)
    for name in ("model", "effort", "task_timeout_sec"):
        if getattr(args, name):
            config[name] = getattr(args, name)
    try:
        for role in ("evaluator", "semantic"):      # the models that this process calls, not the agent
            if role in config and (key := KEYS[LLMConfig(**config[role]).model.split("/")[0]]) not in os.environ:
                raise RuntimeError(f"{key} is not set. The {role} model {config[role]['model']} needs it")
        load_agent(args.baseline, config, args.api_key)     # is it signed in?
    except RuntimeError as error:
        sys.exit(str(error))

    site = "multi" if args.multi_site else args.site_config.name if args.site_config else None
    files = sqlact_run._resolve_task_config_files(None, args.task_ids, args.task_dir, site)[: args.limit]
    tasks = [task_identity(path, json.loads(path.read_text())) for path in files]
    run_dir = create_run_dir(ROOT / "results", args.run_dir,
                             args.note or f"{args.baseline}_{config['model']}_{config['effort']}").resolve()
    metrics = run_dir / "e2e_metrics.jsonl"
    records = sqlact_run._read_jsonl_records(metrics)
    recorded = {record["task_id"] for record in records}
    settings = {"baseline": args.baseline, "api_key": args.api_key, **config}
    manifest = run_dir / "run_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["invocations"][0]["config"] != settings:
        sys.exit(f"{run_dir} holds a run with other settings: choose a new folder")
    pending = [task for task in tasks if task["task_id"] not in recorded]
    sqlact_run._sign_in([Path(task["config_file"]) for task in pending], args.site_config)
    journal = RunJournal(run_dir, settings, tasks, recorded)
    print(f"{args.baseline}, {config['model']}, {config['effort']} effort: {len(pending)} tasks to run, "
          f"{len(tasks) - len(pending)} with a result. Results: {run_dir}", flush=True)
    stop = threading.Event()

    def run_one(task):
        folder = run_dir / "tasks" / f"task_{task['task_id']}" / journal.invocation_id
        journal.task_state(task["task_id"], "started", artifact_dir=str(folder))
        return run_task({**task, "baseline": args.baseline, "config": config, "api_key": args.api_key,
                         "site_config": str(args.site_config.path) if args.site_config else None,
                         "task_file": str(Path(task["config_file"]).resolve()), "artifact_dir": str(folder)}, stop)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, task) for task in pending]
        try:
            for future in as_completed(futures):
                record = future.result()
                if error := account_error(record):
                    raise RuntimeError(f"{task_label(record)} failed because of the model account: {error}")
                records.append(record)
                sqlact_run._write_jsonl(metrics, record)
                sqlact_run._write_summary(run_dir / "e2e_summary.json", records)
                journal.task_state(record["task_id"], result_state(record), result=task_summary(record))
                print(f"Finished {task_label(record)}: {record['execution_status']}, reward={record['reward']}, "
                      f"{record['agent_elapsed_sec']:.1f}s", flush=True)
        except BaseException as error:
            stop.set()
            for future in futures:
                future.cancel()
            journal.finish("interrupted")
            sys.exit(f"Stopped: {error or type(error).__name__}\nThe results of the finished tasks are kept. Continue with "
                     f"--run-dir {run_dir}")
    journal.finish("completed")
    solved = sum(record["reward"] == 1.0 for record in records)
    print(f"Solved {solved} of {len(records)} tasks. Results: {run_dir}")


if __name__ == "__main__":
    main()
