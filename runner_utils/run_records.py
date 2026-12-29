"""Run provenance for selected, resumed and actually executed benchmark tasks."""

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4


def task_identity(config_file, task_config):
    return {
        "task_id": task_config["task_id"],
        "sites": task_config.get("sites") or [],
        "intent": task_config.get("intent", ""),
        "config_file": str(config_file),
    }


def task_label(task):
    return f"Task {task['task_id']} [{', '.join(task.get('sites') or []) or 'unknown site'}]"


def print_llm_configuration(settings):
    print("LLM configuration (provider-default means the request omits that setting):")
    shared = settings["agent"]
    print(
        "  agent shared: "
        + ", ".join(
            f"{key}={value if value is not None else 'provider-default'}"
            for key, value in shared.items()
        )
    )
    roles = {
        **settings["agent_stages"],
        "evaluator": settings["evaluator"],
    }
    for name, config in roles.items():
        values = ", ".join(
            f"{key}={config.get(key) if config.get(key) is not None else 'provider-default'}"
            for key in ("model", "thinking", "reasoning_effort", "max_tokens", "provider")
        )
        print(f"  {name}: {values}")


class RunJournal:
    def __init__(self, run_dir, config, tasks, recorded_ids):
        self.path = Path(run_dir) / "run_manifest.json"
        self.lock = Lock()
        self.data = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"invocations": []}
        )
        self.invocation_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
        )
        self.invocation = {
            "invocation_id": self.invocation_id,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "status": "running",
            "config": config,
            "tasks": [
                dict(
                    task,
                    state="skipped_existing"
                    if task["task_id"] in recorded_ids
                    else "pending",
                )
                for task in tasks
            ],
        }
        self.data["invocations"].append(self.invocation)
        self._save()

    def _save(self):
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(self.path)

    def task_state(self, task_id, state, **details):
        with self.lock:
            task = next(t for t in self.invocation["tasks"] if t["task_id"] == task_id)
            task.update(state=state, **details)
            self._save()

    def finish(self, status):
        with self.lock:
            self.invocation.update(
                status=status, finished_at=datetime.now(timezone.utc).isoformat()
            )
            self._save()


def result_state(record):
    if record.get("timed_out"):
        return "timed_out"
    return "error" if record.get("error") else "completed"


def task_summary(record):
    keys = (
        "task_id",
        "sites",
        "intent",
        "model",
        "evaluator_model",
        "llm_config",
        "invocation_id",
        "reward",
        "success",
        "elapsed_sec",
        "agent_elapsed_sec",
        "total_elapsed_sec",
        "setup_elapsed_sec",
        "evaluation_elapsed_sec",
        "timing_version",
        "execution_status",
        "eval_status",
        "error",
        "artifact_dir",
    )
    return {**{key: record.get(key) for key in keys}, "state": result_state(record)}
