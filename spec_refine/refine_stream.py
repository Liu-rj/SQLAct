"""Serve a stream of tasks and refine the table spec along the way.

Usage: python -m spec_refine.refine_stream SPEC SITE_CONFIG --config run_configs/... [--reset-command CMD] [options]

For each task of the stream, in order:
1. First attempt. The task runs once on the current spec, like any task of run.py. This attempt alone is its score.
2. Repeat. A failed task is attempted once more on the unchanged spec. If this passes, nothing else happens.
3. Builder call (refine_call.py), when both attempts failed. A Claude Code session sees the task, its ground truth,
   both attempts and the spec, and may look at the website. It decides why the task failed and, when a better spec
   would have led to success, changes the spec. It may ask for the task to be run again on its changed spec; these
   runs never enter the score.
4. The changed spec replaces the current one for the tasks that follow, if it passes the rules in keep_change().

A website that a task changed is reset before the next attempt, so every attempt starts from the original state.

The results folder holds
  stream_log.jsonl   one line per task: its score, the repeat, the builder's verdict, whether the change was kept
  specs/vNNN.json    every version of the spec, v000 the starting one, with the addresses of your websites filled in
  runs/              the attempts, in the layout of run.py's results
  builder/           the builder's calls: work/, engine/, session/
  summary.json       the totals
A stream that was stopped continues with --run-dir: a task with a line in the log is not run again.
"""

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from runner_utils.llm_backends import load_model_credentials
from runner_utils.run_naming import create_run_dir
from runner_utils.sandbox.claude_sandbox import ClaudeSandbox, claude_provider
from runner_utils.site_config import load_site
from spec_build.session import MODEL, ROOT, fill_addresses, make_log, reset_site
from spec_refine.refine_call import EFFORT, TASK_RUNS
from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config

BENCHMARKS = ("webarena", "webchorearena")
IMPROVED = ("spec_gap", "spec_indirect")    # the verdicts with which the builder hands back a changed spec
VERDICTS = (*IMPROVED, "agent_fault", "infeasible")
ATTEMPT_FILES = ("task.log", "execution_trace.jsonl", "agent_outcome.json", "answer.txt")
# The JSON paths of a spec that are text: descriptions and notes.
TEXT_PATHS = re.compile(r"^/(site_notes$|user_context$|tables/[^/]+/notes/|"
                        r"tables/[^/]+/logical/(description|efficiency_notes|navigation_notes|operations))")
# Errors of the model provider, not of the agent: such an attempt does not count.
NO_CREDIT = ("Insufficient credits|exceed your available credits|requires more credits|insufficient_quota|"
             "exceeded your current quota|credit balance is too low")
PROVIDER_ERRORS = NO_CREDIT + "|RateLimitError|AuthenticationError|invalid_api_key|Incorrect API key"
LIMIT_WAIT, LIMIT_TRIES = 1200, 20     # a builder call that hit a usage limit is tried again after this many seconds


def stream_order(site, seed):
    """The website's tasks in the order they arrive: its WebArena tasks, then its WebChoreArena tasks, each shuffled."""
    order = []
    for benchmark in BENCHMARKS:
        tasks = [json.loads(path.read_text()) for path in (ROOT / f"task_configs/{benchmark}/tasks").glob("*.json")]
        ids = sorted(task["task_id"] for task in tasks if task["sites"] == [site])
        random.Random(f"{seed}:{benchmark}:{site}").shuffle(ids)
        order += [(benchmark, task_id) for task_id in ids]
    return order


# ----- the rules for a changed spec

def flat(value, path=""):
    """{JSON path: value} of every leaf."""
    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        return {key: leaf for name, inner in items for key, leaf in flat(inner, f"{path}/{name}").items()}
    return {path: value}


def text_only(old, new):
    """Whether two specs differ in their descriptions and notes alone."""
    a, b = flat(json.loads(old.read_text())), flat(json.loads(new.read_text()))
    return all(TEXT_PATHS.search(path) for path in a.keys() | b.keys() if a.get(path) != b.get(path))


def spec_problem(new, old):
    """Why a changed spec cannot be used, or None: it must load, keep the website's address, and keep at least four
    fifths of the tables."""
    try:
        config = load_exploration_config(str(new))
        Catalog(config).logical_view()
    except Exception as error:      # the builder may leave anything in the file
        return f"it does not load: {type(error).__name__}: {str(error)[:300]}"
    before = json.loads(old.read_text())
    if config.get("base_url") != before.get("base_url"):
        return "the website's address changed"
    lost = set(before["tables"]) - set(config["tables"])
    if len(lost) > len(before["tables"]) / 5:
        return f"{len(lost)} of {len(before['tables'])} tables are gone"
    return None


def keep_change(verdict, old, new, runs):
    """(whether the builder's spec replaces the current one, why not). runs: the builder's runs of the failed task,
    each with its reward and the spec it ran on."""
    if not new.exists() or new.read_bytes() == old.read_bytes():
        return False, "the builder did not change the spec"
    if verdict not in IMPROVED:
        return False, f"the verdict is {verdict}"
    problem = spec_problem(new, old)
    if problem:
        return False, problem
    if not any(run["reward"] == 1 and Path(run["spec"]).read_bytes() == new.read_bytes() for run in runs):
        return False, "none of the builder's runs of the task passed on the spec as the call left it"
    if verdict != "spec_gap" and text_only(old, new):
        return False, f"only descriptions and notes changed, and the verdict is {verdict}, not spec_gap"
    return True, None


def texts(value):
    """Every text of four characters or more in a JSON value."""
    if isinstance(value, str):
        return {value.strip()} if len(value.strip()) >= 4 else set()
    values = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return {text for item in values for text in texts(item)}


def expected_texts(check):
    """The texts a task's check expects: its reference answers and the contents a page must show."""
    return texts(check.get("reference_answers")).union(
        *(texts(page.get("required_contents")) for page in check.get("program_html") or []))


# ----- one attempt

def read_trace(attempt):
    events = []
    path = attempt / "execution_trace.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events


def wrote(attempt):
    """Whether the attempt sent anything to the website that can change it."""
    return any(event.get("phase") in ("mutation_start", "mutation_receipt")
               or (event.get("phase") == "endpoint_request"
                   and str(event.get("method", "GET")).upper() not in ("GET", "HEAD"))
               for event in read_trace(attempt))


def provider_failed(attempt, result):
    """Whether the attempt ended because the model provider refused its calls."""
    text = str(result.get("result") or "")
    log = attempt / "task.log"
    return bool((result.get("execution_status") != "completed" and re.search(PROVIDER_ERRORS, json.dumps(result)))
                or (text.startswith("Execution failed") and re.search(PROVIDER_ERRORS, text))
                or (log.is_file() and re.search(NO_CREDIT, log.read_text(errors="replace"))))


class ProviderError(Exception):
    """The model provider refused an attempt's calls; the attempt is set aside."""


class Stream:
    def __init__(self, args, folder):
        self.args, self.site, self.folder = args, args.site, folder
        self.specs, self.runs, self.builder = folder / "specs", folder / "runs", folder / "builder"
        self.rows_path, self.pending_path = folder / "stream_log.jsonl", folder / "pending.json"
        for path in (self.specs, self.runs):
            path.mkdir(exist_ok=True)
        self.log = make_log(folder / "stream.log")
        self.changed = not self.site.read_only    # whether the website may differ from its original state

    def rows(self):
        return [json.loads(line) for line in self.rows_path.read_text().splitlines()] if self.rows_path.exists() else []

    def version(self):
        return max(int(path.stem[1:]) for path in self.specs.glob("v[0-9][0-9][0-9].json"))

    def spec(self, version):
        return self.specs / f"v{version:03d}.json"

    def reset_if_changed(self):
        if not self.changed:
            return
        self.log(f"resetting {self.site.name}")
        if not reset_site(self.args.reset_command, self.site, self.folder / "resets.log"):
            raise SystemExit(f"The reset failed: see {self.folder / 'resets.log'}")
        (ROOT / f".auth/{self.site.name}_state.json").unlink(missing_ok=True)    # the reset ended the login
        self.changed = False

    def attempt(self, benchmark, task_id, spec, kind):
        """Run the task once with run.py. Returns (its folder, its result)."""
        folder = self.runs / kind
        before = set(folder.glob(f"tasks/task_{task_id}/*/result.json"))
        self.changed = not self.site.read_only    # until the trace shows that the attempt only read
        with open(self.runs / f"{kind}.log", "a") as log:
            subprocess.run([sys.executable, "run.py", "--config", str(self.args.config),
                            "--site-config", str(self.site.path), "--exploration-config", str(spec),
                            "--task-dir", f"{benchmark}/tasks", "--task-ids", str(task_id), "--run-dir", str(folder),
                            "--refresh-auth", "--no-resume"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        new = set(folder.glob(f"tasks/task_{task_id}/*/result.json")) - before
        if not new:
            raise SystemExit(f"Task {task_id} wrote no result: see {self.runs / f'{kind}.log'}")
        attempt = max(new).parent
        result = json.loads((attempt / "result.json").read_text())
        if provider_failed(attempt, result):
            aside = self.folder / "interrupted" / f"{kind}_{task_id}_{attempt.name}"
            aside.parent.mkdir(exist_ok=True)
            shutil.move(attempt, aside)
            raise ProviderError(f"The model provider failed on task {task_id}: see {aside}")
        self.changed = wrote(attempt)
        return attempt, result

    # ----- the builder

    def show_attempt(self, attempt, result, folder, note):
        """Copy what the builder may see of an attempt to the folder."""
        folder.mkdir(parents=True)
        for name in ATTEMPT_FILES:
            if (attempt / name).is_file():
                shutil.copy2(attempt / name, folder / name)
        shown = ("intent", "execution_status", "timed_out", "eval_status", "evaluation_error", "reward", "final_url",
                 "result", "evaluated_answer", "error", "evaluation")
        (folder / "result.json").write_text(json.dumps({key: result.get(key) for key in shown} | {"grader": note},
                                                       indent=1, ensure_ascii=False))

    def prepare_call(self, task, attempts, spec):
        work = self.builder / "work"
        failure = work / "failure"
        shutil.rmtree(failure, ignore_errors=True)
        failure.mkdir(parents=True)
        (work / "table_specs").mkdir(exist_ok=True)
        if not (work / "notes").exists():
            if self.args.site_notes:
                shutil.copytree(self.args.site_notes, work / "notes")
            else:
                (work / "notes").mkdir()
        (failure / "task.json").write_text(json.dumps(
            {"intent": task["intent"], "start_url": task["start_url"], "sites": task["sites"],
             "ground_truth": task["eval"]}, indent=1, ensure_ascii=False))
        self.show_attempt(*attempts[0], failure / "attempt", "This attempt was marked as failed.")
        self.show_attempt(*attempts[1], failure / "repeat",
                          "This second attempt, on the same config, was marked as failed too.")
        shutil.copy2(spec, failure / "config_before.json")

    def sql_writes(self):
        """The builder's runs of run_sql.py that were allowed to change the website."""
        return set((self.builder / "work/sql_runs").glob("*/WRITE"))

    def builder_run(self, call_id, benchmark, task_id, old, current, runs):
        """One run of the failed task that the builder asked for, on its spec as it stands. Returns the answer for
        run_task.py."""
        number = len(runs) + 1
        if number > TASK_RUNS:
            return {"ok": False, "message": f"No runs are left in this call: all {TASK_RUNS} are used."}
        snapshot = self.runs / f"builder_specs/{call_id}_{number:02d}.json"
        snapshot.parent.mkdir(exist_ok=True)
        shutil.copy2(current, snapshot)
        problem = spec_problem(snapshot, old)
        if problem:
            return {"ok": False, "message": "The run was not started and does not count: the config cannot be used "
                                            f"({problem}). Fix it and give the command again."}
        self.reset_if_changed()
        try:
            attempt, result = self.attempt(benchmark, task_id, snapshot, "builder")
        except ProviderError:
            return {"ok": False, "message": "The run did not happen (the agent model's provider failed) and does not "
                                            "count. Wait a minute and give the command again. If it keeps failing, go "
                                            "on without it and say so in verdict.json."}
        reward = float(result.get("reward") or 0)
        runs.append({"reward": reward, "spec": str(snapshot), "attempt": str(attempt)})
        folder = f"failure/rerun_{number:02d}"
        self.show_attempt(attempt, result, self.builder / "work" / folder,
                          "This run passed the check." if reward == 1 else "This run was marked as failed.")
        self.log(f"  the builder's run {number} of task {task_id}: reward {reward:g}")
        return {"ok": True, "run": number, "runs_left": TASK_RUNS - number, "passed": reward == 1, "reward": reward,
                "folder": f"/work/{folder}", "execution_status": result.get("execution_status"),
                "wrote_site": self.changed, "final_url": result.get("final_url"),
                "answer": str(result.get("evaluated_answer") or result.get("result") or "")[:3000]}

    def serve_run(self, *call):
        """Answer a request that run_task.py left in work/failure/, if there is one."""
        failure = self.builder / "work/failure"
        request = failure / "rerun_request.json"
        if not request.exists():
            return
        ident = re.sub("[^0-9a-f]", "", str(json.loads(request.read_text())["id"]))[:24]
        request.unlink()
        answer = json.dumps(self.builder_run(*call), ensure_ascii=False)
        partial = failure / f"rerun_response_{ident}.tmp"
        partial.write_text(answer)
        partial.rename(failure / f"rerun_response_{ident}.json")

    def call_builder(self, call_id, benchmark, task_id, task, attempts, old):
        """The builder call for a task that failed twice. Returns (verdict.json, the builder's spec, its runs of the
        task, the last call's summary)."""
        self.prepare_call(task, attempts, old)
        work = self.builder / "work"
        current = work / self.site.session_spec
        runs, writes = [], self.sql_writes()
        for _ in range(LIMIT_TRIES):
            if not runs:                        # a second try keeps the spec that its runs tested
                shutil.copy2(old, current)
            number = 1 + len(list((self.builder / "session").glob(f"call_{call_id}_*")))
            name = f"{call_id}_{number:02d}"
            command = [sys.executable, "-m", "spec_refine.refine_call", str(self.site.path), "--workspace", str(self.builder),
                       "--call-id", name, *(["--api-key"] if self.args.api_key else [])]
            with open(self.folder / "builder_calls.log", "a") as log:
                # In a session of its own, so that Ctrl-C reaches the stream alone, which then ends the call.
                call = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    while call.poll() is None:
                        if self.sql_writes() - writes:
                            writes, self.changed = self.sql_writes(), True
                        self.serve_run(call_id, benchmark, task_id, old, current, runs)
                        time.sleep(1)
                finally:
                    if call.poll() is None:     # the stream is stopping: the call must not go on alone
                        call.terminate()
                        call.wait()
            if self.sql_writes() - writes:
                writes, self.changed = self.sql_writes(), True
            path = self.builder / f"session/call_{name}/summary.json"
            if not path.exists():
                raise SystemExit(f"The builder call did not run: see {self.folder / 'builder_calls.log'}")
            summary = json.loads(path.read_text())
            if summary["verdict_written"] or not (summary.get("execution_status") == "cli_error"
                                                  or summary.get("rate_limit_info")):
                break
            self.log(f"  Claude Code refused the call ({str(summary.get('api_error') or summary.get('errors'))[:200]}); "
                     f"next try in {LIMIT_WAIT // 60} minutes")
            time.sleep(LIMIT_WAIT)
        else:
            raise SystemExit(f"Claude Code kept refusing the call. Continue later with --run-dir {self.folder}")
        try:
            verdict = json.loads((work / "verdict.json").read_text())
        except (OSError, ValueError):
            verdict = {}
        return verdict if isinstance(verdict, dict) else {}, current, runs, summary

    # ----- the stream

    def first_attempt(self, benchmark, task_id, version):
        """The task's first attempt. One that finished before the stream was stopped stands."""
        if self.pending_path.exists():
            pending = json.loads(self.pending_path.read_text())
            if (pending["benchmark"], pending["task_id"]) == (benchmark, task_id):
                attempt = Path(pending["attempt"])
                return attempt, json.loads((attempt / "result.json").read_text())
        attempt, result = self.attempt(benchmark, task_id, self.spec(version), "first")
        self.pending_path.write_text(json.dumps({"benchmark": benchmark, "task_id": task_id, "attempt": str(attempt)}))
        return attempt, result

    def serve(self, position, benchmark, task_id):
        """Serve one task and return its line of the log."""
        task = json.loads((ROOT / f"task_configs/{benchmark}/tasks/{task_id}.json").read_text())
        version = self.version()
        spec = self.spec(version)
        first, result = self.first_attempt(benchmark, task_id, version)
        llm = result.get("llm") or {}
        row = {"position": position, "benchmark": benchmark, "task_id": task_id, "spec_version": version,
               "reward": float(result.get("reward") or 0), "agent_time_s": result.get("agent_elapsed_sec"),
               "agent_cost_usd": llm.get("cost"), "attempt": str(first), "repeat_reward": None,
               "builder_called": False, "change_kept": False, "spec_version_after": version}
        if row["reward"] == 1 or self.args.frozen:
            return row
        self.reset_if_changed()
        repeat, repeated = self.attempt(benchmark, task_id, spec, "repeat")
        row["repeat_reward"] = float(repeated.get("reward") or 0)
        if row["repeat_reward"] == 1:
            return row
        call_id = f"{position:04d}_{benchmark}_{task_id}"
        verdict, changed, runs, summary = self.call_builder(call_id, benchmark, task_id, task,
                                                            [(first, result), (repeat, repeated)], spec)
        name = verdict.get("verdict") if verdict.get("verdict") in VERDICTS else "none"
        kept, reason = keep_change(name, spec, changed, runs)
        row |= {"builder_called": True, "verdict": name, "reason": verdict.get("reason"),
                "changes": verdict.get("changes"), "builder_runs": runs, "change_kept": kept, "not_kept_because": reason,
                "builder_time_s": summary.get("agent_elapsed_sec"), "builder_cost_usd": summary.get("cli_estimated_cost_usd")}
        if kept:
            new = self.spec(version + 1)
            shutil.copy2(changed, new)
            row["spec_version_after"] = version + 1
            # The guide forbids it; a line with texts here deserves a look.
            old_text, new_text = spec.read_text(), new.read_text()
            row["expected_texts_added"] = sorted(text for text in expected_texts(task["eval"])
                                                 if text in new_text and text not in old_text)
        elif changed.exists() and changed.read_bytes() != spec.read_bytes():
            shutil.copy2(changed, self.specs / f"not_kept_{call_id}.json")
        return row

    def run(self, order):
        if not self.spec(0).exists():
            self.spec(0).write_text(fill_addresses(Path(self.args.spec).read_text()))
        done = {(row["benchmark"], row["task_id"]) for row in self.rows()}
        todo = [(position, *task) for position, task in enumerate(order) if task not in done]
        self.log(f"{len(done)} tasks served, {len(todo)} to go, spec v{self.version():03d}"
                 + (", never changed" if self.args.frozen else f", builder at {EFFORT} effort"))
        for position, benchmark, task_id in todo:
            self.reset_if_changed()
            try:
                row = self.serve(position, benchmark, task_id)
            except ProviderError as error:
                raise SystemExit(f"{error}. Continue later with --run-dir {self.folder}")
            with open(self.rows_path, "a") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.pending_path.unlink(missing_ok=True)
            self.log(f"{benchmark} {task_id}: reward {row['reward']:g}"
                     + (f", repeat {row['repeat_reward']:g}" if row["repeat_reward"] is not None else "")
                     + (f", {row['verdict']}, " + (f"spec v{row['spec_version_after']:03d}" if row["change_kept"] else
                                                   f"spec unchanged ({row['not_kept_because']})")
                        if row["builder_called"] else ""))
            self.write_totals()
        self.reset_if_changed()
        self.log(f"results: {self.folder}")

    def write_totals(self):
        rows = self.rows()
        solved = sum(row["reward"] == 1 for row in rows)
        totals = {"tasks": len(rows), "solved_on_first_attempt": solved, "success_rate": solved / len(rows),
                  "builder_calls": sum(row["builder_called"] for row in rows),
                  "changes_kept": sum(row["change_kept"] for row in rows), "final_spec": str(self.spec(self.version()))}
        (self.folder / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")


def task_name(text):
    benchmark, _, task_id = text.partition(":")
    if benchmark not in BENCHMARKS or not task_id.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r} is not like webarena:21 or webchorearena:40001")
    return benchmark, int(task_id)


def main():
    parser = argparse.ArgumentParser(description="Serve a stream of tasks and refine the table spec along the way.")
    parser.add_argument("spec", help="the table spec to start from; it is copied, never changed")
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG",
                        help="the file that describes the website of the spec and the tasks, such as "
                             "site_configs/shopping.yml")
    parser.add_argument("--config", type=Path, required=True, help="the run config of the agent that serves the tasks")
    parser.add_argument("--reset-command", metavar="CMD",
                        help="your command that resets a website; it gets the website's name as its last argument. "
                             "Required unless the website is read-only.")
    parser.add_argument("--tasks", nargs="+", type=task_name, metavar="BENCHMARK:ID",
                        help="serve these tasks in this order (default: all tasks on the website, shuffled)")
    parser.add_argument("--seed", type=int, default=20261127, help="the seed of the default order (default: the paper's)")
    parser.add_argument("--frozen", action="store_true", help="never change the spec: the line to compare with")
    parser.add_argument("--site-notes", metavar="DIR",
                        help="notes about the website for the builder's first call, such as the notes/ of a survey build")
    parser.add_argument("--run-dir", help="the results folder of an earlier stream to continue")
    parser.add_argument("--api-key", action="store_true",
                        help="run Claude Code on ANTHROPIC_API_KEY instead of its login on this machine")
    args = parser.parse_args()
    if not args.site.read_only and not args.reset_command:
        parser.error(f"tasks change {args.site.name}, so --reset-command is required")
    args.config = args.config.resolve()
    order = args.tasks or stream_order(args.site.name, args.seed)
    if not order:
        raise SystemExit(f"There are no task files for {args.site.name}. The benchmarks have tasks for shopping, "
                         "shopping_admin, gitlab, reddit and map: write them with python -m task_configs.generate_tasks")
    if not args.frozen:     # what the builder needs is checked now, not hours later at its first call
        load_model_credentials()
        claude_provider(MODEL, args.api_key)
        ClaudeSandbox.discover(ROOT)
    folder = create_run_dir(ROOT / "results", args.run_dir, f"refine_{args.site.name}").resolve()
    Stream(args, folder).run(order)


if __name__ == "__main__":
    main()
