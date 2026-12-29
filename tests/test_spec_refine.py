"""The refinement on a stream of tasks, without a model or a website: attempts and builder calls are stand-ins."""

import copy
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from browser_env import env_config
from runner_utils.site_config import load_site
from spec_refine import refine_stream as stream

ROOT = stream.ROOT


@pytest.fixture
def spec():
    """The released Shopping spec with the addresses filled in, as a stream holds it."""
    return json.loads(stream.fill_addresses((ROOT / "table_specs/shopping_config.json").read_text()))


@pytest.fixture
def files(tmp_path, spec):
    """(the current spec's file, a function that writes a changed spec)."""
    old = tmp_path / "old.json"
    old.write_text(json.dumps(spec))

    def write(change, name="new.json"):
        changed = copy.deepcopy(spec)
        change(changed)
        path = tmp_path / name
        path.write_text(json.dumps(changed))
        return path
    return old, write


def add_note(spec):
    table = next(iter(spec["tables"].values()))
    table["logical"]["description"] = "A clearer description."


def add_table(spec):
    name, table = next(iter(spec["tables"].items()))
    spec["tables"][name] = {**table, "a_new_part": True}


# ----- the order

def write_tasks(root, tasks):
    for benchmark, task_id, sites in tasks:
        folder = root / f"task_configs/{benchmark}/tasks"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{task_id}.json").write_text(json.dumps(
            {"task_id": task_id, "sites": sites, "intent": f"Task {task_id}", "start_url": "http://shopping.invalid:7770",
             "eval": {"reference_answers": {"must_include": ["Zephyr kettle"]}}}))


def test_the_default_order_is_a_fixed_shuffle_per_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "ROOT", tmp_path)
    write_tasks(tmp_path, [("webarena", n, ["shopping"]) for n in range(20)]
                + [("webarena", 90, ["shopping", "reddit"]), ("webarena", 91, ["map"])]
                + [("webchorearena", n, ["shopping"]) for n in range(40000, 40010)])
    order = stream.stream_order("shopping", 20261127)
    assert order == stream.stream_order("shopping", 20261127) != stream.stream_order("shopping", 1)
    assert [benchmark for benchmark, _ in order] == ["webarena"] * 20 + ["webchorearena"] * 10
    assert sorted(task_id for _, task_id in order[:20]) == list(range(20))
    assert [task_id for _, task_id in order[:5]] == [task_id for _, task_id in stream.stream_order("shopping", 20261127)[:5]]


# ----- the rules for a changed spec

def test_a_change_is_kept_only_when_a_run_passed_on_exactly_that_spec(files):
    old, write = files
    new = write(add_table)
    earlier = write(add_note, "earlier.json")
    passed, failed = {"reward": 1.0, "spec": str(new)}, {"reward": 0.0, "spec": str(new)}
    assert stream.keep_change("spec_gap", old, new, [failed, passed]) == (True, None)
    assert stream.keep_change("spec_indirect", old, new, [passed]) == (True, None)
    for runs in ([], [failed], [{"reward": 1.0, "spec": str(earlier)}]):
        kept, reason = stream.keep_change("spec_gap", old, new, runs)
        assert not kept and "none of the builder's runs" in reason
    for verdict in ("agent_fault", "infeasible", "none"):
        assert stream.keep_change(verdict, old, new, [passed]) == (False, f"the verdict is {verdict}")
    assert stream.keep_change("spec_gap", old, old, [passed]) == (False, "the builder did not change the spec")


def test_a_change_of_text_alone_needs_a_gap(files):
    old, write = files
    new = write(add_note)
    runs = [{"reward": 1.0, "spec": str(new)}]
    assert stream.text_only(old, new) and not stream.text_only(old, write(add_table, "other.json"))
    assert stream.keep_change("spec_gap", old, new, runs) == (True, None)
    kept, reason = stream.keep_change("spec_indirect", old, new, runs)
    assert not kept and "only descriptions and notes changed" in reason


def test_a_spec_that_cannot_be_used_is_refused(files, tmp_path):
    old, write = files
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    assert "does not load" in stream.spec_problem(broken, old)
    assert "address changed" in stream.spec_problem(write(lambda s: s.update(base_url="http://elsewhere")), old)
    half = write(lambda s: [s["tables"].pop(name) for name in list(s["tables"])[: len(s["tables"]) // 2]])
    assert "does not load" in stream.spec_problem(half, old) or "tables are gone" in stream.spec_problem(half, old)
    assert stream.spec_problem(write(add_note), old) is None


# ----- the stream

@pytest.fixture
def shop(tmp_path, monkeypatch, spec):
    """A stream over three Shopping tasks. `play` says how attempts end and what the builder does."""
    monkeypatch.setattr(stream, "ROOT", tmp_path)
    write_tasks(tmp_path, [("webarena", n, ["shopping"]) for n in (1, 2, 3)])
    source = tmp_path / "start.json"
    source.write_text((ROOT / "table_specs/shopping_config.json").read_text())
    resets, attempts = [], []
    monkeypatch.setattr(stream, "reset_site", lambda command, site, log: resets.append(site) or True)
    play = SimpleNamespace(rewards={}, writes=set(), errors={}, builder=None, resets=resets, attempts=attempts)

    def run(command, cwd, stdout, stderr):
        """Stands in for run.py: writes the attempt's folder."""
        option = dict(zip(command, command[1:]))
        task_id, folder = int(option["--task-ids"]), stream.Path(option["--run-dir"])
        attempts.append((folder.name, task_id))
        attempt = folder / f"tasks/task_{task_id}/{len(attempts):04d}"
        attempt.mkdir(parents=True)
        method = "POST" if (folder.name, task_id) in play.writes else "GET"
        (attempt / "execution_trace.jsonl").write_text(json.dumps({"phase": "endpoint_request", "method": method}) + "\n")
        (attempt / "answer.txt").write_text("answer")
        error = play.errors.pop((folder.name, task_id), None)
        (attempt / "result.json").write_text(json.dumps(
            {"task_id": task_id, "reward": play.rewards.get((folder.name, task_id), 1.0), "agent_elapsed_sec": 5,
             "llm": {"cost": 0.01}, "execution_status": "error" if error else "completed", "error": error}))

    class Call:
        """Stands in for refine_call.py: the builder's work in a thread."""

        def __init__(self, command, cwd, stdout, stderr, start_new_session):
            option = dict(zip(command, command[1:]))
            base = stream.Path(option["--workspace"])
            folder = base / f"session/call_{option['--call-id']}"
            folder.mkdir(parents=True)

            def work():
                play.builder(base / "work")
                (folder / "summary.json").write_text(json.dumps(
                    {"verdict_written": (base / "work/verdict.json").exists(), "execution_status": "completed",
                     "agent_elapsed_sec": 60}))
            self.thread = threading.Thread(target=work, daemon=True)
            self.thread.start()

        def poll(self):
            return None if self.thread.is_alive() else 0

    monkeypatch.setattr(stream, "subprocess", SimpleNamespace(run=run, Popen=Call, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(stream.time, "sleep", lambda seconds, sleep=time.sleep: sleep(min(seconds, 0.01)))
    folder = tmp_path / "results"
    folder.mkdir()

    def start(frozen=False):
        args = SimpleNamespace(site=load_site(ROOT / "site_configs/shopping.yml"), spec=str(source), config=tmp_path / "run.yml", frozen=frozen,
                               reset_command="reset", site_notes=None, api_key=False)
        made = stream.Stream(args, folder)
        made.run([("webarena", 1), ("webarena", 2), ("webarena", 3)])
        return made.rows()
    return play, start, folder


def ask_for_a_run(work):
    """What the builder does to have the task run again: the real command, as inside the sandbox."""
    done = subprocess.run([sys.executable, str(ROOT / "spec_refine/run_task.py")], capture_output=True, text=True,
                          timeout=60, env={"RUN_TASK_FOLDER": str(work / "failure")})
    return done.stdout


def test_a_task_that_failed_twice_changes_the_spec_for_the_next_tasks(shop):
    play, start, folder = shop
    play.rewards = {("first", 2): 0.0, ("repeat", 2): 0.0}
    seen = {}

    def builder(work):
        seen["task"] = json.loads((work / "failure/task.json").read_text())
        seen["files"] = sorted(path.name for path in (work / "failure").iterdir())
        path = work / "table_specs/shopping_config.json"
        changed = json.loads(path.read_text())
        add_table(changed)
        path.write_text(json.dumps(changed))
        seen["output"] = ask_for_a_run(work)
        (work / "verdict.json").write_text(json.dumps({"verdict": "spec_gap", "reason": "a column was missing"}))
    play.builder = builder
    rows = start()
    assert [row["reward"] for row in rows] == [1, 0, 1]             # the builder's passing run does not count
    assert [row["spec_version"] for row in rows] == [0, 0, 1]
    assert rows[1]["change_kept"] and rows[1]["verdict"] == "spec_gap" and not rows[0]["builder_called"]
    assert play.attempts == [("first", 1), ("first", 2), ("repeat", 2), ("builder", 2), ("first", 3)]
    assert seen["task"]["ground_truth"]["reference_answers"] == {"must_include": ["Zephyr kettle"]}
    assert seen["files"] == ["attempt", "config_before.json", "repeat", "task.json"]
    assert "passed" in seen["output"].lower()
    assert "__SHOPPING__" not in (folder / "specs/v000.json").read_text()
    assert env_config.SHOPPING in (folder / "specs/v000.json").read_text()
    totals = json.loads((folder / "summary.json").read_text())
    assert (totals["tasks"], totals["solved_on_first_attempt"], totals["builder_calls"], totals["changes_kept"]) == (3, 2, 1, 1)


def test_the_builder_gets_a_limited_number_of_runs_and_its_failed_change_is_dropped(shop, monkeypatch):
    play, start, folder = shop
    monkeypatch.setattr(stream, "TASK_RUNS", 2)
    play.rewards = {("first", 2): 0.0, ("repeat", 2): 0.0, ("builder", 2): 0.0}
    outputs = []

    def builder(work):
        path = work / "table_specs/shopping_config.json"
        good = path.read_text()
        path.write_text("{")
        outputs.append(ask_for_a_run(work))                         # does not count: the config does not load
        changed = json.loads(good)
        add_table(changed)
        path.write_text(json.dumps(changed))
        outputs.extend(ask_for_a_run(work) for _ in range(3))
        (work / "verdict.json").write_text(json.dumps({"verdict": "spec_gap"}))
    play.builder = builder
    rows = start()
    assert "does not count" in outputs[0] and "No runs are left" in outputs[-1]
    assert play.attempts.count(("builder", 2)) == 2
    assert not rows[1]["change_kept"] and "none of the builder's runs" in rows[1]["not_kept_because"]
    assert rows[2]["spec_version"] == 0 and list((folder / "specs").glob("not_kept_*"))


def test_the_website_is_reset_only_after_a_task_that_changed_it(shop):
    play, start, _folder = shop
    play.writes = {("first", 1)}
    play.rewards = {("first", 2): 0.0}
    rows = start()
    assert rows[1]["repeat_reward"] == 1 and not rows[1]["builder_called"]
    assert len(play.resets) == 2                                    # at the start, and after task 1


def test_a_frozen_stream_only_scores(shop):
    play, start, _folder = shop
    play.rewards = {("first", 1): 0.0, ("first", 3): 0.0}
    assert [row["reward"] for row in start(frozen=True)] == [0, 1, 0]
    assert play.attempts == [("first", 1), ("first", 2), ("first", 3)]


def test_a_first_attempt_that_failed_stays_the_score_after_a_stop(shop):
    play, start, _folder = shop
    play.rewards = {("first", 2): 0.0}
    play.errors = {("repeat", 2): "insufficient_quota"}
    with pytest.raises(SystemExit, match="model provider failed"):
        start()
    play.rewards = {}                                               # a new first attempt would pass
    rows = start()
    assert [row["reward"] for row in rows] == [1, 0, 1] and rows[1]["repeat_reward"] == 1
    assert play.attempts.count(("first", 2)) == 1 and play.attempts.count(("first", 1)) == 1


def test_an_attempt_that_the_model_provider_refused_does_not_count(shop):
    play, start, folder = shop
    play.errors = {("first", 1): "litellm.RateLimitError: slow down"}
    with pytest.raises(SystemExit, match="model provider failed"):
        start()
    assert list((folder / "interrupted").iterdir()) and not (folder / "stream_log.jsonl").exists()
    assert [row["reward"] for row in start()] == [1, 1, 1]


def test_expected_texts_come_from_answers_and_page_checks():
    check = {"reference_answers": {"must_include": ["Zephyr kettle", "yes"]}, "eval_types": ["string_match"],
             "program_html": [{"url": "http://shopping.invalid", "required_contents": {"exact_match": "Order confirmed"}}]}
    assert stream.expected_texts(check) == {"Zephyr kettle", "Order confirmed"}
