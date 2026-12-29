"""Each benchmark's corrections (task_configs/<benchmark>/corrections.json) fit its raw task file."""

import json
import re
from pathlib import Path

import pytest

from task_configs import generate_tasks

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("benchmark,count,checks", [("webarena", 99, 86), ("webchorearena", 42, 42)])
def test_corrections_change_fields_of_tasks_in_the_raw_file(benchmark, count, checks):
    folder = ROOT / "task_configs" / benchmark
    raw = {task["task_id"]: task for task in json.loads((folder / "test.raw.json").read_text())}
    entries = json.loads((folder / "corrections.json").read_text())
    ids = [entry["task_id"] for entry in entries]
    assert len(entries) == count and ids == sorted(set(ids)) and set(ids) <= set(raw)
    assert sum("eval" in entry["changes"] for entry in entries) == checks
    for entry in entries:
        assert set(entry) == {"task_id", "reason", "changes"}
        assert entry["reason"].strip() and entry["changes"]
        original = raw[entry["task_id"]]
        for field, value in entry["changes"].items():
            assert field in original and value != original[field], (entry["task_id"], field)


@pytest.mark.parametrize("benchmark,count", [("webarena", 812), ("webchorearena", 532)])
def test_the_generator_applies_the_corrections(benchmark, count):
    corrected, original = generate_tasks.build(benchmark), generate_tasks.build(benchmark, original=True)
    entries = generate_tasks.read(ROOT / "task_configs" / benchmark / "corrections.json")
    changes = {entry["task_id"]: entry["changes"] for entry in entries}
    assert len(corrected) == len(original) == count
    assert corrected == [{**task, **changes.get(task["task_id"], {})} for task in original]
    assert not re.search(r"__[A-Z_]+__", json.dumps(corrected))  # every site placeholder is filled in
