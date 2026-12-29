"""Which bindings of a table config have enough passed tasks, and which do not.

usage: python3 /engine/coverage.py table_specs/SITE_config.json [--tasks DIR ...] [--runs DIR ...] [--out FILE] [--exempt FILE]
       (defaults: --tasks task_configs/mytasks task_configs/heldout   --runs results   --exempt notes/coverage_exempt.tsv)

A binding is
- the read of a table (a table read by a script counts as one binding),
- each filter a table declares for the site (one per site parameter of its `param_bindings`),
- each write operation of a table (INSERT, UPDATE, DELETE).

A binding is covered when, among the tasks whose LAST run passed and used it,
- two tasks come from the same task template and differ in what the template was filled with
  (same `intent_template_id`, different `instantiation_dict`): the same question on two different records, and
- a task from another template used it too: a question of another difficulty.
For an operation that creates a record (INSERT), one of its tasks must give only the required values
(`"only_required": true` in the task file) so that the values the site's own form fills in are checked.

What "used" means is read from the run's execution trace, not from anything a model wrote: a read that returned
rows, a write the site confirmed, a request that carried the filter's site parameter while that table was read.
One task counts for every binding its run used.

A binding that cannot be covered on this site goes into the exempt file, one line each:
`<kind>\t<table>\t<item>\t<reason>` (kind: read, filter, insert, update, delete; item: the site parameter of a
filter, else empty). They are printed and counted; they do not hold up the finish.

The report (one line per binding) is printed and, with --out, written as a tab-separated file. Exit code 0 when
every binding is covered or exempt, else 1.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

WRITES = ("insert", "update", "delete")


def bindings_of(config):
    """[(kind, table, item)] in the config's order: read, its filters, its writes."""
    found = []
    for name, table in config.get("tables", {}).items():
        read = table.get("endpoint_read")
        if read:
            found.append(("read", name, ""))
            declared = read.get("param_bindings") if isinstance(read, dict) else None
            seen = []
            for entry in declared or []:
                param = str(entry.get("param") or "").strip()
                if param and param not in seen:
                    seen.append(param)
                    found.append(("filter", name, param))
        for op in WRITES:
            if op in table:
                found.append((op, name, ""))
    return found


def load_tasks(folders):
    """task id -> (template id, what the template was filled with, only_required)."""
    tasks = {}
    for folder in folders:
        for path in sorted(Path(folder).glob("*.json")):
            try:
                task = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if "task_id" not in task:
                continue
            filled = json.dumps(task.get("instantiation_dict") or {}, sort_keys=True, ensure_ascii=False)
            template = task.get("intent_template_id")
            tasks[str(task["task_id"])] = (str(template) if template is not None else f"task {task['task_id']}",
                                           filled, bool(task.get("only_required")))
    return tasks


def as_int(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def used_in(trace_path):
    """The bindings one run used: {(kind, table, item)} with item the site parameter for a filter."""
    used = set()
    open_reads = defaultdict(int)   # table -> reads in progress
    pending = None                  # (table, operation) of the write in progress
    by_request = {}                 # request prefix -> table, learnt from the read's own result line
    requests = []                   # (prefix, tables open at that moment, parameter names)
    try:
        lines = trace_path.read_text(errors="replace").splitlines()
    except OSError:
        return used
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        phase = event.get("phase")
        table = event.get("table")
        if phase == "read_start" and table:
            open_reads[table] += 1
        elif phase == "read_complete" and table:
            open_reads[table] = max(0, open_reads[table] - 1)
            if as_int(event.get("rows")) > 0:
                used.add(("read", table, ""))
        elif phase == "mutation_start":
            pending = (table, str(event.get("operation") or "").lower())
        elif phase == "mutation_receipt" and pending and event.get("status") == "confirmed":
            if pending[1] in WRITES and pending[0]:
                used.add((pending[1], pending[0], ""))
        elif phase == "execution_result" and table and event.get("mode") == "read":
            for part in str(event.get("evidence") or "").split("'response_id': '")[1:]:
                by_request[part.split("'")[0].rsplit("_", 1)[0]] = table
        elif phase == "endpoint_request":
            names = {key for key, _ in parse_qsl(urlsplit(str(event.get("url") or "")).query, keep_blank_values=True)}
            prefix = str(event.get("request_id") or "").rsplit("_", 1)[0]
            requests.append((prefix, [name for name, count in open_reads.items() if count > 0], names))
    for prefix, open_now, names in requests:
        tables = [by_request[prefix]] if prefix in by_request else (open_now if len(open_now) == 1 else [])
        for table in tables:
            for name in names:
                used.add(("filter", table, name))
    return used


def last_runs(folders):
    """task id -> (passed, bindings used) of the task's most recent run under the folders."""
    latest = {}
    for folder in folders:
        for result in Path(folder).rglob("result.json"):
            try:
                data = json.loads(result.read_text())
            except (OSError, ValueError):
                continue
            if "task_id" not in data:
                continue
            stamp = str(data.get("started_at") or result.parent.name)
            key = str(data["task_id"])
            if key not in latest or stamp > latest[key][0]:
                latest[key] = (stamp, data.get("reward") in (1, 1.0, True), result.parent / "execution_trace.jsonl")
    return {key: (passed, used_in(trace) if passed else set()) for key, (_, passed, trace) in latest.items()}


def judge(binding, tasks, runs):
    """(covered, what is missing, the tasks that count) for one binding."""
    kind = binding[0]
    by_template = defaultdict(dict)   # template -> {what it was filled with: task id}
    only_required = False
    for key, (passed, used) in runs.items():
        if passed and binding in used and key in tasks:
            template, filled, required_only = tasks[key]
            by_template[template].setdefault(filled, key)
            only_required = only_required or required_only
    pair = next((sorted(fills.values(), key=str)[:2] for fills in by_template.values() if len(fills) >= 2), None)
    missing = []
    if not pair:
        missing.append("one template on two different records")
    if len(by_template) < 2:
        missing.append("a task from another template")
    if kind == "insert" and not only_required:
        missing.append("a task that gives only the required values")
    counted = sorted({key for fills in by_template.values() for key in fills.values()}, key=lambda k: (len(k), k))
    return not missing, missing, counted


def read_exempt(path):
    exempt = {}
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            fields = line.split("\t")
            if len(fields) >= 4 and fields[0].strip() and not line.startswith("#"):
                exempt[(fields[0].strip().lower(), fields[1].strip(), fields[2].strip())] = fields[3].strip()
    return exempt


def options(argv):
    given = {"--tasks": [], "--runs": [], "--out": [], "--exempt": []}
    rest, current = [], None
    for word in argv:
        if word in given:
            current = word
        elif current:
            given[current].append(word)
            if current in ("--out", "--exempt"):
                current = None
        else:
            rest.append(word)
    return rest, given


def main(argv):
    rest, given = options(argv[1:])
    if len(rest) != 1:
        print(__doc__)
        return 2
    config = json.loads(Path(rest[0]).read_text())
    tasks = load_tasks(given["--tasks"] or ["task_configs/mytasks", "task_configs/heldout"])
    runs = last_runs(given["--runs"] or ["results"])
    exempt = read_exempt((given["--exempt"] or ["notes/coverage_exempt.tsv"])[0])
    rows, open_count, exempt_count = [], 0, 0
    for binding in bindings_of(config):
        covered, missing, counted = judge(binding, tasks, runs)
        if covered:
            state = "covered"
        elif binding in exempt and exempt[binding]:
            state, exempt_count = "exempt: " + exempt[binding], exempt_count + 1
        else:
            state, open_count = "open", open_count + 1
        rows.append((state, binding[0], binding[1], binding[2], "; ".join(missing), " ".join(counted)))
    if given["--out"]:
        lines = ["state\tkind\ttable\titem\tmissing\tpassed tasks that used it"] + ["\t".join(row) for row in rows]
        Path(given["--out"][0]).write_text("\n".join(lines) + "\n")
    for state, kind, table, item, missing, counted in rows:
        if state == "open":
            what = f"{kind.upper()} on {table}" if kind in WRITES else (f"read of {table}" if kind == "read" else f"filter {item} of {table}")
            print(f"open: {what}: needs {missing}" + (f" (has tasks {counted})" if counted else " (no passed task used it)"))
    passed = sum(1 for ok, _ in runs.values() if ok)
    print(f"{len(rows)} bindings: {len(rows) - open_count - exempt_count} covered, {exempt_count} exempt, {open_count} open "
          f"({len(tasks)} tasks, {passed} of {len(runs)} last runs passed)")
    return 1 if open_count else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
