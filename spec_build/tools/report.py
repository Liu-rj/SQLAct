"""Summarize a run of your tasks: one line per task, then where to look for each failure.

usage: python3 /engine/report.py results/<run folder> [results/<run folder> ...] [--all]

Per task (its last attempt in the folders given): PASS or FAIL, the turns the model took (statements it sent before
it answered), the seconds, the requests to the site, how the run ended, and the answer next to what the task's check
expects. A FAIL line is followed by the path of its task.log (the SQL of each turn, what each read fetched, the
outcome the model was shown, the answer). With --all, a PASS that took 4 or more turns, more than 60 requests or more
than 120 seconds is listed too: it passed, but the config made it hard or slow.
The last line counts the passes; `--json FILE` also writes the rows there.
"""

import json
import sys
from pathlib import Path


def expected(task):
    ev = task.get("eval") or {}
    parts = []
    ref = ev.get("reference_answers") or {}
    for kind in ("exact_match", "must_include", "fuzzy_match"):
        if ref.get(kind) not in (None, "", []):
            parts.append(f"{kind}={ref[kind]}")
    if ev.get("reference_url"):
        parts.append(f"url={ev['reference_url']}")
    for check in ev.get("program_html") or []:
        parts.append(f"page {check.get('url')} must show {json.dumps(check.get('required_contents'))}")
    return "; ".join(parts) or "(no check)"


def trace_counts(folder):
    turns = requests = 0
    path = folder / "execution_trace.jsonl"
    for line in path.read_text(errors="replace").splitlines() if path.is_file() else []:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        phase = event.get("phase")
        if phase == "sqlact_outcome":
            turns += 1
        elif phase == "endpoint_response" and not event.get("cached"):
            requests += 1
    return turns, requests


def short(text, width):
    text = " ".join(str(text if text is not None else "").split())
    return text if len(text) <= width else text[: width - 3] + "..."


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args or "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__)
        return 0
    show_all = "--all" in sys.argv
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out in args:
        args.remove(out)
    last = {}
    for run in args:
        for result in sorted(Path(run).rglob("result.json")):
            try:
                data = json.loads(result.read_text())
            except ValueError:
                continue
            if "task_id" in data:
                last[int(data["task_id"])] = (result.parent, data)
    rows, passed = [], 0
    for task_id in sorted(last):
        folder, data = last[task_id]
        task = {}
        if (folder / "task_config.json").is_file():
            task = json.loads((folder / "task_config.json").read_text())
        turns, requests = trace_counts(folder)
        ok = (data.get("reward") or 0) == 1
        passed += ok
        seconds = data.get("agent_elapsed_sec") or data.get("elapsed_sec") or 0
        ended = "timed out" if data.get("timed_out") else (data.get("execution_status") or "")
        answer = data.get("evaluated_answer") or data.get("result") or ""
        rows.append({"task_id": task_id, "pass": ok, "turns": turns, "seconds": round(seconds), "requests": requests,
                     "ended": ended, "intent": task.get("intent") or data.get("intent"), "answer": answer,
                     "expected": expected(task), "final_url": data.get("final_url"), "log": str(folder / "task.log")})
    for row in rows:
        hard = row["turns"] >= 4 or row["requests"] > 60 or row["seconds"] > 120
        print(f"{row['task_id']:>6} {'PASS' if row['pass'] else 'FAIL'}  turns {row['turns']}  {row['seconds']:>4} s  "
              f"requests {row['requests']:>3}  {row['ended']:<10} | {short(row['intent'], 90)}")
        if not row["pass"] or (show_all and hard):
            print(f"         answer:   {short(row['answer'], 160)}")
            print(f"         expected: {short(row['expected'], 160)}")
            if row["final_url"]:
                print(f"         final page: {row['final_url']}")
            print(f"         log: {row['log']}")
    print(f"\n{passed} of {len(rows)} passed"
          + (f"; {sum(r['turns'] >= 4 for r in rows)} took 4 or more turns" if rows else ""))
    if out:
        Path(out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
