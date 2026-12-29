"""Run SQL through the engine against a table config, with no language model.

usage: python3 /engine/run_sql.py --exploration-config table_specs/SITE_config.json --site SITE [options] "SQL" ["SQL" ...]

The statements run as one action through the path a task's SQL takes (compile against the config, the config's read
bindings and scripts, the write scripts), in a signed-in browser environment like a task's. No model is called: the
statements are yours, and a statement that needs a model (a semantic function) fails. Without --write, a statement
that changes the site is refused.

It prints the last statement's first rows and, under them, the columns that hold no value in any row or one same
value in all rows (true of the site, or a column the read does not fill on this kind of page?); then what the engine
did on the site (the requests and the seconds; per read: the table, the requests it made, the pages it read, the rows
it kept and how the read ended) and any error. Everything is also kept
under --out (default sql_runs/<time>/): execution_trace.jsonl, agent_outcome.json, task.log.

options:
  --write            allow INSERT / UPDATE / DELETE (they change the live site)
  --rows N           result rows to print per statement (default 10)
  --timeout SEC      time limit of the action (default 300)
  --start-url URL    the page the browser starts on (default: the site's start page)
  --out DIR          where the run's files go
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
sys.path.insert(0, str(ENGINE))

ANSWER = "run_sql.py: no answer is written"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exploration-config", required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--start-url")
    parser.add_argument("--out")
    parser.add_argument("sql", nargs="+")
    args = parser.parse_args()

    # The run config only supplies the settings a run needs to exist; its models are never called.
    for name in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        os.environ.setdefault(name, "run_sql.py-calls-no-model")
    import yaml
    import run
    from runner_utils.site_config import find_site
    from sqlact.agent import Agent

    statements = [s.strip().rstrip(";") for s in args.sql if s.strip()]

    class GivenSqlAgent(Agent):
        def _gen_initial_sql(self, objective, page_context):
            return list(statements)

        def _rewrite_sql(self, objective, page_context, sqls):
            return list(sqls)

        def _synthesize_answer(self, objective, result, sql_text=""):
            return ANSWER

    run.Agent = GivenSqlAgent
    profile = sorted((ENGINE / "run_configs").glob("*.yml"))[0]
    settings = yaml.safe_load(profile.read_text())
    settings["sqlact"] = {"turns": 1}              # one action, no further turn (a further turn would ask a model)
    settings["e2e"] = (settings.get("e2e") or {}) | {"read_only": not args.write, "task_timeout_sec": args.timeout}
    settings["env"] = settings.get("env") or {}
    config = run.DotDict(settings)

    site = find_site(args.site)     # /engine/site_configs/ holds the file of this website
    start_url = args.start_url or site.url
    out = Path(args.out or f"sql_runs/{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.write:
        (out / "WRITE").write_text("This run was allowed to change the site.\n")
    task = {
        "sites": [args.site], "task_id": 0, "require_login": bool(site.login),
        "storage_state": f"./.auth/{args.site}_state.json" if site.login else None,
        "start_url": start_url, "geolocation": None, "intent_template": "", "instantiation_dict": {},
        "intent": "Run the given SQL.", "require_reset": False, "intent_template_id": 0,
        "eval": {"eval_types": ["string_match"], "reference_answers": {"must_include": [ANSWER]},
                 "reference_url": "", "program_html": [], "string_note": "", "reference_answer_raw_annotation": ANSWER},
    }
    task_file = out / "task.json"
    task_file.write_text(json.dumps(task, indent=1))

    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            run._sign_in([task_file])
            record = run._run_one_task(
                config_file=task_file, config=config, model=config.agent.model,
                exploration_config=args.exploration_config, include_call_details=False, artifact_dir=out)
        except BaseException as exc:  # a config that does not load, a browser that does not start
            record = {"execution_status": "setup_error", "error": repr(exc)}
    (out / "task.log").write_text(log.getvalue())
    report(out, record, statements, args.rows)


def report(out, record, statements, shown):
    outcome = {}
    with contextlib.suppress(OSError, ValueError):
        outcome = json.loads((out / "agent_outcome.json").read_text())
    trace = []
    with contextlib.suppress(OSError):
        for line in (out / "execution_trace.jsonl").read_text().splitlines():
            with contextlib.suppress(ValueError):
                trace.append(json.loads(line))
    if not trace:
        trace = outcome.get("trace") or []

    print(f"statements: {len(statements)} | run: {record.get('execution_status')} | outcome: {outcome.get('status')}")
    rows = outcome.get("result_rows")
    if isinstance(rows, list):
        print(f"result of the last statement: {len(rows)} row{'s' if len(rows) != 1 else ''}"
              + (f" (first {shown} shown)" if len(rows) > shown else ""))
        for row in rows[:shown]:
            print("  " + json.dumps(row, ensure_ascii=False, default=str)[:1500])
        if len(rows) >= 2 and all(isinstance(row, dict) for row in rows):
            columns = list(rows[0])
            empty = [c for c in columns if all(row.get(c) in (None, "") for row in rows)]
            same = [c for c in columns if c not in empty and len(rows) >= 5
                    and len({json.dumps(row.get(c), default=str) for row in rows}) == 1]
            if empty:
                print(f"columns with no value in any of the {len(rows)} rows: {', '.join(empty)}")
            if same:
                print(f"columns with one same value in all {len(rows)} rows: {', '.join(same)}")
    error = outcome.get("error") or record.get("error")
    if error:
        print("error: " + str(error)[:3000])

    reads, requests, current = [], 0, None
    for event in trace:
        phase = event.get("phase")
        if phase == "read_start":
            current = {"table": event.get("table"), "requests": 0, "pages": 0, "fetched": 0, "end": "", "kept": None,
                       "slowest": 0.0}
            reads.append(current)
        elif phase == "endpoint_request":
            requests += 1
            if current is not None:
                current["requests"] += 1
                current.setdefault("first_url", f"{event.get('method')} {event.get('url')}")
        elif phase == "endpoint_response" and current is not None and not event.get("cached"):
            try:    # the site's time for one request: a read that asks for too much at once shows here
                current["slowest"] = max(current["slowest"], float(event.get("elapsed_sec") or 0))
            except (TypeError, ValueError):
                pass
        elif phase == "read_candidates_page" and current is not None:
            current["pages"] += 1
            current["fetched"] += int(event.get("rows") or 0)
            current["end"] = event.get("reason") or current["end"]
        elif phase == "execution_result" and current is not None:
            current["status"] = event.get("status")
        elif phase == "read_complete" and current is not None:
            current["kept"] = event.get("rows")
            current = None
        elif phase in ("mutation_receipt",):
            print(f"write: {event.get('operation')} {event.get('status')} | values {str(event.get('values'))[:300]} "
                  f"| evidence {str(event.get('evidence'))[:200]}")
    seconds = record.get("elapsed_sec")
    print(f"requests to the site: {requests}" + (f" | {seconds:.1f} s" if isinstance(seconds, (int, float)) else ""))
    for read in reads:
        print(f"read {read['table']}: {read['requests']} request{'s' if read['requests'] != 1 else ''}, "
              f"{read['pages']} page{'s' if read['pages'] != 1 else ''}, {read['fetched']} rows fetched, "
              f"{read['kept']} kept, ended on {read['end'] or read.get('status') or 'no page'}"
              + (f", slowest request {read['slowest']:.1f} s" if read["requests"] else "")
              + (f" | first request: {read['first_url'][:300]}" if read.get("first_url") else ""))
    print(f"files: {out}")


if __name__ == "__main__":
    main()
