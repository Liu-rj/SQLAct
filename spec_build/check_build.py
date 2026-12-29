"""Check a finished build before its table spec is used.

Usage: python -m spec_build.check_build results/spec_build/NAME SITE_CONFIG [--view]

It prints
1. whether the spec loads, and its size next to the table_spec of the site config, if it names one;
2. facts only: sentences the SQL model would read that look like advice, a reading of a request, an answer format or
   an example question (found by word patterns; read them and decide);
3. expected answers of the website's benchmark tasks (strings of eight or more characters) that occur in the spec. A
   product name can be an innocent example; a value that answers a task and sits in a note is not;
4. the builder's own tasks next to the benchmarks' tasks: the same wording (similarity 0.9 or more), nearly the same
   (0.75 or more), and shared rare words, the closest first.
--view also prints the text that the SQL model sees of the spec.

Parts 3 and 4 are for the websites of the benchmarks. They read the benchmarks' task files, which the builder never
sees (python -m task_configs.generate_tasks).
"""

import argparse
import difflib
import json
import re
from collections import Counter
from pathlib import Path

from runner_utils.site_config import load_site
from spec_build.session import ROOT
from sqlact.sql.catalog import Catalog
from sqlact.sql.config_loader import load_exploration_config

WRITES = ("insert", "update", "delete")
ADVICE = re.compile(
    r"\b(when (the )?(task|user|question|request) |if (the )?(task|user|question|request) |when asked|if asked|asked (for|to|about)|"
    r"the user (wants|means|probably|likely|usually|expects)|users? (usually|typically|often) (mean|want)|"
    r"(should|must) (answer|report|respond|return|reply|be answered|be reported)|answer (with|in|as|should|must)|"
    r"report (it|them|the answer) (as|in|with)|in the answer|the answer (is|should|must)|respond with|"
    r"interpret|treat (it|this|that|such|a request|requests)|a request (for|to|like)|requests? such as|"
    r"for example,? (a |the )?(question|task|request)|e\.g\.,? (a |the )?(question|task|request)|"
    r"prefer |always (use|answer|report|return)|never (answer|report|return)|do not (answer|report)|"
    r"N/A|not applicable|round(ed)? to|format the)", re.I)
STOP_WORDS = set("the a an of to in on for and or with my me i is are was what which who how many much show tell list "
                 "find all from by that this it its at as be have has do does any your our their there".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.lower()) if w not in STOP_WORDS}


def benchmark_tasks(site):
    """{name: task} of the tasks on this website alone."""
    tasks = {}
    for benchmark in ("webarena", "webchorearena"):
        for path in sorted((ROOT / f"task_configs/{benchmark}/tasks").glob("*.json")):
            task = json.loads(path.read_text())
            if task["sites"] == [site]:
                tasks[f"{benchmark}:{task['task_id']}"] = task
    return tasks


def strings(value):
    """Every string in a JSON value."""
    if isinstance(value, str):
        return [value]
    values = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return [text for item in values for text in strings(item)]


def expected_answers(task):
    """The texts a task's check expects: reference answers and required page contents."""
    check = task.get("eval") or {}
    found = strings(check.get("reference_answers"))
    for page in check.get("program_html") or []:
        found += strings(page.get("required_contents"))
    return {text.strip() for text in found if len(text.strip()) >= 8 and re.search("[A-Za-z]", text)}


def size(path):
    config = load_exploration_config(str(path))
    view = Catalog(config).logical_view()
    writes = sum(operation in table for table in config["tables"].values() for operation in WRITES)
    return config, view, (f"{path.stat().st_size / 1000:.0f} kB, {len(config['tables'])} tables, {writes} write "
                          f"operations, {len(view):,} characters for the SQL model")


def advice(config, view):
    lines = [config.get("user_context") or "", *view.splitlines()]
    return [" ".join(sentence.split()) for line in lines for sentence in re.split(r"(?<=[.;])\s+", str(line))
            if ADVICE.search(sentence)]


def overlaps(own, tasks):
    """[(similarity, shared rare words, own task, its wording, benchmark task, its wording)], the closest first."""
    benchmark = [(name, task["intent"], words(task["intent"])) for name, task in tasks.items()]
    frequency = Counter(word for _name, _intent, found in benchmark for word in found)
    pairs = []
    for name, intent in own.items():
        best = max(((difflib.SequenceMatcher(None, intent.lower(), other.lower()).ratio(),
                     sorted(w for w in words(intent) & found if frequency[w] <= 3 and not w.isdigit()), other_name, other)
                    for other_name, other, found in benchmark), key=lambda x: x[0] + 0.15 * len(x[1]), default=None)
        if best and (best[0] >= 0.75 or len(best[1]) >= 2):
            pairs.append((best[0], best[1], name, intent, best[2], best[3]))
    return sorted(pairs, reverse=True)


def main():
    parser = argparse.ArgumentParser(description="Check a finished build before its table spec is used.")
    parser.add_argument("workspace", type=Path)
    parser.add_argument("site", type=load_site, metavar="SITE_CONFIG")
    parser.add_argument("--view", action="store_true", help="also print the text that the SQL model sees")
    args = parser.parse_args()
    work = args.workspace / "work"
    spec = work / args.site.session_spec

    config, view, text = size(spec)
    print("1. The spec loads:", text)
    if args.site.table_spec and (ROOT / args.site.table_spec).is_file():
        print(f"   {args.site.table_spec}:", size(ROOT / args.site.table_spec)[2])
    print("   tables (* = has a write):", ", ".join(
        name + "*" * any(operation in table for operation in WRITES) for name, table in config["tables"].items()))
    prefix = args.site.table_prefix
    print(f"   table names that do not start with {prefix}:",
          ", ".join(name for name in config["tables"] if not name.startswith(prefix)) or "none")

    found = advice(config, view)
    print(f"\n2. Sentences that may not be facts about the website or the engine: {len(found)}")
    for sentence in found:
        print("   -", sentence[:260])

    tasks = benchmark_tasks(args.site.name)
    if tasks:
        compare_with_benchmarks(tasks, spec, work)
    else:
        print("\n3. and 4. There are no benchmark tasks for this website in task_configs/ (for a benchmark website, write "
              "them with python -m task_configs.generate_tasks).")
    if args.view:
        print("\n" + view)


def compare_with_benchmarks(tasks, spec, work):
    text = spec.read_text()
    answers = Counter(answer for task in tasks.values() for answer in expected_answers(task)
                      if answer.lower() in text.lower())
    print(f"\n3. Expected answers of the {len(tasks)} benchmark tasks found in the spec: {len(answers)}")
    for answer, count in answers.most_common(40):
        at = text.lower().find(answer.lower())
        print(f"   - {answer[:70]!r} ({count} tasks): ...{' '.join(text[max(0, at - 70):at + len(answer) + 40].split())}...")

    own = {}
    for path in sorted((work / "task_configs").glob("*/*.json")):
        task = json.loads(path.read_text())
        intent = " ".join(task["intent"].split())
        if intent not in own.values():
            own[f"{path.parent.name}/{path.name}"] = intent
    pairs = overlaps(own, tasks)
    same, near = sum(pair[0] >= 0.9 for pair in pairs), sum(0.75 <= pair[0] < 0.9 for pair in pairs)
    print(f"\n4. The builder's {len(own)} distinct tasks next to the benchmarks' tasks: {same} with the same wording, "
          f"{near} nearly the same, {len(pairs) - same - near} that only share rare words")
    for ratio, rare, name, intent, other_name, other in pairs[:25]:
        print(f"   {ratio:.2f} {' '.join(rare)}\n      {name}: {intent[:150]}\n      {other_name}: {other[:150]}")


if __name__ == "__main__":
    main()
