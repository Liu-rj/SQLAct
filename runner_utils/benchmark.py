"""Run a whole benchmark: one run of run.py per website, each with that website's table spec.

Used by run_webarena.py and run_webchorearena.py. The websites run one after the other. Each one writes its results to
its own folder inside the benchmark's results folder, and summary.json there adds them up.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from runner_utils.run_naming import create_run_dir

ROOT = Path(__file__).resolve().parent.parent


def summarize(run_dir: Path, sites: list[str]) -> dict:
    """Solved tasks, latency and cost of each website that has results, and of all of them together."""
    rows = {}
    for site in sites:
        path = run_dir / site / "e2e_summary.json"
        if path.exists():
            result = json.loads(path.read_text())
            rows[site] = {"tasks": result["num_tasks"], "solved": result["num_success"],
                          "agent_sec": result["total_agent_elapsed_sec"], "cost": result["llm"]["cost"]}
    rows["all"] = {key: sum(row[key] for row in rows.values()) for key in ("tasks", "solved", "agent_sec", "cost")}
    return {site: {"tasks": row["tasks"], "solved": row["solved"],
                   "success_rate": row["solved"] / row["tasks"] if row["tasks"] else 0.0,
                   "mean_latency_sec": row["agent_sec"] / row["tasks"] if row["tasks"] else 0.0,
                   "mean_cost": row["cost"] / row["tasks"] if row["tasks"] else 0.0}
            for site, row in rows.items()}


def site_options(site: str) -> list[str]:
    """The options with which run.py runs the tasks on a website (multi: on two websites, with the combined spec)."""
    if site == "multi":
        return ["--multi-site", "--exploration-config", "table_specs/webarena_config.json"]
    return ["--site-config", f"site_configs/{site}.yml"]


def run_benchmark(benchmark: str, sites: tuple[str, ...]) -> None:
    """Run the tasks of a benchmark on these websites."""
    parser = argparse.ArgumentParser(
        description=f"Run all tasks of {benchmark}, one website after the other, each with its own table spec. "
        "Options that are not listed here are passed on to run.py.")
    parser.add_argument("--config", required=True, help="YAML config file location")
    parser.add_argument("--sites", nargs="+", choices=sites, default=sites, metavar="SITE",
                        help=f"run only these: {', '.join(sites)} (multi: the tasks on two websites)")
    parser.add_argument("--run-dir", help="results folder of an earlier run to continue; tasks with a result are skipped")
    args, run_options = parser.parse_known_args()

    run_dir = create_run_dir(ROOT / "results", args.run_dir, benchmark).resolve()
    failed = []
    for site in args.sites:
        print(f"== {benchmark}, {site}", flush=True)
        command = [sys.executable, "run.py", "--config", str(Path(args.config).resolve()), *site_options(site),
                   "--task-dir", f"{benchmark}/tasks",
                   "--run-dir", str(run_dir / site), "--resume", *run_options]
        if subprocess.run(command, cwd=ROOT).returncode != 0:
            failed.append(site)

    summary = summarize(run_dir, list(sites))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n{'website':<16}{'solved':>12}{'rate':>8}{'latency':>10}{'cost':>10}")
    for site, row in summary.items():
        print(f"{site:<16}{row['solved']:>5} of {row['tasks']:<4}{row['success_rate']:>7.1%}"
              f"{row['mean_latency_sec']:>8.1f} s{row['mean_cost']:>10.4f}")
    print(f"Results: {run_dir}")
    if failed:
        sys.exit(f"Stopped with an error: {', '.join(failed)}. Continue with --run-dir {run_dir}")
